import cv2
import time
import math
import carla
import torch
import numpy as np

from pyquaternion import Quaternion
from rift.ego.b2d.utils.traj_utils import merge_spatial_and_speed_trajectories
from rift.gym_carla.visualization.e2e_recorder import E2ERecorder
from rift.scenario.carla_data_provider import CarlaDataProvider

from mmcv.parallel import DataContainer
from mmcv.parallel.collate import collate as mm_collate_to_batch_form
# load the third-party mmdet3d plugin
from adzoo.hip_ad import mmdet3d_plugin
from mmcv.datasets.pipelines import Compose

# Unique PID Controller for HiP-AD method
from rift.ego.b2d.adzoo.hip_ad.pid_controller import PIDController
# Unique RoutePlanner for HiP-AD method
from rift.ego.b2d.adzoo.hip_ad.planner import RoutePlanner
from rift.ego.b2d.utils import autonomous_agent
from rift.ego.b2d.utils.compressed_feature import pack_feature_for_storage

from rift.ego.forward_simulation.utils.adv_utils import get_advantage_info, rotate_local_traj_by_angle


CAMERA = ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']


def get_entry_point():
    return 'HiPADAgent'


class HiPADAgent(autonomous_agent.AutonomousAgent):
    def __init__(self, cfg, model, save_result, mode, logger, save_interval=1):
        super().__init__(save_result=save_result, save_interval=save_interval)

        self.logger = logger
        self.mode = mode
        self.frame_rate = CarlaDataProvider.get_frame_rate()

        # init the shared model
        self.model = model

        self.inference_only_pipeline = []
        for inference_only_pipeline in cfg.inference_only_pipeline:
            if inference_only_pipeline["type"] not in ['LoadMultiViewImageFromFilesInCeph','LoadMultiViewImageFromFiles']:
                self.inference_only_pipeline.append(inference_only_pipeline)
        self.inference_only_pipeline = Compose(self.inference_only_pipeline)
        self.data_aug_conf = cfg.data_aug_conf
        self.camera_order = CAMERA
        self.jpeg_quality = int(getattr(cfg, 'storage_jpeg_quality', 20))
        self.compression_meta = {"format": "jpg", "quality": self.jpeg_quality, "dtype": "uint8"}

        self.lidar2cam = {
            'CAM_FRONT': np.array([[1., 0., 0., 0.],
                                [0., 0., -1., -0.24],
                                [0., 1., 0., -1.19],
                                [0., 0., 0., 1.]]),

            'CAM_FRONT_LEFT': np.array([[0.57357644, 0.81915204, 0., -0.22517331],
                                        [0., 0., -1., -0.24],
                                        [-0.81915204, 0.57357644, 0., -0.82909407],
                                        [0., 0., 0., 1.]]),

            'CAM_FRONT_RIGHT': np.array([[0.57357644, -0.81915204, 0., 0.22517331],
                                        [0., 0., -1., -0.24],
                                        [0.81915204, 0.57357644, 0., -0.82909407],
                                        [0., 0., 0., 1.]]),

            'CAM_BACK': np.array([[-1., 0., 0., 0.],
                                [0., 0., -1., -0.24],
                                [0., -1., 0., -1.61],
                                [0., 0., 0., 1.]]),

            'CAM_BACK_LEFT': np.array([[-0.34202014, 0.93969262, 0., -0.25388956],
                                    [0., 0., -1., -0.24],
                                    [-0.93969262, -0.34202014, 0., -0.49288953],
                                    [0., 0., 0., 1.]]),

            'CAM_BACK_RIGHT': np.array([[-0.34202014, -0.93969262, 0., 0.25388956],
                                        [0., 0., -1., -0.24],
                                        [0.93969262, -0.34202014, 0., -0.49288953],
                                        [0., 0., 0., 1.]])
        }
        self.cam2img = {
            'CAM_FRONT': np.array([[1142.51841 , 0., 800., 0.],
                                [0., 1142.51841, 450., 0.],
                                [0., 0., 1., 0.],
                                [0., 0., 0., 1.]]),

            'CAM_FRONT_LEFT': np.array([[1142.51840553, 0., 800., 0.],
                                        [0., 1142.51841, 450., 0.],
                                        [0., 0., 1., 0.],
                                        [0., 0., 0., 1.]]),

            'CAM_FRONT_RIGHT': np.array([[1142.51841061, 0., 800, 0.],
                                        [0., 1142.51841, 450, 0.],
                                        [0., 0. ,1., 0.],
                                        [0., 0. ,0., 1.]]),

            'CAM_BACK': np.array([[560.166031, 0., 800., 0.],
                                [0. ,560.166031, 450., 0.],
                                [0. , 0., 1., 0.],
                                [0. , 0., 0., 1.]]),

            'CAM_BACK_LEFT': np.array([[1142.51840683, 0., 800., 0.],
                                    [0., 1142.51841, 450., 0.],
                                    [0., 0. , 1., 0.],
                                    [0., 0. , 0., 1.]]),

            'CAM_BACK_RIGHT': np.array([[1142.51841041, 0., 800, 0.],
                                        [0., 1142.51841, 450., 0.],
                                        [0., 0. , 1., 0.],
                                        [0., 0. , 0., 1.]])
        }

        self.lidar2img = {
            'CAM_FRONT': np.array([[1.14251841e+03, 8.00000000e+02, 0.00000000e+00, -9.52000000e+02],
                                [0.00000000e+00, 4.50000000e+02, -1.14251841e+03, -8.09704417e+02],
                                [0.00000000e+00, 1.00000000e+00, 0.00000000e+00, -1.19000000e+00],
                                [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 1.00000000e+00]]),

            'CAM_FRONT_LEFT': np.array([[6.03961325e-14, 1.39475744e+03, 0.00000000e+00, -9.20539908e+02],
                                        [-3.68618420e+02, 2.58109396e+02, -1.14251841e+03, -6.47296750e+02],
                                        [-8.19152044e-01, 5.73576436e-01, 0.00000000e+00, -8.29094072e-01],
                                        [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 1.00000000e+00]]),

            'CAM_FRONT_RIGHT': np.array([[1.31064327e+03, -4.77035138e+02, 0.00000000e+00, -4.06010608e+02],
                                        [3.68618420e+02, 2.58109396e+02, -1.14251841e+03, -6.47296750e+02],
                                        [8.19152044e-01, 5.73576436e-01, 0.00000000e+00, -8.29094072e-01],
                                        [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 1.00000000e+00]]),

            'CAM_BACK': np.array([[-5.60166031e+02, -8.00000000e+02, 0.00000000e+00, -1.28800000e+03],
                                [5.51091060e-14, -4.50000000e+02, -5.60166031e+02, -8.58939847e+02],
                                [1.22464680e-16, -1.00000000e+00, 0.00000000e+00, -1.61000000e+00],
                                [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 1.00000000e+00]]),

            'CAM_BACK_LEFT': np.array([[-1.14251841e+03, 8.00000000e+02, 0.00000000e+00, -6.84385123e+02],
                                    [-4.22861679e+02, -1.53909064e+02, -1.14251841e+03, -4.96004706e+02],
                                    [-9.39692621e-01, -3.42020143e-01, 0.00000000e+00, -4.92889531e-01],
                                    [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 1.00000000e+00]]),

            'CAM_BACK_RIGHT': np.array([[3.60989788e+02, -1.34723223e+03, 0.00000000e+00, -1.04238127e+02],
                                        [4.22861679e+02, -1.53909064e+02, -1.14251841e+03, -4.96004706e+02],
                                        [9.39692621e-01, -3.42020143e-01, 0.00000000e+00, -4.92889531e-01],
                                        [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 1.00000000e+00]])
        }

        self.lidar2ego = np.array([[0., 1., 0., -0.39],
                                    [-1., 0., 0., 0.],
                                    [0., 0., 1., 1.84],
                                    [0., 0., 0., 1.]])
        
        topdown_extrinsics =  np.array([[0.0, -0.0, -1.0, 50.0], [0.0, 1.0, -0.0, 0.0], [1.0, -0.0, 0.0, -0.0], [0.0, 0.0, 0.0, 1.0]])
        unreal2cam = np.array([[0,1,0,0], [0,0,-1,0], [1,0,0,0], [0,0,0,1]])
        self.coor2topdown = unreal2cam @ topdown_extrinsics
        topdown_intrinsics = np.array([[548.993771650447, 0.0, 256.0, 0], [0.0, 548.993771650447, 256.0, 0], [0.0, 0.0, 1.0, 0], [0, 0, 0, 1.0]])
        self.coor2topdown = topdown_intrinsics @ self.coor2topdown

    def _init(self):   
        self._route_planner = RoutePlanner(4.0, 50.0)
        self.lat_ref, self.lon_ref = self._route_planner.lat_ref, self._route_planner.lon_ref
        self._route_planner.set_route(self._global_plan, True)
        self.initialized = True
        self.metric_info = {}
        self.pid_metadata = {}

    def sensors(self):
        sensors = [
            # camera rgb
            {
                'type': 'sensor.camera.rgb',
                'x': 0.80, 'y': 0.0, 'z': 1.60,
                'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0,
                'width': 1600, 'height': 900, 'fov': 70,
                'id': 'CAM_FRONT'
            },
            {
                'type': 'sensor.camera.rgb',
                'x': 0.27, 'y': -0.55, 'z': 1.60,
                'roll': 0.0, 'pitch': 0.0, 'yaw': -55.0,
                'width': 1600, 'height': 900, 'fov': 70,
                'id': 'CAM_FRONT_LEFT'
            },
            {
                'type': 'sensor.camera.rgb',
                'x': 0.27, 'y': 0.55, 'z': 1.60,
                'roll': 0.0, 'pitch': 0.0, 'yaw': 55.0,
                'width': 1600, 'height': 900, 'fov': 70,
                'id': 'CAM_FRONT_RIGHT'
            },
            {
                'type': 'sensor.camera.rgb',
                'x': -2.0, 'y': 0.0, 'z': 1.60,
                'roll': 0.0, 'pitch': 0.0, 'yaw': 180.0,
                'width': 1600, 'height': 900, 'fov': 110,
                'id': 'CAM_BACK'
            },
            {
                'type': 'sensor.camera.rgb',
                'x': -0.32, 'y': -0.55, 'z': 1.60,
                'roll': 0.0, 'pitch': 0.0, 'yaw': -110.0,
                'width': 1600, 'height': 900, 'fov': 70,
                'id': 'CAM_BACK_LEFT'
            },
            {
                'type': 'sensor.camera.rgb',
                'x': -0.32, 'y': 0.55, 'z': 1.60,
                'roll': 0.0, 'pitch': 0.0, 'yaw': 110.0,
                'width': 1600, 'height': 900, 'fov': 70,
                'id': 'CAM_BACK_RIGHT'
            },
            # imu
            {
                'type': 'sensor.other.imu',
                'x': -1.4, 'y': 0.0, 'z': 0.0,
                'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0,
                'sensor_tick': 0.05,
                'id': 'IMU'
            },
            # gps
            {
                'type': 'sensor.other.gnss',
                'x': -1.4, 'y': 0.0, 'z': 0.0,
                'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0,
                'sensor_tick': 0.01,
                'id': 'GPS'
            },
            # speed
            {
                'type': 'sensor.speedometer',
                'reading_frequency': 20,
                'id': 'SPEED'
            },
        ]
        if self.save_result:
            sensors += [
                {
                    'type': 'sensor.camera.rgb',
                    'x': 0.0, 'y': 0.0, 'z': 60.0,
                    'roll': 0.0, 'pitch': -90.0, 'yaw': 0.0,
                    'width': 512, 'height': 512, 'fov': 5 * 10.0,
                    'id': 'bev'
                }]
        return sensors

    def setup(self, save_path=None, route_index=None):
        self.track = autonomous_agent.Track.SENSORS
        self.step = -1
        self.steer_step = 0
        self.last_steer = 0
        self.last_moving_step = -1
        self.last_moving_status = 0

        # different PID setting
        self.pidcontroller = PIDController(
            turn_KP=1.,
            turn_KI=0.75,
            turn_KD=0.0,
            turn_n=10,
            speed_KP=5.0,
            speed_KI=0.5,
            speed_KD=1.0,
            speed_n=10,
            waypoint_time=0.2)

        self.wall_start = time.time()
        self.initialized = False
        self.use_bgr_img = True

        self.takeover = False
        self.stop_time = 0
        self.takeover_time = 0

        control = carla.VehicleControl()
        control.steer = 0.0
        control.brake = 0.0
        control.throttle = 0.0

        self.prev_control = control
        self.prev_control_cache = []

        # store the observation
        self.obs = {}

        # store the model output action
        self.action = None

        if self.save_result:
            self.recorder = E2ERecorder(save_path, fps=self.recorder_fps)
            self.save_path = save_path
            self.route_name = route_index
            self.save_path.mkdir(parents=True, exist_ok=True)

    def tick(self, input_data):
        self.step += 1
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
        imgs = {}
        encoded_imgs = {}
        for cam in self.camera_order:
            img_rgb = cv2.cvtColor(input_data[cam][1][:, :, :3], cv2.COLOR_BGR2RGB)
            success, encoded = cv2.imencode('.jpg', img_rgb, encode_param)
            encoded_imgs[cam] = encoded.tobytes()
            img = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            imgs[cam] = img
        if self.save_result:
            bev = cv2.cvtColor(input_data['bev'][1][:, :, :3], cv2.COLOR_BGR2RGB)
        else:
            bev = None
        gps = input_data['GPS'][1][:2]
        speed = input_data['SPEED'][1]['speed']
        compass = input_data['IMU'][1][-1]
        acceleration = input_data['IMU'][1][:3]
        angular_velocity = input_data['IMU'][1][3:6]

        # HiP-AD only can use sub optimal pos information not much correct result from carla map transformation
        # carla 0.9.16 need invert y axis to match the planner coordinate (0.9.15 does not need)
        pos = self.invert_y(self.gps_to_location(gps))
        waypoint_routes = self._route_planner.run_step(pos)

        if len(waypoint_routes) >= 3:
            target_xy = waypoint_routes[1][0]
            target_xy_next = waypoint_routes[2][0]
            command = waypoint_routes[0][1]
            command_next = waypoint_routes[1][1]
        elif len(waypoint_routes) == 2:
            target_xy = target_xy_next = waypoint_routes[1][0]
            command = command_next = waypoint_routes[0][1]
        else:
            target_xy = target_xy_next = waypoint_routes[0][0]
            command = command_next = waypoint_routes[0][1]

        if (math.isnan(compass) == True):  # It can happen that the compass sends nan for a few frames
            compass = 0.0
            acceleration = np.zeros(3)
            angular_velocity = np.zeros(3)

        result = {
            'imgs': imgs,
            'gps': gps,
            'pos': pos,
            'encoded_imgs': encoded_imgs,
            'bev': bev,
            'speed': speed,
            'compass': compass,
            'acceleration': acceleration,
            'angular_velocity': angular_velocity,
            'target_xy': target_xy,
            'target_xy_next': target_xy_next,
            'command': command,
            'command_next': command_next
        }

        return result

    def get_augmentation(self):
        if self.data_aug_conf is None:
            return None
        H, W = self.data_aug_conf["H"], self.data_aug_conf["W"]
        fH, fW = self.data_aug_conf["final_dim"]
        resize = max(fH / H, fW / W)
        resize_dims = (int(W * resize), int(H * resize))
        newW, newH = resize_dims
        crop_h = (int((1 - np.mean(self.data_aug_conf["bot_pct_lim"])) * newH) - fH)
        crop_w = int(max(0, newW - fW) / 2)
        crop = (crop_w, crop_h, crop_w + fW, crop_h + fH)
        flip = False
        rotate = 0
        rotate_3d = 0
        aug_config = {
            "resize": resize,
            "resize_dims": resize_dims,
            "crop": crop,
            "flip": flip,
            "rotate": rotate,
            "rotate_3d": rotate_3d,
        }
        return aug_config

    def invert_y(self, position):
        """Invert the Y axis to match CARLA coordinate system."""
        pos = np.array(position, dtype=float, copy=True)
        pos[1] *= -1
        return pos

    def gps_to_location(self, gps):
        EARTH_RADIUS_EQUA = 6378137.0
        # gps content: numpy array: [lat, lon, alt]
        lat, lon = gps
        scale = math.cos(self.lat_ref * math.pi / 180.0)
        my = math.log(math.tan((lat + 90) * math.pi / 360.0)) * (EARTH_RADIUS_EQUA * scale)
        mx = (lon * (math.pi * EARTH_RADIUS_EQUA * scale)) / 180.0
        y = scale * EARTH_RADIUS_EQUA * math.log(math.tan((90.0 + self.lat_ref) * math.pi / 360.0)) - my
        x = mx - scale * self.lon_ref * math.pi * EARTH_RADIUS_EQUA / 180.0
        return np.array([x, y])
    
    def get_render_data(self):
        return self.pid_metadata[self.step]

    def save(self, tick_data, output_data=None):
        # save the image
        self.recorder.add_image(tick_data, self.pid_metadata[self.step], output_data)

    def cleanup(self):
        # save the video
        if self.save_result:
            self.dump_recorder_infos(
                self.save_path,
                self.route_name,
                self.pid_metadata,
                self.metric_info,
            )
            video_name = f"{self.route_name}.mp4"
            self.recorder.save_video(video_name)

    def destroy(self):
        del self.model
        torch.cuda.empty_cache()

    @torch.no_grad()
    def run_step(self, input_data, timestamp):
        if not self.initialized:
            self._init()
        tick_data = self.tick(input_data)
        inputs = {}
        inputs['img'] = []
        inputs['folder'] = ''
        inputs['scene_token'] = ''
        inputs['lidar2img'] = []
        inputs['lidar2cam'] = []
        inputs['frame_idx'] = 0
        inputs['timestamp'] = self.step / self.frame_rate
        for cam in self.camera_order:
            inputs['lidar2img'].append(self.lidar2img[cam])
            inputs['lidar2cam'].append(self.lidar2cam[cam])
            img = tick_data['imgs'][cam]
            if self.use_bgr_img:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            inputs['img'].append(img)
        inputs['lidar2img'] = np.stack(inputs['lidar2img'], axis=0)
        inputs['lidar2cam'] = np.stack(inputs['lidar2cam'], axis=0)
        inputs['aug_config'] = self.get_augmentation()

        # data
        ego_pos = [tick_data['pos'][0], -tick_data['pos'][1]]  # inverse y axis
        target_xy = [tick_data['target_xy'][0], -tick_data['target_xy'][1]]
        target_xy_next = [tick_data['target_xy_next'][0], -tick_data['target_xy_next'][1]]

        raw_theta = tick_data['compass'] if not np.isnan(tick_data['compass']) else 0
        ego_theta = -raw_theta + np.pi / 2
        ego_theta_degree = ego_theta / np.pi * 180
        rotation = list(Quaternion(axis=[0, 0, 1], radians=ego_theta))

        ego_speed = tick_data['speed']
        acceleration = tick_data['acceleration']
        ego_accel = [acceleration[0], -acceleration[1], acceleration[2]]
        angular_velocity = -tick_data['angular_velocity']

        # status
        custom_status = np.zeros(6)
        custom_status[0] = ego_speed
        custom_status[1:3] = ego_accel[:2]
        custom_status[3:5] = angular_velocity[:2]
        custom_status[5] = self.pid_metadata.get(self.step-1, {}).get('steer', 0)
        inputs['custom_status'] = np.array(custom_status, np.float32)

        # command
        command = tick_data['command']
        command_next = tick_data['command_next']
        if command < 0: command = 4
        command -= 1
        command_onehot = np.zeros(6, np.float32)
        command_onehot[command] = 1
        inputs['command'] = command
        inputs['gt_ego_fut_cmd'] = command_onehot
    
        # target point
        target_xy = np.array([target_xy[0] - ego_pos[0], target_xy[1] - ego_pos[1]])
        target_xy_next = np.array([target_xy_next[0] - ego_pos[0], target_xy_next[1] - ego_pos[1]])

        theta_to_lidar = raw_theta
        rotation_matrix = np.array([[np.cos(theta_to_lidar), -np.sin(theta_to_lidar)],
                                    [np.sin(theta_to_lidar), np.cos(theta_to_lidar)]])

        target_point = np.array(rotation_matrix @ target_xy, dtype=np.float32)
        target_point_next = np.array(rotation_matrix @ target_xy_next, dtype=np.float32)

        inputs['target_point'] = target_point
        inputs['target_point_next'] = target_point_next

        # metas
        ego2world = np.eye(4)
        ego2world[0:3, 0:3] = Quaternion(axis=[0, 0, 1], radians=ego_theta).rotation_matrix
        ego2world[0:2, 3] = ego_pos
        
        lidar2global = ego2world @ self.lidar2ego
        inputs['l2g_r_mat'] = lidar2global[0:3, 0:3]
        inputs['l2g_t'] = lidar2global[0:3, 3]
        inputs['lidar2global'] = lidar2global
        image_h, image_w = self.data_aug_conf['final_dim']
        inputs['image_wh'] = np.array([[image_w, image_h] for _ in self.camera_order], dtype=np.float32)

        encoded_sequence = [tick_data['encoded_imgs'][cam] for cam in self.camera_order]
        postprocess = {'swap_rb': True} if self.use_bgr_img else None
        feature_payload = pack_feature_for_storage(
            inputs,
            encoded_sequence,
            self.camera_order,
            self.compression_meta,
            postprocess=postprocess,
        )

        inputs = self.inference_only_pipeline(inputs)
        input_data_batch = mm_collate_to_batch_form([inputs], samples_per_gpu=1)
        for key, value in input_data_batch.items():
            if isinstance(value, DataContainer):
                input_data_batch[key] = value.data[0]
            elif isinstance(value[0], DataContainer):
                input_data_batch[key] = value[0].data
            else:
                input_data_batch[key] = value
            if isinstance(input_data_batch[key], torch.Tensor):
                input_data_batch[key] = input_data_batch[key].to(self.device)

        outputs = self.model(
            img=input_data_batch['img'],
            img_metas=input_data_batch['img_metas'],
            projection_mat=input_data_batch['projection_mat'],
            gt_ego_fut_cmd=input_data_batch['gt_ego_fut_cmd'],
            image_wh=input_data_batch['image_wh'],
            timestamp=input_data_batch['timestamp'],
            target_point=input_data_batch['target_point'],
        )

        # control
        plan_temp_name = 'plan_speed_5hz'  # 'plan_temp_5hz'
        plan_spat_name = 'plan_spat_2m'

        pred_temp_traj = None
        if plan_temp_name in outputs[0]:
            pred_temp_traj = outputs[0][plan_temp_name].cpu().numpy()  # [ego_fut_ts, 2]
            outputs[0]['temporal_planning'] = outputs[0][plan_temp_name]

        pred_spat_traj = None
        if plan_spat_name in outputs[0]:
            pred_spat_traj = outputs[0][plan_spat_name].cpu().numpy()  # [ego_fut_ts, 2]
            outputs[0]['spatial_planning'] = outputs[0][plan_spat_name]

        steer_traj, throttle_traj, brake_traj, metadata_traj = self.pidcontroller.control_pid(
            pred_temp_traj, pred_spat_traj, ego_speed, target_point)

        if brake_traj < 0.05: brake_traj = 0.0
        if throttle_traj > brake_traj: brake_traj = 0.0

        control = carla.VehicleControl()
        control.steer = np.clip(float(steer_traj), -1, 1)
        control.throttle = np.clip(float(throttle_traj), 0, 0.75)
        control.brake = np.clip(float(brake_traj), 0, 1)

        metadata_traj['agent'] = 'only_traj'
        metadata_traj['steer'] = control.steer
        metadata_traj['throttle'] = control.throttle
        metadata_traj['brake'] = control.brake
        metadata_traj['steer_traj'] = float(steer_traj)
        metadata_traj['throttle_traj'] = float(throttle_traj)
        metadata_traj['brake_traj'] = float(brake_traj)
        metadata_traj['plan_temp'] = pred_temp_traj.tolist()
        metadata_traj['plan_spat'] = pred_spat_traj.tolist()
        metadata_traj['plan'] = pred_spat_traj.tolist()
        metadata_traj['command'] = command
        metadata_traj['target_point'] = [float(target_point[0]), float(target_point[1])]
        self.pid_metadata[self.step] = metadata_traj

        metric_info = self.get_metric_info()
        self.metric_info[self.step] = metric_info

        # save the result
        if self.save_result and self.step % self.save_interval == 0:
            self.save(tick_data, outputs[0])
        self.prev_control = control

        if len(self.prev_control_cache) == 10:
            self.prev_control_cache.pop(0)
        self.prev_control_cache.append(control)

        # store the current action
        self.obs = self.get_obs_info(feature_payload, outputs[0])

        self.action = self.get_action_info(control, outputs[0])

        return control

    def get_obs_info(self, feature_payload, decoder_result):
        obs = {
            "feature": feature_payload,  # compressed feature payload kept for offline training
            "critic_feature": decoder_result["critic_feature"],  # critic_feature for RL value net input (On CPU)
            "adv_info": self.get_advantage_info(decoder_result)  # advantage info for RL advantage calculation (On CPU)
        }
        return obs

    def get_action_info(self, control, decoder_result):
        action = [control.throttle, control.steer, control.brake]
        action_log_prob = decoder_result["final_log_prob"].cpu()
        action_mode = decoder_result["final_mode"].cpu() # [2] cmd, mode

        return action, action_log_prob, action_mode

    def get_advantage_info(self, decoder_result):
        if self.mode == 'eval':
            # escape advantage calculation during evaluation
            return {}

        # Build fused trajectory candidates from path geometry and speed profiles.
        path_trajectories = rotate_local_traj_by_angle(decoder_result["path_trajectories"], angle=-torch.pi / 2)  # [mode, ego_fut_ts, 2]
        speed_trajectories = decoder_result["speed_trajectories"]  # [mode, ego_fut_ts, 2]
        trajectories = merge_spatial_and_speed_trajectories(path_trajectories, speed_trajectories)
        logits = decoder_result["planning_logits"]  # [joint_mode], jointly encoding path-speed actions
        
        dtype = torch.float32

        advantage_info = {
            "trajectories": trajectories.to(dtype=dtype, device=torch.device("cpu")),  # [mode, ego_fut_ts, 2]
            "logits": logits.to(dtype=dtype, device=torch.device("cpu")),              # [mode]
            "global_route": torch.from_numpy(self._global_route_planner.get_advantage_global_route()),
        }

        # update advantage info from carla simulator
        advantage_info.update(get_advantage_info(self.hero_actor, self._global_route_planner, dtype))

        return advantage_info  # On GPU for advantage calculation
