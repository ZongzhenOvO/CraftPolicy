# ------------------------------------------------------------------------
# Modified from Bench2Drive(https://github.com/Thinklab-SJTU/Bench2Drive)
# Copyright (c) Xiaomi Corporation. All rights reserved.
# ------------------------------------------------------------------------
import time
import cv2
import carla
import math
import torch
import carla
import numpy as np
from torchvision import transforms as T
from rift.ego.b2d.utils.traj_utils import merge_spatial_and_speed_trajectories

from rift.gym_carla.visualization.e2e_recorder import E2ERecorder
from rift.scenario.carla_data_provider import CarlaDataProvider

# ensure MindDrive custom modules are registered before model building
from rift.ego.b2d.adzoo.mind_drive import minddrive_plugin
from rift.ego.b2d.adzoo.mind_drive.pid_controller_de import PIDController
from rift.ego.b2d.adzoo.mind_drive.planner import RoutePlanner
from rift.ego.b2d.utils import autonomous_agent
from rift.ego.b2d.utils.infer_feature_codec import (
    pack_infer_feature_for_storage,
)
from rift.ego.forward_simulation.utils.adv_utils import (
    get_advantage_info,
    rotate_local_traj_by_angle,
)
from mmcv.datasets.pipelines import Compose
from mmcv.parallel.collate import collate as mm_collate_to_batch_form
from mmcv.core.bbox import get_box_type
from pyquaternion import Quaternion

CAMERA_ORDER = [
    'CAM_FRONT',
    'CAM_FRONT_LEFT',
    'CAM_FRONT_RIGHT',
    'CAM_BACK',
    'CAM_BACK_LEFT',
    'CAM_BACK_RIGHT',
]

def get_entry_point():
    return 'MinddriveAgent'

class MinddriveAgent(autonomous_agent.AutonomousAgent):

    def __init__(self, cfg=None, model=None, save_result=False, mode='eval', logger=None, save_interval=1):
        super().__init__(save_result=save_result, save_interval=save_interval)

        self.cfg = cfg
        self.mode = mode
        self.logger = logger

        # init the shared model
        self.model = model

        self.frame_rate = CarlaDataProvider.get_frame_rate()
        self.data_aug_conf = getattr(cfg, 'data_aug_conf', None) if cfg is not None else None
        self.camera_order = CAMERA_ORDER
        self.jpeg_quality = int(getattr(cfg, 'storage_jpeg_quality', 20)) if cfg is not None else 20
        self.compression_meta = {"format": "jpg", "quality": self.jpeg_quality, "dtype": "uint8"}

        self.inference_only_pipeline = []
        for inference_only_pipeline in cfg.inference_only_pipeline:
            if inference_only_pipeline["type"] not in ['LoadMultiViewImageFromFilesInCeph','LoadMultiViewImageFromFiles']:
                self.inference_only_pipeline.append(inference_only_pipeline)
        self.inference_only_pipeline = Compose(self.inference_only_pipeline)

        # write extrinsics directly
        self.lidar2img = {
        'CAM_FRONT':np.array([[ 1.14251841e+03,  8.00000000e+02,  0.00000000e+00, -9.52000000e+02],
                                  [ 0.00000000e+00,  4.50000000e+02, -1.14251841e+03, -8.09704417e+02],
                                  [ 0.00000000e+00,  1.00000000e+00,  0.00000000e+00, -1.19000000e+00],
                                 [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]]),
        'CAM_FRONT_LEFT':np.array([[ 6.03961325e-14,  1.39475744e+03,  0.00000000e+00, -9.20539908e+02],
                                   [-3.68618420e+02,  2.58109396e+02, -1.14251841e+03, -6.47296750e+02],
                                   [-8.19152044e-01,  5.73576436e-01,  0.00000000e+00, -8.29094072e-01],
                                   [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]]),
        'CAM_FRONT_RIGHT':np.array([[ 1.31064327e+03, -4.77035138e+02,  0.00000000e+00,-4.06010608e+02],
                                       [ 3.68618420e+02,  2.58109396e+02, -1.14251841e+03,-6.47296750e+02],
                                    [ 8.19152044e-01,  5.73576436e-01,  0.00000000e+00,-8.29094072e-01],
                                    [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00, 1.00000000e+00]]),
        'CAM_BACK':np.array([[-5.60166031e+02, -8.00000000e+02,  0.00000000e+00, -1.28800000e+03],
                     [ 5.51091060e-14, -4.50000000e+02, -5.60166031e+02, -8.58939847e+02],
                     [ 1.22464680e-16, -1.00000000e+00,  0.00000000e+00, -1.61000000e+00],
                     [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]]),
        'CAM_BACK_LEFT':np.array([[-1.14251841e+03,  8.00000000e+02,  0.00000000e+00, -6.84385123e+02],
                                  [-4.22861679e+02, -1.53909064e+02, -1.14251841e+03, -4.96004706e+02],
                                  [-9.39692621e-01, -3.42020143e-01,  0.00000000e+00, -4.92889531e-01],
                                  [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]]),
  
        'CAM_BACK_RIGHT': np.array([[ 3.60989788e+02, -1.34723223e+03,  0.00000000e+00, -1.04238127e+02],
                                    [ 4.22861679e+02, -1.53909064e+02, -1.14251841e+03, -4.96004706e+02],
                                    [ 9.39692621e-01, -3.42020143e-01,  0.00000000e+00, -4.92889531e-01],
                                    [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]])
        }
        self.lidar2cam = {
        'CAM_FRONT':np.array([[ 1.  ,  0.  ,  0.  ,  0.  ],
                                 [ 0.  ,  0.  , -1.  , -0.24],
                                 [ 0.  ,  1.  ,  0.  , -1.19],
                              [ 0.  ,  0.  ,  0.  ,  1.  ]]),
        'CAM_FRONT_LEFT':np.array([[ 0.57357644,  0.81915204,  0.  , -0.22517331],
                                      [ 0.        ,  0.        , -1.  , -0.24      ],
                                   [-0.81915204,  0.57357644,  0.  , -0.82909407],
                                   [ 0.        ,  0.        ,  0.  ,  1.        ]]),
        'CAM_FRONT_RIGHT':np.array([[ 0.57357644, -0.81915204, 0.  ,  0.22517331],
                                   [ 0.        ,  0.        , -1.  , -0.24      ],
                                   [ 0.81915204,  0.57357644,  0.  , -0.82909407],
                                   [ 0.        ,  0.        ,  0.  ,  1.        ]]),
        'CAM_BACK':np.array([[-1. ,  0.,  0.,  0.  ],
                             [ 0. ,  0., -1., -0.24],
                             [ 0. , -1.,  0., -1.61],
                             [ 0. ,  0.,  0.,  1.  ]]),
     
        'CAM_BACK_LEFT':np.array([[-0.34202014,  0.93969262,  0.  , -0.25388956],
                                  [ 0.        ,  0.        , -1.  , -0.24      ],
                                  [-0.93969262, -0.34202014,  0.  , -0.49288953],
                                  [ 0.        ,  0.        ,  0.  ,  1.        ]]),
  
        'CAM_BACK_RIGHT':np.array([[-0.34202014, -0.93969262,  0.  ,  0.25388956],
                                  [ 0.        ,  0.         , -1.  , -0.24      ],
                                  [ 0.93969262, -0.34202014 ,  0.  , -0.49288953],
                                  [ 0.        ,  0.         ,  0.  ,  1.        ]])
        }
        self.lidar2ego = np.array([[ 0. ,  1. ,  0. , -0.39],
                                   [-1. ,  0. ,  0. ,  0.  ],
                                   [ 0. ,  0. ,  1. ,  1.84],
                                   [ 0. ,  0. ,  0. ,  1.  ]])
        
        topdown_extrinsics =  np.array([[0.0, -0.0, -1.0, 50.0], [0.0, 1.0, -0.0, 0.0], [1.0, -0.0, 0.0, -0.0], [0.0, 0.0, 0.0, 1.0]])
        unreal2cam = np.array([[0,1,0,0], [0,0,-1,0], [1,0,0,0], [0,0,0,1]])
        self.coor2topdown = unreal2cam @ topdown_extrinsics
        topdown_intrinsics = np.array([[548.993771650447, 0.0, 256.0, 0], [0.0, 548.993771650447, 256.0, 0], [0.0, 0.0, 1.0, 0], [0, 0, 0, 1.0]])
        self.coor2topdown = topdown_intrinsics @ self.coor2topdown

    def setup(self, save_path=None, route_index=None):
        self.track = autonomous_agent.Track.SENSORS
        self.steer_step = 0
        self.last_moving_status = 0
        self.last_moving_step = -1
        self.last_steers = 0
        self.pidcontroller = PIDController()
        self.step = -1
        self.wall_start = time.time()
        self.initialized = False
        self.takeover = False
        self.stop_time = 0
        self.takeover_time = 0
        self.save_path = None
        self.metric_info = {}
        self.text_info = {}

        control = carla.VehicleControl()
        control.steer = 0.0
        control.throttle = 0.0
        control.brake = 0.0
        self.prev_control = control
        self.prev_control_cache = []

        # model temporal reset
        self.model.reset()

        # store the observation
        self.obs = {}

        # store the model output action
        self.action = None

        # init the visualization recorder
        if self.save_result:
            self.recorder = E2ERecorder(save_path, fps=self.recorder_fps)
            self.save_path = save_path
            self.route_name = route_index
            self.save_path.mkdir(parents=True, exist_ok=True)

    def _init(self):   
        self._route_planner = RoutePlanner(4.0, 50.0)
        self.lat_ref, self.lon_ref = self._route_planner.lat_ref, self._route_planner.lon_ref
        self._route_planner.set_route(self._global_plan, True)
        self.initialized = True
        self.metric_info = {}
        self.pid_metadata = {}
        self.text_info = {}
  
  
    def sensors(self):
        sensors =[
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
                        'x': 0.0, 'y': 0.0, 'z': 50.0,
                        'roll': 0.0, 'pitch': -90.0, 'yaw': 0.0,
                        'width': 512, 'height': 512, 'fov': 5 * 10.0,
                        'id': 'bev'
                    }]
        return sensors

    def tick(self, input_data):
        self.step += 1
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
        imgs = {}
        encoded_imgs = {}
        for cam in self.camera_order:
            img_rgb = cv2.cvtColor(input_data[cam][1][:, :, :3], cv2.COLOR_BGR2RGB)
            success, encoded = cv2.imencode('.jpg', img_rgb, encode_param)
            encoded_imgs[cam] = encoded.tobytes()
            imgs[cam] = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if self.save_result:
            bev = cv2.cvtColor(input_data['bev'][1][:, :, :3], cv2.COLOR_BGR2RGB)
        else:
            bev = None

        gps = input_data['GPS'][1][:2]
        speed = input_data['SPEED'][1]['speed']
        compass = input_data['IMU'][1][-1]
        acceleration = input_data['IMU'][1][:3]
        angular_velocity = input_data['IMU'][1][3:6]

        pos = self.gps_to_location(input_data['GPS'][1])
        (_, curr_command), (near_node, near_command) = self._route_planner.run_step(pos)

        if math.isnan(compass):
            compass = 0.0
            acceleration = np.zeros(3)
            angular_velocity = np.zeros(3)

        result = {
            'imgs': imgs,
            'encoded_imgs': encoded_imgs,
            'gps': gps,
            'pos': pos,
            'speed': speed,
            'compass': compass,
            'bev': bev,
            'acceleration': acceleration,
            'angular_velocity': angular_velocity,
            'command_curr': curr_command,
            'command_near': near_command,
            'command_near_xy': near_node,
        }

        return result
    
    @torch.no_grad()
    def run_step(self, input_data, timestamp):
        if not self.initialized:
            self._init()
        tick_data = self.tick(input_data)
        results = {
            'lidar2img': [],
            'lidar2cam': [],
            'cam_intrinsic': [],
            'img': [],
            'folder': ' ',
            'scene_token': ' ',
            'frame_idx': self.step,
            'timestamp': self.step / self.frame_rate,
        }
        results['box_type_3d'], _ = get_box_type('LiDAR')

        for cam in self.camera_order:
            results['lidar2img'].append(self.lidar2img[cam])
            results['lidar2cam'].append(self.lidar2cam[cam])
            results['cam_intrinsic'].append(np.matmul(self.lidar2img[cam], np.linalg.inv(self.lidar2cam[cam])))
            results['img'].append(tick_data['imgs'][cam])
        results['lidar2img'] = np.stack(results['lidar2img'], axis=0)
        results['lidar2cam'] = np.stack(results['lidar2cam'], axis=0)

        raw_theta = tick_data['compass'] if not np.isnan(tick_data['compass']) else 0
        ego_theta = -raw_theta + np.pi / 2
        rotation = list(Quaternion(axis=[0, 0, 1], radians=ego_theta))
        can_bus = np.zeros(18)
        can_bus[0] = tick_data['pos'][0]
        can_bus[1] = -tick_data['pos'][1]
        can_bus[3:7] = rotation
        can_bus[7] = tick_data['speed']
        can_bus[10:13] = tick_data['acceleration']
        can_bus[11] *= -1
        can_bus[13:16] = -tick_data['angular_velocity']
        can_bus[16] = ego_theta
        can_bus[17] = ego_theta / np.pi * 180
        results['can_bus'] = can_bus

        command = tick_data['command_curr']
        command_near = tick_data['command_near']
        results['command'] = command2nohot(command)
        results['ego_fut_cmd'] = command2hot(command)  # [6]

        theta_to_lidar = raw_theta
        command_near_xy = np.array([
            tick_data['command_near_xy'][0] - can_bus[0],
            -tick_data['command_near_xy'][1] - can_bus[1],
        ])
        rotation_matrix = np.array(
            [[np.cos(theta_to_lidar), -np.sin(theta_to_lidar)], [np.sin(theta_to_lidar), np.cos(theta_to_lidar)]]
        )
        local_command_xy = rotation_matrix @ command_near_xy

        ego2world = np.eye(4)
        ego2world[0:3, 0:3] = Quaternion(axis=[0, 0, 1], radians=ego_theta).rotation_matrix
        ego2world[0:2, 3] = can_bus[0:2]
        ego_pose = ego2world
        ego_pose_inv = invert_matrix_egopose_numpy(ego_pose)
        results['ego_pose'] = ego_pose
        results['ego_pose_inv'] = ego_pose_inv
        lidar2global = ego2world @ self.lidar2ego
        ego_pose = lidar2global
        ego_pose_inv = invert_matrix_egopose_numpy(ego_pose)
        results['ego_pose'] = ego_pose
        results['ego_pose_inv'] = ego_pose_inv
        results['lidar2ego'] = self.lidar2ego
        results['l2g_r_mat'] = lidar2global[0:3, 0:3]
        results['l2g_t'] = lidar2global[0:3, 3]

        stacked_imgs = np.stack(results['img'], axis=-1)
        results['img_shape'] = stacked_imgs.shape
        results['ori_shape'] = stacked_imgs.shape
        results['pad_shape'] = stacked_imgs.shape

        aug_config = self.get_augmentation()
        if aug_config is not None:
            results['aug_config'] = aug_config

        results = self.inference_only_pipeline(results)

        input_data_batch = mm_collate_to_batch_form([results], samples_per_gpu=1)
        for key, data in input_data_batch.items():
            if key != 'img_metas':
                if torch.is_tensor(data[0]):
                    data[0] = data[0].to(self.device)
            if key == 'input_ids':
                for i in range(len(data[0])):
                    for k in range(len(data[0][i])):
                        data[0][i][k] = data[0][i][k].to(self.device)

        custom_wrap_fp16_model(self.model)
        output_data_batch = self.model(**input_data_batch, mode=self.mode)

        out_truck = output_data_batch[0]['pts_bbox']['ego_fut_preds'].cpu().numpy()
        out_truck_path = output_data_batch[0]['pts_bbox']['pw_ego_fut_pred'].cpu().numpy()

        steer_traj, throttle_traj, brake_traj, metadata_traj = self.pidcontroller.control_pid(
            out_truck_path, out_truck, tick_data['speed'], local_command_xy
        )
        if brake_traj < 0.05:
            brake_traj = 0.0
        if throttle_traj > brake_traj:
            brake_traj = 0.0
        if tick_data['speed'] > 5:
            throttle_traj = 0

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
        metadata_traj['plan'] = out_truck.tolist()
        metadata_traj['command'] = command2nohot(command_near)
        metadata_traj['command_near_xy'] = command_near_xy.tolist()
        metadata_traj['local_command_xy'] = local_command_xy.tolist()
        metadata_traj['target_point'] = [float(local_command_xy[0]), float(local_command_xy[1])]
        self.pid_metadata[self.step] = metadata_traj

        metric_info = self.get_metric_info()
        self.metric_info[self.step] = metric_info
        self.text_info[self.step] = self._extract_text_output(output_data_batch[0])

        # save the result
        if self.save_result and self.step % self.save_interval == 0:
            self.save(tick_data, output_data_batch[0])
        self.prev_control = control

        if len(self.prev_control_cache) == 10:
            self.prev_control_cache.pop(0)
        self.prev_control_cache.append(control)

        # cache RL interfaces
        self.obs = self.get_obs_info(output_data_batch[0])
        self.action = self.get_action_info(control, output_data_batch[0])

        return control

    def get_render_data(self):
        return self.pid_metadata[self.step]

    def get_augmentation(self):
        if self.data_aug_conf is None:
            return None
        # mirror SparseDrive/HiP-AD augmentation calculation
        H = self.data_aug_conf.get("H", 900)
        W = self.data_aug_conf.get("W", 1600)
        fH, fW = self.data_aug_conf.get("final_dim", (H, W))
        resize = max(fH / H, fW / W)
        resize_dims = (int(W * resize), int(H * resize))
        newW, newH = resize_dims
        crop_h = int((1 - np.mean(self.data_aug_conf.get("bot_pct_lim", [0, 0]))) * newH) - fH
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

    def get_obs_info(self, decoder_result):
        infer_feature_payload = pack_infer_feature_for_storage(decoder_result['infer_feature'])
        obs = {
            "feature": infer_feature_payload,
            "critic_feature": decoder_result["critic_feature"],  # critic_feature for RL value net input (On CPU)
            "adv_info": self.get_advantage_info(decoder_result)  # advantage info for RL advantage calculation (On CPU)
        }
        return obs

    def get_action_info(self, control, decoder_result):
        action = [control.throttle, control.steer, control.brake]
        action_log_prob = decoder_result["final_log_prob"].cpu()
        action_mode = decoder_result["final_mode"].cpu() # [cmd, mode]

        return action, action_log_prob, action_mode

    def get_advantage_info(self, decoder_result):
        if self.mode == 'eval':
            return {}

        # planning results
        speed_trajs = decoder_result["speed_trajectories"]  # [mode, ego_fut_ts, 2]
        # rotate the trajectory by -90 degree to align with carla coordinate!!
        spat_trajs = rotate_local_traj_by_angle(decoder_result["spat_trajectories"], angle=-torch.pi / 2)   # [ego_fut_ts, 2]
        # repeat speed mode
        speed_mode = speed_trajs.shape[0]
        spat_trajs = spat_trajs.unsqueeze(0).repeat(speed_mode, 1, 1)  # [mode, ego_fut_ts, 2]

        # merge spatial and speed trajectories into one tensor for advantage calculation
        trajectories = merge_spatial_and_speed_trajectories(spat_trajs, speed_trajs, speed_hz=2)  # [mode, ego_fut_ts, 2]
        logits = decoder_result["planning_logits"]  # [mode]
        dtype = torch.float32

        advantage_info = {
            "trajectories": trajectories.to(dtype=dtype, device=torch.device("cpu")),
            "logits": logits.to(dtype=dtype, device=torch.device("cpu")),
            "global_route": torch.from_numpy(self._global_route_planner.get_advantage_global_route()),
        }

        advantage_info.update(get_advantage_info(self.hero_actor, self._global_route_planner, dtype))

        return advantage_info

    def save(self, tick_data, output_data=None):
        # save the image
        self.recorder.add_image(tick_data, self.pid_metadata[self.step], output_data)

    def _extract_text_output(self, output_data):
        text_out = output_data.get('text_out', [])
        if not text_out:
            return ''

        def clean(x):
            x = str(x)
            for tok in ('<|im_end|>', '<|endoftext|>', '</s>', '<s>', '<waypoint_ego>', '<path_waypoint_ego>'):
                x = x.replace(tok, '')
            return x.strip()

        if isinstance(text_out, list):
            return '\n\n'.join(
                '\n'.join(
                    s for s in (f'Q: {clean(item.get("Q", ""))}', f'A: {clean(item.get("A", ""))}') if s[-1] != ' '
                )
                for item in text_out if isinstance(item, dict)
            )

        return clean(text_out)

    def cleanup(self):
        # save the video
        if self.save_result:
            self.dump_recorder_infos(
                self.save_path,
                self.route_name,
                self.pid_metadata,
                self.metric_info,
                self.text_info,
            )
            video_name = f"{self.route_name}.mp4"
            self.recorder.save_video(video_name)

        # Release per-episode caches eagerly so collector processes do not
        # retain large Python objects until the next setup() call.
        self.pid_metadata = {}
        self.metric_info = {}
        self.text_info = {}
        self.obs = {}
        self.action = None
        torch.cuda.empty_cache()

    def destroy(self):
        del self.model
        torch.cuda.empty_cache()


def command2hot(command,max_dim=6):
    if command < 0:
        command = 4
    command -= 1
    cmd_one_hot = np.zeros(max_dim)
    cmd_one_hot[command] = 1
    return cmd_one_hot

def command2nohot(command, max_dim=6):
    if command < 0:
        command = 4
    command -= 1
    return command

def invert_matrix_egopose_numpy(egopose):
    """ Compute the inverse transformation of a 4x4 egopose numpy matrix."""
    inverse_matrix = np.zeros((4, 4), dtype=np.float32)
    rotation = egopose[:3, :3]
    translation = egopose[:3, 3]
    inverse_matrix[:3, :3] = rotation.T
    inverse_matrix[:3, 3] = -np.dot(rotation.T, translation)
    inverse_matrix[3, 3] = 1.0
    return inverse_matrix


custom_fp16 = dict(
                    map_head=False,
                    pts_bbox_head=False)
def custom_wrap_fp16_model(model):
    for m in model.modules():
        if hasattr(m, 'fp16_enabled'):
            m.fp16_enabled = True
    for module_name, v in custom_fp16.items():
        model._modules[module_name].fp16_enabled = v
