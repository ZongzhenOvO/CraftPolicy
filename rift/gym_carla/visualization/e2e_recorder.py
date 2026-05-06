import cv2
import torch
import numpy as np
import imageio
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import splprep, splev

FONT_PATH = "/usr/share/fonts/truetype/msttcorefonts/times.ttf"
FONT_SMALL = ImageFont.truetype(FONT_PATH, 20)
FONT_MEDIUM = ImageFont.truetype(FONT_PATH, 26)
FONT_LARGE = ImageFont.truetype(FONT_PATH, 28)
FONT_PLUS = ImageFont.truetype(FONT_PATH, 32)


CAMERA = ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']
COLOR = {
    'ego_bev_box': (250, 127, 111),  # light red
    'bv_bev_box': (130, 176, 210),  # light blue
    'bv_cam_box': (40, 120, 181),      # dark blue
}

BEV_DICT = {
    'z': 60.0,
    'fov': 50.0,
    'width': 512,
    'height': 512,
}

LIDAR2IMG = {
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

CAM2IMG = {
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

def convert_bev_coord(coord3d):
    bev_cam_z = BEV_DICT['z']
    bev_cam_fov = BEV_DICT['fov']
    bev_width = BEV_DICT['width']
    bev_height = BEV_DICT['height']

    bev_range = np.tan(bev_cam_fov / 2 / 180 * np.pi) * bev_cam_z * 2

    bev_ratio_w = bev_width / bev_range
    bev_ratio_h = bev_height / bev_range

    if len(coord3d.shape) == 1:
        coord_x = coord3d[0:1] * bev_ratio_w
        coord_y = coord3d[1:2] * bev_ratio_h
    else:
        coord_x = coord3d[:, 0:1] * bev_ratio_w
        coord_y = coord3d[:, 1:2] * bev_ratio_h

    offset_u = bev_width / 2 + coord_x
    offset_v = bev_height / 2 - coord_y
    coord2d = np.concatenate([offset_u, offset_v], axis=-1)

    return coord2d


def convert_bev_bbox(bbox):
    bev_cam_z = BEV_DICT['z']
    bev_cam_fov = BEV_DICT['fov']
    bev_width = BEV_DICT['width']
    bev_height = BEV_DICT['height']

    bev_range = np.tan(bev_cam_fov / 2 / 180 * np.pi) * bev_cam_z * 2

    bev_ratio_w = bev_width / bev_range
    bev_ratio_h = bev_height / bev_range

    center = (bev_width / 2 + bbox[0] * bev_ratio_w,
                bev_height / 2 - bbox[1] * bev_ratio_h)
    size = (bbox[3] * bev_ratio_w, bbox[4] * bev_ratio_h)
    angle = - bbox[6] / np.pi * 180

    rect = (center, size, angle)
    bev_bbox = cv2.boxPoints(rect)
    bev_bbox = np.int0(bev_bbox)

    return bev_bbox


def to_numpy(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().numpy()

    if hasattr(obj, 'tensor') and isinstance(obj.tensor, torch.Tensor):
        return obj.tensor.detach().cpu().numpy()

    if isinstance(obj, np.ndarray):
        return obj.copy()

    raise TypeError(f"Unsupported type: {type(obj)}")


def get_bboxes(output_data):
    pred_bboxes3d = to_numpy(output_data['boxes_3d'])
    pred_scores3d = to_numpy(output_data['scores_3d'])
    pred_labels3d = to_numpy(output_data['labels_3d'])

    pred_mask3d = pred_scores3d > 0.3
    pred_bboxes3d = pred_bboxes3d[pred_mask3d]
    pred_labels3d = pred_labels3d[pred_mask3d]

    pred_trajs3d = None
    if 'trajs_3d' in output_data and 'trajs_score' in output_data:
        pred_trajs3d = to_numpy(output_data['trajs_3d'])
        pred_trajs_score = to_numpy(output_data['trajs_score'])

        pred_trajs3d = pred_trajs3d[pred_mask3d]
        pred_trajs_score = pred_trajs_score[pred_mask3d]

        # select top-one
        pred_trajs3d = pred_trajs3d[np.arange(len(pred_trajs3d)), pred_trajs_score.argmax(-1)]

    return pred_bboxes3d, pred_labels3d, pred_trajs3d


def draw_bboxes3d(img, bboxes3d, cam_id=None, labels=None, intrinsic=None, extrinsic=None, lidar2img=None,
                  color=(0, 0, 255), back_color=None, thickness=3):
    if labels is None:
        labels = [None] * len(bboxes3d)
    if back_color is None:
        back_color = color

    intrinsic = CAM2IMG[cam_id]
    extrinsic = LIDAR2IMG[cam_id]

    if lidar2img is not None:
        for box3d, label in zip(bboxes3d, labels):
            corners_global = get_box3d_corner(box3d)
            corners_image = lidar2img @ corners_global
            corners_image[2, :] = np.clip(corners_image[2, :], a_min=1e-5, a_max=1e5)
            corners_image[:2, :] = corners_image[:2, :] / corners_image[2:3, :]

            img = draw_box3d_line(img, corners_image, corners_image, label, color=color, back_color=back_color, thickness=thickness)
    else:
        for box3d, label in zip(bboxes3d, labels):
            corners_global = get_box3d_corner(box3d)
            corners_image = intrinsic @ extrinsic @ corners_global
            corners_image[2, :] = np.clip(corners_image[2, :], a_min=1e-5, a_max=1e5)
            corners_image[:2, :] = corners_image[:2, :] / corners_image[2:3, :]

            draw_corners_camera = extrinsic @ corners_global
            draw_corners_camera[2, :] = np.abs(draw_corners_camera[2, :])
            draw_corners_image = intrinsic @ draw_corners_camera
            draw_corners_image[:2, :] = draw_corners_image[:2, :] / draw_corners_image[2:3, :]

            img = draw_box3d_line(img, corners_image, draw_corners_image, label, color=color, back_color=back_color, thickness=thickness)

    return img


def get_box3d_corner(box3d):
    posx, posy, posz, l, w, h = box3d[:6]
    theta = box3d[6]

    rotation_matrix = np.array([[+np.cos(theta), -np.sin(theta),0],
                                [+np.sin(theta), +np.cos(theta),0],
                                [0,              0,             1]])

    coord_x = [l/2., l/2., l/2., l/2., -l/2., -l/2., -l/2., -l/2.]
    coord_y = [-w/2., -w/2., w/2., w/2., w/2., w/2., -w/2., -w/2.]
    coord_z = [h/2., -h/2., h/2., -h/2., h/2., -h/2., h/2., -h/2.]

    corners = rotation_matrix @ np.array([coord_x, coord_y, coord_z])
    center = np.array([posx, posy, posz]).reshape(3, 1)
    global_corners = corners + center

    global_corners = np.concatenate([global_corners, np.ones((1, 8))], axis=0)
    return global_corners


def draw_box3d_line(img, uvs, draw_uvs, label=None, color=(0, 0, 255), back_color=(255, 0, 0),
                    thickness=2, draw_bbox=False):
    line_indices = (
        (0, 1), (2, 3), (0, 2), (1, 3),   # front
        (4, 5), (6, 7), (4, 6), (5, 7),   # back
        (0, 6), (1, 7), (2, 4), (3, 5),   # link line between front and back
    )
    is_draw = False
    h, w = img.shape[:2]
    uvs = np.clip(uvs, -1e4, 1e5).astype(np.int32)
    draw_uvs = np.clip(draw_uvs, -1e4, 1e5).astype(np.int32)
    for start, end in line_indices:
        if ((uvs[0, start]>=w or uvs[0, start] < 0) or (uvs[1, start]>=h or uvs[1, start] < 0)) and \
            ((uvs[0, end]>=w or uvs[0, end] < 0) or (uvs[1, end]>=h or uvs[1, end] < 0)):
            continue
        is_draw = True
        if (start, end) in [(4, 5), (6, 7), (4, 6), (5, 7)]:
            cv2.line(img,
                     ((draw_uvs[0, start]), (draw_uvs[1, start])),
                     ((draw_uvs[0, end]), (draw_uvs[1, end])),
                     back_color,
                     thickness)
        else:
            cv2.line(img,
                     ((draw_uvs[0, start]), (draw_uvs[1, start])),
                     ((draw_uvs[0, end]), (draw_uvs[1, end])),
                     color,
                     thickness)

    if is_draw and label is not None:
        cv2.putText(img, str(label), (int((draw_uvs[0, 0]+draw_uvs[0, 1]+draw_uvs[0, 2]+draw_uvs[0, 3])*0.25),
                                      int((draw_uvs[1, 0]+draw_uvs[1, 1]+draw_uvs[1, 2]+draw_uvs[1, 3])*0.25)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.25, color, thickness)

    if is_draw and draw_bbox:
        img_h, img_w = img.shape[0], img.shape[1]
        x_min, y_min, x_max, y_max = draw_uvs[0].min(), draw_uvs[1].min(), draw_uvs[0].max(), draw_uvs[1].max()

        if (0 < x_min < img_w and 0 < y_min < img_h ) or \
            (0 < x_max < img_w and 0 < y_max < img_h):
            x_min, y_min, x_max, y_max = max(x_min, 0), max(y_min, 0), min(x_max, img_w), min(y_max, img_h)

            cx, cy = (x_min + x_max)/ 2, (y_min + y_max)/ 2
            cv2.rectangle(img, (int(x_min), int(y_min)), (int(x_max), int(y_max)), (255, 0, 0), thickness)
            cv2.circle(img, (int(cx), int(cy)), 4, (255, 0, 0), 3)

    return img


def resize_and_draw(raw_img, size, key, font=FONT_SMALL, position=(7, 7), color=(0, 0, 0)):
    # resize
    img = Image.fromarray(raw_img).resize(size)
    draw = ImageDraw.Draw(img)

    # Draw the text
    draw.text(position, key, font=font, fill=color[::-1])
    # Convert back to numpy array
    return np.array(img)


class E2ERecorder():
    def __init__(self, save_path, fps=10):
        self.save_path = save_path
        self.fps = fps
        self.cam_size = (512, 288)   # for individual camera views
        self.bev_size = (576, 576)   # for bird’s-eye view
        self.text_color=(0, 0, 0)
        self.command_list = ['Turn Left', 'Turn Right', 'Go Straight', 'Lane Follow', 'CHANGELANELEFT', 'CHANGELANERIGHT']
        self.coor2topdown = np.array([[5.48993772e+02,  0.00000000e+00, -2.56000000e+02,  1.28000000e+04],
                         [ 0.00000000e+00, -5.48993772e+02, -2.56000000e+02,  1.28000000e+04],
                         [ 0.00000000e+00,  0.00000000e+00, -1.00000000e+00,  5.00000000e+01],
                         [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]])
        self.plan_styles = {
            'plan': {'hue_start': 120, 'hue_end': 80, 'thickness': 3, 'step': 6},
            'plan_spat': {'hue_start': 120, 'hue_end': 80, 'thickness': 2, 'step': 7},
            'plan_temp': {'hue_start': 25, 'hue_end': 5, 'thickness': 2, 'step': 7},
        }
        self._reset_recorder()

    def _reset_recorder(self):
        self.image_list = []

    def add_image(self, imgs, meta, output_data=None):
        # --- Load camera images ---
        cam_imgs = imgs['imgs']
        cam_imgs = self.draw_cam(cam_imgs, meta, output_data)
        views = {
            key: resize_and_draw(img, self.cam_size, key, font=FONT_SMALL)
            for key, img in cam_imgs.items()
        }

        # --- Load BEV image ---
        bev = imgs['bev'].copy()
        bev = self.draw_ego_vehicle(bev, meta)
        bev = self.draw_bev_bbox(bev, output_data)
        bev = self.draw_arrowed_traj_bev(meta, bev, is_ego=True)
        bev = self.draw_target_point(bev, meta)
        bev = cv2.resize(bev, self.bev_size)

        command = int(meta.get('command', 0))
        command_str = self.command_list[command] if 0 <= command < len(self.command_list) else "UNKNOWN"

        # --- Create all_view layout ---
        top_row = np.hstack([views['CAM_FRONT_LEFT'], views['CAM_FRONT'], views['CAM_FRONT_RIGHT']])
        bottom_row = np.hstack([views['CAM_BACK_LEFT'], views['CAM_BACK'], views['CAM_BACK_RIGHT']])
        all_view = np.vstack([top_row, bottom_row])

        # add all view text
        all_view = self.draw_cam_hud(all_view, meta, font_path=FONT_PATH)
        # add bev text
        bev = self.draw_bev_hud(bev, command_str, font_path=FONT_PATH)
        
        # --- Final layout: [all_view | bev] ---
        final_frame = np.hstack([all_view, bev])

        self.image_list.append(final_frame)

    def save_video(self, video_name):
        if not self.image_list:
            raise print(">> No images to save. Please add images before saving the video.")
        
        # Create a directory for the video if it doesn't exist
        self.save_path.mkdir(parents=True, exist_ok=True)

        # Save the video
        video_path = self.save_path / video_name
        imageio.mimsave(video_path, self.image_list, fps=self.fps, codec='libx264', format='ffmpeg', macro_block_size=1)

        self._reset_recorder()  # Reset the recorder after saving

    def draw_cam(self, cam_imgs, meta, output_data=None):
        if output_data is None:
            return cam_imgs

        for cam in CAMERA:
            img = cam_imgs[cam]
            # draw agent box on image
            if 'boxes_3d' in output_data and 'scores_3d' in output_data and 'labels_3d' in output_data:
                pred_bboxes3d, pred_labels3d, pred_trajs3d = get_bboxes(output_data)
                cam_imgs[cam] = draw_bboxes3d(img, pred_bboxes3d, cam_id=cam, color=COLOR['bv_cam_box'])

        return cam_imgs

    def render_bev_image(self, bev, meta):
        if meta is None:
            return bev
        
        command = int(meta.get('command', 0))
        command_str = self.command_list[command] if 0 <= command < len(self.command_list) else "UNKNOWN"
        bev = self.draw_ego_vehicle(bev, meta)
        bev = self.draw_arrowed_traj_bev(meta, bev, is_ego=True)
        bev = self.draw_target_point(bev, meta)
        bev = self.draw_bev_hud(bev, command_str, font_path=FONT_PATH)
        return bev

    def draw_arrowed_traj_bev(self, meta, bev, canvas_size=(512, 512), thickness=2, is_ego=False, hue_start=120, hue_end=80, step=8):
        canvas_size = (bev.shape[0], bev.shape[1])
        plan_order = ['plan_spat', 'plan_temp', 'plan']
        for key in plan_order:
            if key not in meta or meta[key] is None:
                continue
            traj = np.asarray(meta[key], dtype=np.float32)
            if traj.ndim != 2 or traj.shape[1] < 2:
                continue
            traj = traj[:, :2]
            if key == 'plan' and is_ego:
                traj = np.concatenate([np.zeros((1, 2), dtype=traj.dtype), traj], axis=0)
            style = self.plan_styles.get(key, {'hue_start': hue_start, 'hue_end': hue_end, 'thickness': thickness, 'step': step})
            bev = self._draw_single_traj(bev, traj, canvas_size, style)
        return bev

    def _draw_single_traj(self, img, traj, canvas_size, style):
        if traj.shape[0] < 2:
            return img

        projected = self._project_to_canvas(traj)
        if projected is None:
            return img

        x, y = projected[:, 0], projected[:, 1]
        valid_mask = (x > 0) & (x < canvas_size[1]) & (y > 0) & (y < canvas_size[0])
        pts_2d = projected[valid_mask]
        if pts_2d.shape[0] < 2:
            return img

        smoothed = pts_2d
        if pts_2d.shape[0] > 3:
            try:
                tck, _ = splprep([pts_2d[:, 0], pts_2d[:, 1]], s=0)
                smoothed = np.stack(splev(np.linspace(0, 1, 100), tck), axis=-1)
            except Exception:
                smoothed = pts_2d

        smoothed = smoothed.astype(int)
        num_points = len(smoothed)
        step = max(1, style.get('step', 8))
        thickness = style.get('thickness', 2)
        for i in range(0, num_points - step, step):
            pt1 = tuple(smoothed[i])
            pt2 = tuple(smoothed[i + step])
            if not self._in_bounds(pt1, pt2, canvas_size):
                continue
            color = self._compute_color(style, i, num_points)
            cv2.arrowedLine(img, pt1, pt2, color, thickness, cv2.LINE_AA, 0, 0.2)
        return img

    def _project_to_canvas(self, pts):
        if pts.size == 0:
            return None
        num_pts = pts.shape[0]
        pts_4d = np.column_stack([pts, np.zeros(num_pts), np.ones(num_pts)])
        projected = (self.coor2topdown @ pts_4d.T).T
        denom = projected[:, 2:3]
        valid = np.abs(denom.squeeze()) > 1e-6
        if not np.any(valid):
            return None
        projected = projected[valid]
        denom = denom[valid]
        return projected[:, :2] / denom

    def _in_bounds(self, pt1, pt2, canvas_size):
        return (
            all(0 < v < canvas_size[1] for v in (pt1[0], pt2[0])) and
            all(0 < v < canvas_size[0] for v in (pt1[1], pt2[1]))
        )

    def _compute_color(self, style, index, total):
        hue_start = style.get('hue_start', 120)
        hue_end = style.get('hue_end', hue_start)
        ratio = index / max(total - 1, 1)
        hue = np.clip(hue_start + (hue_end - hue_start) * ratio, 0, 179)
        hsv_color = np.array([[[hue, 255, 255]]], dtype=np.uint8)
        bgr = cv2.cvtColor(hsv_color, cv2.COLOR_HSV2BGR)[0, 0]
        return tuple(int(c) for c in bgr)

    def _extract_point(self, projected):
        if projected is None:
            return None
        projected = np.asarray(projected)
        if projected.size < 2:
            return None
        flat = projected.reshape(-1, 2)
        if flat.shape[0] == 0:
            return None
        return tuple(int(round(v)) for v in flat[0])

    def draw_ego_vehicle(self, img, meta, length=4.89, width=1.84, alpha=0.35):
        heading = 0.0
        half_l = length / 2.0
        half_w = width / 2.0
        corners = np.array([
            [-half_w, half_l],
            [half_w, half_l],
            [half_w, -half_l],
            [-half_w, -half_l],
        ], dtype=np.float32)

        rotation = np.array([
            [np.cos(heading), -np.sin(heading)],
            [np.sin(heading), np.cos(heading)],
        ], dtype=np.float32)
        rotated = corners @ rotation.T
        projected = self._project_to_canvas(rotated)
        if projected is None or projected.shape[0] != 4:
            return img

        pts = projected.astype(np.int32)
        cv2.polylines(img, [pts], True, COLOR['ego_bev_box'], 2, cv2.LINE_AA)

        return img

    def draw_bev_bbox(self, bev, output_data, thickness=2):
        if output_data is None:
            return bev

        if 'boxes_3d' in output_data and 'scores_3d' in output_data and 'labels_3d' in output_data:
            pred_bboxes3d, pred_labels3d, pred_trajs3d = get_bboxes(output_data)
            for idx, (pred_bbox3d, pred_label3d) in enumerate(zip(pred_bboxes3d, pred_labels3d)):
                box = convert_bev_bbox(pred_bbox3d)
                cv2.polylines(bev, [box], isClosed=True, color=COLOR['bv_bev_box'], thickness=thickness)

        return bev

    def draw_target_point(self, img, meta, radius=5, color=(255, 105, 120), alpha=0.6):
        if 'target_point' not in meta or meta['target_point'] is None:
            return img
    
        # 1) get 2D target point → (1, 2)
        tp = np.asarray(meta['target_point'], np.float32)

        # 2) project to bev
        bev_coord = convert_bev_coord(tp)
        center = (int(bev_coord[0]), int(bev_coord[1]))

        # 3) draw filled circle on overlay
        overlay = img.copy()
        cv2.circle(overlay, center, int(radius), color, -1, cv2.LINE_AA)

        # 4) alpha blend
        return cv2.addWeighted(overlay, float(alpha), img, 1.0 - float(alpha), 0.0)

    def draw_bev_hud(self, bev_img: np.ndarray, command_str: str,
                             font_path: str, hud_h: int = 35, alpha: float = 0.6) -> np.ndarray:
        """
        Draw a HUD panel on the bottom of the BEV image to show command info.
        Args:
            bev_img: np.ndarray, BEV image (HWC, RGB)
            command_str: string to display (e.g., 'LEFT', 'STRAIGHT')
            font_path: path to .ttf font (e.g., Times New Roman)
            hud_h: height of the bottom HUD strip
            alpha: transparency of the HUD strip
        Returns:
            Modified image with HUD strip at the bottom.
        """
        h, w = bev_img.shape[:2]
        hud = Image.new("RGBA", (w, hud_h), (50, 50, 50, int(alpha * 255)))
        draw = ImageDraw.Draw(hud)

        # Load font
        font = ImageFont.truetype(font_path, 24)
        text = f"Command: {command_str}"
        text_size = draw.textbbox((0, 0), text, font=font)
        text_w = text_size[2] - text_size[0]
        text_h = text_size[3] - text_size[1]

        # Center text
        x = (w - text_w) // 2
        y = (hud_h - text_h) // 2 - 5
        draw.text((x, y), text, font=font, fill=(255, 255, 255))

        # Convert and blend onto BEV image
        hud_np = np.array(hud)
        result = bev_img.copy()
        roi = result[h - hud_h:h, :, :]
        alpha_mask = hud_np[:, :, 3:4] / 255.0
        roi = (roi * (1 - alpha_mask) + hud_np[:, :, :3] * alpha_mask).astype(np.uint8)
        result[h - hud_h:h, :, :] = roi
        return result

    def draw_cam_hud(self, all_view_img: np.ndarray,
                    meta: dict,
                    font_path: str,
                    hud_h: int = 70,
                    alpha: float = 0.6) -> np.ndarray:
        """
        Draw a 2-row HUD inside all_view's bottom area.

        meta keys expected: speed, throttle, brake, steer.
        """
        # ---------- basic sizes ----------
        h, w = all_view_img.shape[:2]
        line_y1, line_y2 = 15, 15 + 30          # y inside the HUD strip
        margin_x = 400                      # left margin for first label
        bar_w, bar_h = 160, 18
        gap_after_bar = 8

        # ---------- font ----------
        font = ImageFont.truetype(font_path, 24)
        white = (255, 255, 255)

        # ---------- create HUD RGBA strip ----------
        hud = Image.new("RGBA", (w, hud_h), (50, 50, 50, int(alpha * 255)))
        draw = ImageDraw.Draw(hud)

        # ---------- helpers ----------
        def draw_bar(label, value, vmin, vmax, x, y, centered=False):
            # label
            draw.text((x, y - 4), f"{label}", font=font, fill=white)
            lbl_w = draw.textbbox((x, y - 4), f"{label}", font=font)[2] - x
            bar_x = x + lbl_w + 10
            # bar border
            draw.rectangle([bar_x, y + 2, bar_x + bar_w, y + bar_h], outline=white, width=2)
            # fill or slider
            if centered:   # steer bar
                cx = bar_x + bar_w // 2
                # center line (optional light grey)
                draw.line([cx, y + 2, cx, y + bar_h], fill=(200, 200, 200), width=1)
                # slider
                ratio = np.clip((value - vmin) / (vmax - vmin), 0.0, 1.0)
                slider_x = bar_x + int(ratio * bar_w)
                draw.rectangle([slider_x - 3, y + 2, slider_x + 3, y + bar_h],
                            fill=white, outline=None)
                # numeric value
                txt_x = bar_x + bar_w + gap_after_bar
                draw.text((txt_x, y - 4), f"{value:.2f}", font=font, fill=white)
            else:          # throttle / brake
                ratio = np.clip((value - vmin) / (vmax - vmin), 0.0, 1.0)
                fill_w = int(ratio * bar_w)
                draw.rectangle([bar_x, y + 2, bar_x + fill_w, y + bar_h], fill=white)
                # numeric value
                txt_x = bar_x + bar_w + gap_after_bar
                draw.text((txt_x, y - 4), f"{value:.2f}", font=font, fill=white)

        # ---------- first row ----------
        speed_txt = f"Speed: {meta.get('speed', 0):.1f} km/h"
        draw.text((margin_x, line_y1 - 10), speed_txt, font=font, fill=white)

        # throttle bar
        draw_bar("Throttle: ", meta.get("throttle", 0.0), 0, 1,
                x=900, y=line_y1 - 6, centered=False)

        # ---------- second row ----------
        draw_bar("Steer: ", meta.get("steer", 0.0), -1, 1,
                x=margin_x, y=line_y2 - 6, centered=True)

        draw_bar("Brake:    ", meta.get("brake", 0.0), 0, 1,
                x=900, y=line_y2 - 6, centered=False)

        # ---------- blend HUD strip onto all_view ----------
        hud_np = np.array(hud)
        bg = all_view_img.copy()
        hud_y0 = h - hud_h
        # alpha blend
        roi = bg[hud_y0:h, :, :]
        alpha_mask = hud_np[:, :, 3:4] / 255.0
        roi = (roi * (1 - alpha_mask) + hud_np[:, :, :3] * alpha_mask).astype(np.uint8)
        bg[hud_y0:h, :, :] = roi
        return bg

