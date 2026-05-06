# Modified from Orion(https://github.com/xiaomi-mlab/Orion)
# Copyright (c) Xiaomi Corporation. All rights reserved.
# ------------------------------------------------------------------------
# Copyright (c) OpenMMLab. All rights reserved.
# ------------------------------------------------------------------------
import numpy as np
import json
import re
import os
import copy
import torch
import math
import pickle
from numpy import random
from shapely.geometry import MultiPoint, Polygon, LineString, Point
from shapely.geometry import box as canvas_box
from transformers import AutoTokenizer

from mmcv.datasets.builder import PIPELINES
from mmcv.image import imresize, is_list_of, imrescale

from ..data_utils.constants import DEFAULT_IMAGE_TOKEN
from ..data_utils.data_utils import preprocess, preprocess_llama3, preprocess_qwen2
from ..data_utils import conversation as conversation_lib
from PIL import Image
from pathlib import Path


def format_number(n, decimal_places=1):
    if abs(round(n, decimal_places)) <= 1e-2:
         return 0.0
    else:
        format_string = f"{{n:+.{decimal_places}f}}"
        return format_string.format(n=n)   

def post_process_coords(corner_coords, imsize=(1600, 900)):
    polygon_from_2d_box = MultiPoint(corner_coords).convex_hull
    img_canvas = canvas_box(0, 0, imsize[0], imsize[1])

    if polygon_from_2d_box.intersects(img_canvas):
        img_intersection = polygon_from_2d_box.intersection(img_canvas)

        if isinstance(img_intersection, Polygon):
            intersection_coords = np.array([coord for coord in img_intersection.exterior.coords])
            
            # 计算 min_x, min_y, max_x, max_y
            min_x = min(intersection_coords[:, 0])
            min_y = min(intersection_coords[:, 1])
            max_x = max(intersection_coords[:, 0])
            max_y = max(intersection_coords[:, 1])

            return min_x, min_y, max_x, max_y
        else:
            return None
    else:
        return None
    
def analyze_position(x, y, angle_deg):
    direction = ''
    if x > 0:
        direction += 'front'
    elif x < 0:
        direction += 'back'

    if y > 2.5:
        direction += ' left'
    elif y < -2.5:
        direction += ' right'

    
    if abs(angle_deg) < 45:
        direction += ", same direction as you, "
    elif abs(abs(angle_deg) - 180) < 45:
        direction += ", opposite direction from you, "
    elif abs(angle_deg - 90) < 45:
        direction += ", heading from right to left, "
    elif abs(angle_deg + 90) < 45:
        direction += ", heading from left to right, "

    return direction.strip()


@PIPELINES.register_module()
class ResizeMultiview3D:
    """Resize images & bbox & mask.
    This transform resizes the input image to some scale. Bboxes and masks are
    then resized with the same scale factor. If the input dict contains the key
    "scale", then the scale in the input dict is used, otherwise the specified
    scale in the init method is used. If the input dict contains the key
    "scale_factor" (if MultiScaleFlipAug does not give img_scale but
    scale_factor), the actual scale will be computed by image shape and
    scale_factor.
    `img_scale` can either be a tuple (single-scale) or a list of tuple
    (multi-scale). There are 3 multiscale modes:
    - ``ratio_range is not None``: randomly sample a ratio from the ratio \
      range and multiply it with the image scale.
    - ``ratio_range is None`` and ``multiscale_mode == "range"``: randomly \
      sample a scale from the multiscale range.
    - ``ratio_range is None`` and ``multiscale_mode == "value"``: randomly \
      sample a scale from multiple scales.
    Args:
        img_scale (tuple or list[tuple]): Images scales for resizing.
        multiscale_mode (str): Either "range" or "value".
        ratio_range (tuple[float]): (min_ratio, max_ratio)
        keep_ratio (bool): Whether to keep the aspect ratio when resizing the
            image.
        bbox_clip_border (bool, optional): Whether to clip the objects outside
            the border of the image. In some dataset like MOT17, the gt bboxes
            are allowed to cross the border of images. Therefore, we don't
            need to clip the gt bboxes in these cases. Defaults to True.
        backend (str): Image resize backend, choices are 'cv2' and 'pillow'.
            These two backends generates slightly different results. Defaults
            to 'cv2'.
        override (bool, optional): Whether to override `scale` and
            `scale_factor` so as to call resize twice. Default False. If True,
            after the first resizing, the existed `scale` and `scale_factor`
            will be ignored so the second resizing can be allowed.
            This option is a work-around for multiple times of resize in DETR.
            Defaults to False.
    """

    def __init__(self,
                 img_scale=None,
                 multiscale_mode='range',
                 ratio_range=None,
                 keep_ratio=True,
                 bbox_clip_border=True,
                 backend='cv2',
                 override=False):
        if img_scale is None:
            self.img_scale = None
        else:
            if isinstance(img_scale, list):
                self.img_scale = img_scale
            else:
                self.img_scale = [img_scale]
            assert is_list_of(self.img_scale, tuple)

        if ratio_range is not None:
            # mode 1: given a scale and a range of image ratio
            assert len(self.img_scale) == 1
        else:
            # mode 2: given multiple scales or a range of scales
            assert multiscale_mode in ['value', 'range']

        self.backend = backend
        self.multiscale_mode = multiscale_mode
        self.ratio_range = ratio_range
        self.keep_ratio = keep_ratio
        # TODO: refactor the override option in Resize
        self.override = override
        self.bbox_clip_border = bbox_clip_border

    @staticmethod
    def random_select(img_scales):
        """Randomly select an img_scale from given candidates.
        Args:
            img_scales (list[tuple]): Images scales for selection.
        Returns:
            (tuple, int): Returns a tuple ``(img_scale, scale_dix)``, \
                where ``img_scale`` is the selected image scale and \
                ``scale_idx`` is the selected index in the given candidates.
        """

        assert is_list_of(img_scales, tuple)
        scale_idx = np.random.randint(len(img_scales))
        img_scale = img_scales[scale_idx]
        return img_scale, scale_idx

    @staticmethod
    def random_sample(img_scales):
        """Randomly sample an img_scale when ``multiscale_mode=='range'``.
        Args:
            img_scales (list[tuple]): Images scale range for sampling.
                There must be two tuples in img_scales, which specify the lower
                and upper bound of image scales.
        Returns:
            (tuple, None): Returns a tuple ``(img_scale, None)``, where \
                ``img_scale`` is sampled scale and None is just a placeholder \
                to be consistent with :func:`random_select`.
        """

        assert is_list_of(img_scales, tuple) and len(img_scales) == 2
        img_scale_long = [max(s) for s in img_scales]
        img_scale_short = [min(s) for s in img_scales]
        long_edge = np.random.randint(
            min(img_scale_long),
            max(img_scale_long) + 1)
        short_edge = np.random.randint(
            min(img_scale_short),
            max(img_scale_short) + 1)
        img_scale = (long_edge, short_edge)
        return img_scale, None

    @staticmethod
    def random_sample_ratio(img_scale, ratio_range):
        """Randomly sample an img_scale when ``ratio_range`` is specified.
        A ratio will be randomly sampled from the range specified by
        ``ratio_range``. Then it would be multiplied with ``img_scale`` to
        generate sampled scale.
        Args:
            img_scale (tuple): Images scale base to multiply with ratio.
            ratio_range (tuple[float]): The minimum and maximum ratio to scale
                the ``img_scale``.
        Returns:
            (tuple, None): Returns a tuple ``(scale, None)``, where \
                ``scale`` is sampled ratio multiplied with ``img_scale`` and \
                None is just a placeholder to be consistent with \
                :func:`random_select`.
        """

        assert isinstance(img_scale, tuple) and len(img_scale) == 2
        min_ratio, max_ratio = ratio_range
        assert min_ratio <= max_ratio
        ratio = np.random.random_sample() * (max_ratio - min_ratio) + min_ratio
        scale = int(img_scale[0] * ratio), int(img_scale[1] * ratio)
        return scale, None

    def _random_scale(self, results):
        """Randomly sample an img_scale according to ``ratio_range`` and
        ``multiscale_mode``.
        If ``ratio_range`` is specified, a ratio will be sampled and be
        multiplied with ``img_scale``.
        If multiple scales are specified by ``img_scale``, a scale will be
        sampled according to ``multiscale_mode``.
        Otherwise, single scale will be used.
        Args:
            results (dict): Result dict from :obj:`dataset`.
        Returns:
            dict: Two new keys 'scale` and 'scale_idx` are added into \
                ``results``, which would be used by subsequent pipelines.
        """

        if self.ratio_range is not None:
            scale, scale_idx = self.random_sample_ratio(
                self.img_scale[0], self.ratio_range)
        elif len(self.img_scale) == 1:
            scale, scale_idx = self.img_scale[0], 0
        elif self.multiscale_mode == 'range':
            scale, scale_idx = self.random_sample(self.img_scale)
        elif self.multiscale_mode == 'value':
            scale, scale_idx = self.random_select(self.img_scale)
        else:
            raise NotImplementedError
        
        results['scale'] = scale
        results['scale_idx'] = scale_idx

    def _resize_img(self, results):
        """Resize images with ``results['scale']``."""
        # results['scale'] = (1280, 720)
        img_shapes = []
        pad_shapes = []
        scale_factors = []
        keep_ratios = []
        for i in range(len(results['img'])):
            if self.keep_ratio:
                img, scale_factor = imrescale(
                    results['img'][i],
                    results['scale'],
                    return_scale=True,
                    backend=self.backend)
                # the w_scale and h_scale has minor difference
                # a real fix should be done in the mmcv.imrescale in the future
                new_h, new_w = img.shape[:2]
                h, w = results['img'][i].shape[:2]
                w_scale = new_w / w
                h_scale = new_h / h
            else:
                img, w_scale, h_scale = imresize(
                    results['img'][i],
                    results['scale'],
                    return_scale=True,
                    backend=self.backend)
            results['img'][i] = img
            scale_factor = np.array([w_scale, h_scale, w_scale, h_scale],
                                dtype=np.float32)
            img_shapes.append(img.shape)
            pad_shapes.append(img.shape)
            scale_factors.append(scale_factor)
            keep_ratios.append(self.keep_ratio)
            #rescale the camera intrinsic
            results['cam_intrinsic'][i][0, 0] *= w_scale 
            results['cam_intrinsic'][i][0, 2] *= w_scale
            results['cam_intrinsic'][i][1, 1] *= h_scale
            results['cam_intrinsic'][i][1, 2] *= h_scale

        results['img_shape'] = img_shapes
        results['pad_shape'] = pad_shapes
        results['scale_factor'] = scale_factors
        results['keep_ratio'] = keep_ratios
        #这里需要进行更改lidar2img的坐标变换，extrinsics =  lidar2cam_rt
        results['lidar2img'] = [results['cam_intrinsic'][i] @ results['lidar2cam'][i] for i in range(len(results['lidar2cam']))]

    def __call__(self, results):
        """Call function to resize images, bounding boxes, masks, semantic
        segmentation map.
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Resized results, 'img_shape', 'pad_shape', 'scale_factor', \
                'keep_ratio' keys are added into result dict.
        """

        if 'scale' not in results:
            self._random_scale(results)
        else:
            if not self.override:
                assert 'scale_factor' not in results, (
                    'scale and scale_factor cannot be both set.')
            else:
                results.pop('scale')
                if 'scale_factor' in results:
                    results.pop('scale_factor')
                self._random_scale(results)

        self._resize_img(results)

        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(img_scale={self.img_scale}, '
        repr_str += f'multiscale_mode={self.multiscale_mode}, '
        repr_str += f'ratio_range={self.ratio_range}, '
        repr_str += f'keep_ratio={self.keep_ratio}, '
        return repr_str


@PIPELINES.register_module()
class LoadAnnoatationVQA():
    def __init__(
            self, 
            tokenizer, 
            max_length, 
            base_desc_path=None,
            n_gen=1, 
            planning_qa_only=False,
            planning_qa_last=False,
            use_gen_token=False,
            use_meta_action=False,
            pretrain = False,
            planning_qa_ratio=0.8,
            mix_qa_training=False,
            is_decoupling=False,
            conv_template = None,
            ):
        
        self.tokenizer =  AutoTokenizer.from_pretrained(tokenizer,
                                            model_max_length=max_length,
                                            padding_side="right",
                                            use_fast=False,
                                            )
        self.n_gen = n_gen
        self.tokenizer.pad_token = self.tokenizer.unk_token
        self.planning_qa_only = planning_qa_only
        self.planning_qa_last = planning_qa_last
        self.base_desc_path = base_desc_path
        self.mix_qa_training = mix_qa_training
        self.planning_qa_ratio = planning_qa_ratio
        self.r_random_generator = np.random.default_rng(seed=42)
        self.shuffle_random_generator = np.random.default_rng(seed=99)
        CLASSES = ('car','van','truck','bicycle','traffic_sign','traffic_cone','traffic_light','pedestrian','others')
        self.id2cat = {i: name for i, name in enumerate(CLASSES)}
        self.side = {
        'singapore': 'left',
        'boston': 'right',
        }
       
        self.use_gen_token = use_gen_token
        self.is_decoupling =is_decoupling
        self.use_meta_action=use_meta_action
        self.pretrain = pretrain
        self.conv_template = conv_template

        self.SPEED_MAPPING = {
        '<maintain_moderate_speed>': 0,
        '<stop>':1,
        '<maintain_slow_speed>':2,
        '<speed_up>':3,
        '<slow_down>':4,
        '<maintain_fast_speed>':5,
        '<slow_down_rapidly>':6}

        self.PATH_MAPPING= {
        '<lanefollow>': 0,
        '<straight>':1,
        '<turn_left>': 2,
        '<change_lane_left>':3,
        '<turn_right>': 4,
        '<change_lane_right>':5, 
        }
        if self.conv_template is not None:
            conversation_lib.default_conversation = conversation_lib.conv_templates[self.conv_template]
        
        if self.conv_template == 'llava_qwen2':
            self.tokenizer.eos_token_id = self.tokenizer.convert_tokens_to_ids('<|im_end|>')
        else:
            self.tokenizer.pad_token = self.tokenizer.unk_token
        

    def preprocess_vqa(self, results):
        sources = []
        if self.base_desc_path is not None:
            image_path = Path(results['img_filename'][0])
            json_directory = image_path.parent.parent.parent.stem 

            with open(self.base_desc_path+'/'+json_directory +'/'+ f'{image_path.stem}.json', 'r') as f:
                desc = json.load(f)
            sources.extend(desc)
        return sources  
    
    def online_vqa(self, results):
        sources = []
        gt_bboxes_2d = []
        gt_bboxes_3d = copy.deepcopy(results['gt_bboxes_3d'])
        gt_bboxes_3d_points = gt_bboxes_3d.corners   
        gt_bboxes_points = gt_bboxes_3d_points.view(-1, 3)
        gt_bboxes_points = np.concatenate((gt_bboxes_points[:, :3], np.ones(gt_bboxes_points.shape[0])[:, None]), axis=1)
            
        if len(gt_bboxes_3d) >= 1:
            centers = torch.FloatTensor(max(self.n_gen, len(gt_bboxes_3d)), 2).uniform_(0, 20) 
            bbox_center = gt_bboxes_3d.center[:, :2] + 5 * (torch.rand_like(gt_bboxes_3d.center[:, :2]) * 2 - 1)
            centers = torch.cat([bbox_center, centers], dim=0)
            indices = torch.randperm(centers.size(0))[:self.n_gen]
            centers = centers[indices]

            for center in centers:
                objs_near = []
                for i in range(len(gt_bboxes_3d)):
                    gt_box = gt_bboxes_3d[i]
                    dis = torch.norm(gt_box.center[0, :2] - center)
                    if dis < 10:
                        objs_near.append(self.format_det_answer(i, gt_bboxes_3d, results))
                if len(objs_near) == 0:
                    answer = f"There are no objects nearby."
                else:
                    answer = "There are the following objects nearby:"
                    answer += ' '.join(objs_near)
                sources.append(
                [
                    {"from": 'human',
                    "value": f"What objects are there near the position ({format_number(center[0].item())}, {format_number(center[1].item())})?"},
                    {"from": 'gpt',
                    "value": f"{answer}",}
                    ]
            )
            
        return sources
    
    def format_det_answer(self, index, gt_bboxes_3d, results):
        x = gt_bboxes_3d.tensor[index][0].item()
        y = gt_bboxes_3d.tensor[index][1].item()
        z = gt_bboxes_3d.tensor[index][2].item()
        l = gt_bboxes_3d.tensor[index][3].item()
        w = gt_bboxes_3d.tensor[index][4].item()
        h = gt_bboxes_3d.tensor[index][5].item()
        yaw = gt_bboxes_3d.tensor[index][6].item()
        vx = gt_bboxes_3d.tensor[index][7].item()
        vy = gt_bboxes_3d.tensor[index][8].item()
        yaw = math.degrees(yaw)
        position = analyze_position(x, y, yaw)
        answer = f"{self.id2cat[results['gt_labels_3d'][index]]} in the {position} "
        answer += f"location: <{format_number(x)}, {format_number(y)}>, " 
        answer += f"length: {l:.1f}, width: {w:.1f}, height: {h:.1f}, "
        answer += f"angles in degrees: {format_number(yaw)}"
        if np.sqrt(vx**2 + vy**2) > 0.2:
            answer += f", velocity: <{format_number(vx)}, {format_number(vy)}>.  "  
        else:
            answer += "."

        return answer

    def __call__(self, results):
        traj = None
        prompt = f"You are driving a car."
        sources= []


        if self.use_meta_action:
            meta_action_qa = self.preprocess_vqa(results)[-1]# The last is meta action qa
            sources.append(meta_action_qa)
            meta_action = meta_action_qa[-1]['value'].split(' ')
            speed = meta_action[-2] 
            path = meta_action[-1]   
            cmd_speed = self.command2hot(self.SPEED_MAPPING.get(speed), 7)
            cmd_path = self.command2hot(self.PATH_MAPPING.get(path), 6)
            results['cmd_speed'] = cmd_speed
            results['cmd_path'] = cmd_path

        if not self.planning_qa_only:
            sources += self.preprocess_vqa(results)[:-1]
            online_sources = self.online_vqa(results)  
            sources += online_sources
            random.shuffle(sources)  

        if self.use_gen_token:
            planning_qa = [
                [{"from": 'human',
                "value": "Based on the above information, please provide a safe, executable, and reasonable planning trajectory for the ego car."},
                {"from": 'gpt',
                "value": "Here is the planning trajectory <waypoint_ego>"}]
            ]
            
            if self.is_decoupling:
                planning_qa = [
                    [{"from": 'human',
                    "value": "Based on the above information, please provide a safe, executable, and reasonable planning trajectory for the ego car."},
                    {"from": 'gpt',
                    "value": "Here is the planning trajectory <waypoint_ego> <path_waypoint_ego>"}]
                ]
        
        if not self.pretrain:
            if self.mix_qa_training:
                r = self.r_random_generator.uniform()
                if r < self.planning_qa_ratio:
                    if self.use_meta_action:
                        sources =[]
                        sources.append(meta_action_qa)
                    else:
                        sources =[]
                    if self.planning_qa_last:
                        sources += planning_qa
                    else:
                        sources = planning_qa + sources
                else:
                    self.shuffle_random_generator.shuffle(sources) 
            else:
                if self.planning_qa_last:
                    sources += planning_qa
                else:
                    sources = planning_qa + sources
  
        vqa_anno = [item for pair in sources for item in pair]

        if self.use_meta_action:
            new_speed_tokens = ["<maintain_moderate_speed>", "<stop>", "<maintain_slow_speed>", "<speed_up>",'<slow_down>','<maintain_fast_speed>','<slow_down_rapidly>']
            new_path_tokens = ["<lanefollow>", '<straight>', '<turn_left>','<change_lane_left>','<turn_right>','<change_lane_right>']
            num_new_tokens = self.tokenizer.add_tokens(new_speed_tokens, special_tokens = True)            
            num_new_tokens = self.tokenizer.add_tokens(new_path_tokens, special_tokens = True)  

        if self.use_gen_token:
            num_new_tokens = self.tokenizer.add_tokens(["<waypoint_ego>"], special_tokens = True)
            if self.is_decoupling:
                num_new_tokens = self.tokenizer.add_tokens(["<path_waypoint_ego>"], special_tokens = True)
 
        vqa_anno[0]['value'] = DEFAULT_IMAGE_TOKEN + '\n' + prompt + vqa_anno[0]['value']  

        if self.conv_template == 'llava_qwen2':
            vqa_converted = preprocess_qwen2([vqa_anno], self.tokenizer, True)
        else:
            vqa_converted = preprocess([vqa_anno], self.tokenizer, True)

        input_ids = vqa_converted['input_ids'][0]
        vlm_labels = vqa_converted['labels'][0] 
        if not self.pretrain:
           if self.planning_qa_last and (len(vqa_converted['input_ids'][0]) == self.tokenizer.model_max_length):
                print('Token indices sequence length is too long, only basic planning QA is reserved.')
                sources = planning_qa 
                vqa_anno = [item for pair in sources for item in pair]
                vqa_anno[0]['value'] = DEFAULT_IMAGE_TOKEN + '\n' + prompt + vqa_anno[0]['value']  
                
                if self.conv_template == 'llava_qwen2':
                    vqa_converted = preprocess_qwen2([vqa_anno], self.tokenizer, True)
                else:
                    vqa_converted = preprocess([vqa_anno], self.tokenizer, True)

                input_ids = vqa_converted['input_ids'][0]
                vlm_labels = vqa_converted['labels'][0]


        vlm_attn_mask = torch.ones(input_ids.shape).to(dtype=torch.int)
        results['input_ids'] = input_ids
        results['vlm_labels'] = vlm_labels
        results['vlm_attn_mask'] = vlm_attn_mask

        return results
    
    def command2hot(self,command,max_dim=6):
        cmd_one_hot = np.zeros(max_dim)
        cmd_one_hot[command] = 1
        return cmd_one_hot     
        
    def remove_object_numbers(self, text): # for clear data
        pattern = f'\s\(object \d+\)' 
        cleaned_text = re.sub(pattern, '', text)
        return cleaned_text

@PIPELINES.register_module()
class ResizeCropFlipRotImage():
    def __init__(self, data_aug_conf=None, with_2d=False, filter_invisible=True, training=True):
        self.data_aug_conf = data_aug_conf
        self.training = training
        self.min_size = 2.0
        self.with_2d = with_2d
        self.filter_invisible = filter_invisible

    def __call__(self, results):

        imgs = results['img']
        N = len(imgs)
        new_imgs = []
        assert self.data_aug_conf['rot_lim'] == (0.0, 0.0), "Rotation is not currently supported"
        resize, resize_dims, crop, flip, rotate = self._sample_augmentation()

        for i in range(N):
            img = Image.fromarray(np.uint8(imgs[i]))
            img, ida_mat = self._img_transform(
                img,
                resize=resize,
                resize_dims=resize_dims,
                crop=crop,
                flip=flip,
                rotate=rotate,
            )

            new_imgs.append(np.array(img).astype(np.float32))
            results['cam_intrinsic'][i][:3, :3] = ida_mat @ results['cam_intrinsic'][i][:3, :3]

        results['img'] = new_imgs
        results['lidar2img'] = [results['cam_intrinsic'][i] @ results['lidar2cam'][i] for i in range(len(results['lidar2cam']))]

        return results

    def _bboxes_transform(self, bboxes, centers2d, gt_labels, depths,resize, crop, flip):
        assert len(bboxes) == len(centers2d) == len(gt_labels) == len(depths)
        fH, fW = self.data_aug_conf["final_dim"]
        bboxes = bboxes * resize
        bboxes[:, 0] = bboxes[:, 0] - crop[0]
        bboxes[:, 1] = bboxes[:, 1] - crop[1]
        bboxes[:, 2] = bboxes[:, 2] - crop[0]
        bboxes[:, 3] = bboxes[:, 3] - crop[1]
        bboxes[:, 0] = np.clip(bboxes[:, 0], 0, fW)
        bboxes[:, 2] = np.clip(bboxes[:, 2], 0, fW)
        bboxes[:, 1] = np.clip(bboxes[:, 1], 0, fH) 
        bboxes[:, 3] = np.clip(bboxes[:, 3], 0, fH)
        keep = ((bboxes[:, 2] - bboxes[:, 0]) >= self.min_size) & ((bboxes[:, 3] - bboxes[:, 1]) >= self.min_size)


        if flip:
            x0 = bboxes[:, 0].copy()
            x1 = bboxes[:, 2].copy()
            bboxes[:, 2] = fW - x0
            bboxes[:, 0] = fW - x1
        bboxes = bboxes[keep]

        centers2d  = centers2d * resize
        centers2d[:, 0] = centers2d[:, 0] - crop[0]
        centers2d[:, 1] = centers2d[:, 1] - crop[1]
        centers2d[:, 0] = np.clip(centers2d[:, 0], 0, fW)
        centers2d[:, 1] = np.clip(centers2d[:, 1], 0, fH) 
        if flip:
            centers2d[:, 0] = fW - centers2d[:, 0]

        centers2d = centers2d[keep]
        gt_labels = gt_labels[keep]
        depths = depths[keep]

        return bboxes, centers2d, gt_labels, depths


    def _filter_invisible(self, bboxes, centers2d, gt_labels, depths):
        # filter invisible 2d bboxes
        assert len(bboxes) == len(centers2d) == len(gt_labels) == len(depths)
        fH, fW = self.data_aug_conf["final_dim"]
        indices_maps = np.zeros((fH,fW))
        tmp_bboxes = np.zeros_like(bboxes)
        tmp_bboxes[:, :2] = np.ceil(bboxes[:, :2])
        tmp_bboxes[:, 2:] = np.floor(bboxes[:, 2:])
        tmp_bboxes = tmp_bboxes.astype(np.int64)
        sort_idx = np.argsort(-depths, axis=0, kind='stable')
        tmp_bboxes = tmp_bboxes[sort_idx]
        bboxes = bboxes[sort_idx]
        depths = depths[sort_idx]
        centers2d = centers2d[sort_idx]
        gt_labels = gt_labels[sort_idx]
        for i in range(bboxes.shape[0]):
            u1, v1, u2, v2 = tmp_bboxes[i]
            indices_maps[v1:v2, u1:u2] = i
        indices_res = np.unique(indices_maps).astype(np.int64)
        bboxes = bboxes[indices_res]
        depths = depths[indices_res]
        centers2d = centers2d[indices_res]
        gt_labels = gt_labels[indices_res]

        return bboxes, centers2d, gt_labels, depths



    def _get_rot(self, h):
        return torch.Tensor(
            [
                [np.cos(h), np.sin(h)],
                [-np.sin(h), np.cos(h)],
            ]
        )

    def _img_transform(self, img, resize, resize_dims, crop, flip, rotate):
        ida_rot = torch.eye(2)
        ida_tran = torch.zeros(2)
        # adjust image
        img = img.resize(resize_dims)
        img = img.crop(crop)
        if flip:
            img = img.transpose(method=Image.FLIP_LEFT_RIGHT)
        img = img.rotate(rotate)

        # post-homography transformation
        ida_rot *= resize
        ida_tran -= torch.Tensor(crop[:2])
        if flip:
            A = torch.Tensor([[-1, 0], [0, 1]])
            b = torch.Tensor([crop[2] - crop[0], 0])
            ida_rot = A.matmul(ida_rot)
            ida_tran = A.matmul(ida_tran) + b
        A = self._get_rot(rotate / 180 * np.pi)
        b = torch.Tensor([crop[2] - crop[0], crop[3] - crop[1]]) / 2
        b = A.matmul(-b) + b
        ida_rot = A.matmul(ida_rot)
        ida_tran = A.matmul(ida_tran) + b
        ida_mat = torch.eye(3)
        ida_mat[:2, :2] = ida_rot
        ida_mat[:2, 2] = ida_tran
        return img, ida_mat

    def _sample_augmentation(self):
        H, W = self.data_aug_conf["H"], self.data_aug_conf["W"]
        fH, fW = self.data_aug_conf["final_dim"]
        if self.training:
            resize = np.random.uniform(*self.data_aug_conf["resize_lim"])
            resize_dims = (int(W * resize), int(H * resize))
            newW, newH = resize_dims
            crop_h = int((1 - np.random.uniform(*self.data_aug_conf["bot_pct_lim"])) * newH) - fH
            crop_w = int(np.random.uniform(0, max(0, newW - fW)))
            crop = (crop_w, crop_h, crop_w + fW, crop_h + fH)
            flip = False
            if self.data_aug_conf["rand_flip"] and np.random.choice([0, 1]):
                flip = True
            rotate = np.random.uniform(*self.data_aug_conf["rot_lim"])
        else:
            resize = max(fH / H, fW / W)
            resize_dims = (int(W * resize), int(H * resize))
            newW, newH = resize_dims
            crop_h = int((1 - np.mean(self.data_aug_conf["bot_pct_lim"])) * newH) - fH
            crop_w = int(max(0, newW - fW) / 2)
            crop = (crop_w, crop_h, crop_w + fW, crop_h + fH)
            flip = False
            rotate = 0
        return resize, resize_dims, crop, flip, rotate


@PIPELINES.register_module()
class LoadAnnoatationCriticalVQATest():
    def __init__(
            self, 
            tokenizer, 
            max_length,
            load_type=["conv", "planning", "counter"], 
            use_token=False,
            use_multi_modal_special_token=False,
            planning_qa_command=False,
            desc_qa=False,
            use_gen_token=False,
            merge_multiround_qa_into_one=False,
            ):
        self.tokenizer =  AutoTokenizer.from_pretrained(tokenizer,
                                            model_max_length=max_length,
                                            padding_side="right",
                                            use_fast=False,
                                            )
        # self.tokenizer.pad_token = self.tokenizer.unk_token
        self.load_type = load_type
        self.use_token = use_token
        self.use_multi_modal_special_token = use_multi_modal_special_token
        self.side = {
        'singapore': 'left',
        'boston': 'right',
    }
        self.template = [
                        "What can you tell about the current driving conditions from the images?",
                        "What can be observed in the panoramic images provided?",
                        "Can you provide a summary of the current driving scenario based on the input images?",
                        "What can you observe from the provided images regarding the driving conditions?",
                        "Please describe the current driving conditions based on the images provided.",
                        "Can you describe the current weather conditions and the general environment depicted in the images?",
                        "Please describe the current driving conditions based on the input images.",
                        "Could you summarize the current driving conditions based on the input images?",
                        "Please provide an overview of the current driving conditions based on the images.",
                        "Can you summarize what the panoramic images show?",
                        "Can you describe the overall conditions and environment based on the images?",
                        "Could you describe the overall environment and objects captured in the images provided?"
                        ]

        self.critical_object_template = [
                        "Where are the critical objects in the scene and what impact do they have on the ego vehicle?",
                        "Identify the significant objects in the scene and their specific impacts on the ego vehicle.",
                        "Can you pinpoint the critical objects in the scene and describe their influence on the ego vehicle?",
                        "Which objects in the scene are critical, and what effects do they have on the ego vehicle's movement?",
                        "Please describe the critical objects in the scene, their positions, and the influence they have on the ego vehicle."
                        ]

        self.command_template = [
                                "The current driving instruction is to turn left.",
                                "The current driving instruction is to turn right.",
                                "The current driving instruction is to go straight.",
                                "The current driving instruction is to drive following the lane.",
                                "The current driving instruction is to change lanes to the left.",
                                "The current driving instruction is to change lanes to the right."]

        if self.use_multi_modal_special_token:
            assert self.use_token
            self.special_token_list = [
                                        "<left_waypoint>",
                                        "<right_waypoint>",
                                        "<straight_waypoint>",
                                        "<follow_waypoint>",
                                        "<change_left_waypoint>",
                                        "<change_right_waypoint>"
                                        ]
        self.planning_qa_command = planning_qa_command
        self.desc_qa = desc_qa
        self.use_gen_token = use_gen_token
        if self.use_gen_token:
            assert not self.use_token
        self.merge_multiround_qa_into_one = merge_multiround_qa_into_one
        self.merge_qa_prompt = ['I will ask you three questions, and you need to answer them one by one.',
                                'The first question is: ',
                                'The second question is: ',
                                'The third question is: ',
                                ]
        
    def preprocess_vqa(self, results):
        sources = []
        question = str(random.choice(self.template))
        critical_object_question = str(random.choice(self.critical_object_template))
        if "critical_qa" in self.load_type:
                sources.append(
                    [
                        {"from": 'human',
                        "value": question},
                        {"from": 'gpt',
                        "value": ""}
                        ]
                )
                sources.append(
                            [
                                {"from": 'human',
                                "value": critical_object_question},
                                {"from": 'gpt',
                                "value": ""}
                                ]
                        )
                sources.append(
                        [
                            {"from": 'human',
                            "value": "Please describe your driving behavior and explain the reasons."},
                            {"from": 'gpt',
                            "value": ""}
                            ]
                    )
                if self.merge_multiround_qa_into_one:
                    sources = []
                    sources.append(
                            [
                                {"from": 'human',
                                "value": self.merge_qa_prompt[0] + ' ' + self.merge_qa_prompt[1] + question + ' ' + self.merge_qa_prompt[2] + critical_object_question + ' ' + self.merge_qa_prompt[3] + "Please describe your driving behavior and explain the reasons."},
                                {"from": 'gpt',
                                "value": ""}
                                ]
                        )
        if "planning" in self.load_type: # planning trajs
            sources.append(
                    [
                        {"from": 'human',
                        "value": "Please provide the planning trajectory for the ego car without reasons."},
                        {"from": 'gpt',
                        "value": ""}
                        ]
                )
        if "short" in self.load_type: # short driving action
            sources.append(
                    [
                        {"from": 'human',
                        "value": "Please shortly describe your driving action."},
                        {"from": 'gpt',
                        "value": ""}
                        ]
                )
        if "conv" in self.load_type: # conversation
            question = str(random.choice(self.template)) # detailed description
            sources.append(
                        [
                            {"from": 'human',
                            "value": question},
                            {"from": 'gpt',
                            "value": ""}
                            ]
                    )
        if "counter" in self.load_type:
            all_counters = pickle.load(open(os.path.join(self.base_counter_path + results['sample_idx']+'.pkl'), 'rb'))
            for data in all_counters:
                sources.append(
                        [
                            {"from": 'human',
                            "value": f"If you follow the trajectory {data['traj']}, what would happen?"},
                            {"from": 'gpt',
                            "value": ""}
                            ]
                    )

        
        return sources  
    

    def __call__(self, results):
        sources = self.preprocess_vqa(results)
        prompt = f"You are driving a car."


        if self.use_token:
            if not self.desc_qa:
                sources = []
            sources += [[{"from": 'human',
                "value": "Please provide the planning trajectory for the ego car without reasons."},
                {"from": 'gpt',
                "value": "Here is the planning trajectory <waypoint> <waypoint> <waypoint> <waypoint> <waypoint> <waypoint>"}]]
            if self.use_multi_modal_special_token:
                sources[-1][1]['value'] = sources[-1][1]['value'].replace("<waypoint>", self.special_token_list[results['command']])

        if self.use_gen_token:
            if not self.desc_qa:
                sources = []
            sources += [
                [{"from": 'human',
                "value": "Based on the above information, please provide a safe, executable, and reasonable planning trajectory for the ego car."},
                {"from": 'gpt',
                "value": "Here is the planning trajectory <waypoint_ego>"}]
            ]
        if self.planning_qa_command:
            drive_command = results['command']
            sources[-1][0]['value'] = ' ' + self.command_template[drive_command] + ' ' + sources[-1][0]['value']
        # num_new_tokens = self.tokenizer.add_tokens(["<waypoint>"], special_tokens = True)
        vlm_labels = [anno[0]['value'] for anno in sources]

        if self.use_token:
            vqa_anno = [item for pair in sources for item in pair]
            if not self.use_multi_modal_special_token :
                num_new_tokens = self.tokenizer.add_tokens(["<waypoint>"], special_tokens = True)
            else:
                # command "LEFT", "RIGHT", "STRAIGHT", "LANE FOLLOW", "CHANGE LANE LEFT",  "CHANGE LANE RIGHT"
                num_new_tokens = self.tokenizer.add_tokens(["<left_waypoint>"], special_tokens = True)
                num_new_tokens = self.tokenizer.add_tokens(["<right_waypoint>"], special_tokens = True)
                num_new_tokens = self.tokenizer.add_tokens(["<straight_waypoint>"], special_tokens = True)
                num_new_tokens = self.tokenizer.add_tokens(["<follow_waypoint>"], special_tokens = True)
                num_new_tokens = self.tokenizer.add_tokens(["<change_left_waypoint>"], special_tokens = True)
                num_new_tokens = self.tokenizer.add_tokens(["<change_right_waypoint>"], special_tokens = True)
            vqa_anno[0]['value'] = DEFAULT_IMAGE_TOKEN + '\n' + prompt + vqa_anno[0]['value']
            # if self.desc_qa:
            #     vqa_anno[-2]['value'] = DEFAULT_IMAGE_TOKEN + '\n' + prompt + vqa_anno[-2]['value']
        elif self.use_gen_token:
            vqa_anno = [item for pair in sources for item in pair]
            num_new_tokens = self.tokenizer.add_tokens(["<waypoint_ego>"], special_tokens = True)
            vqa_anno[0]['value'] = DEFAULT_IMAGE_TOKEN + '\n' + prompt + vqa_anno[0]['value']
        else:
            vqa_anno = [item for pair in sources for item in pair]
            vqa_anno[0]['value'] = DEFAULT_IMAGE_TOKEN + '\n' + prompt + vqa_anno[0]['value']
            # for anno in sources:
            #     anno[0]['value'] = DEFAULT_IMAGE_TOKEN + '\n' + prompt + anno[0]['value']  
            #     anno[1]['value'] = ''
        
        vqa_converted = preprocess(sources, self.tokenizer, has_image=True, training_mode=False, only_one_system_prompt = True)
        input_ids = vqa_converted['input_ids']

        results['input_ids'] = input_ids
        results['vlm_labels'] = vlm_labels
        
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        return repr_str



@PIPELINES.register_module()
class LoadAnnoatationMixCriticalVQATest(LoadAnnoatationCriticalVQATest):
    def __init__(
            self,
            with_history_vqa = False,
            single = False,
            conv_template = None,
            is_decoupling=False,
            use_meta_action = False,
            **kwargs
            ):
        super().__init__(**kwargs)
        self.with_history_vqa = with_history_vqa
        self.single = single
        self.conv_template = conv_template
        self.is_decoupling = is_decoupling
        self.use_meta_action = use_meta_action
        if self.conv_template is not None:
            conversation_lib.default_conversation = conversation_lib.conv_templates[self.conv_template]

        if self.conv_template == 'llava_llama_3':
            # TODO:check
            self.tokenizer.eos_token_id = self.tokenizer.convert_tokens_to_ids('<|eot_id|>')
            self.tokenizer.pad_token = self.tokenizer.eos_token
        elif self.conv_template == 'llava_qwen2':
            self.tokenizer.eos_token_id = self.tokenizer.convert_tokens_to_ids('<|im_end|>')
        else:
            self.tokenizer.pad_token = self.tokenizer.unk_token
    
        self.SPEED_SPT = ['<maintain_moderate_speed>','<stop>','<maintain_slow_speed>','<speed_up>','<slow_down>','<maintain_fast_speed>','<slow_down_rapidly>']

    def __call__(self, results):

        sources = self.preprocess_vqa(results)
        prompt = f"You are driving a car."

        if self.with_history_vqa:
  
            scene_change_obj = str(random.choice(critical_obj_sentences))
            sources.append([
                                {"from": 'human',
                                "value": scene_change_obj},
                                {"from": 'gpt',
                                "value": ""}
                                ]
                                )
            light_change = str(random.choice(traffic_light_sentences))
            sources.append([
                                {"from": 'human',
                                "value": light_change},
                                {"from": 'gpt',
                                "value": ""}
                                ]
                    )
            speed_change = "How has the current speed changed compared to the previous frames?"
            sources.append([
                                {"from": 'human',
                                "value": speed_change},
                                {"from": 'gpt',
                                "value": ""}
                                ]
                    )
            behavior_change = "What was my driving behavior in the previous frame?"
            sources.append([
                                {"from": 'human',
                                "value": behavior_change},
                                {"from": 'gpt',
                                "value": ""}
                                ]
                    )
            current_light_qa = str(random.choice(current_traffic_template))
            sources.append([
                                {"from": 'human',
                                "value": current_light_qa},
                                {"from": 'gpt',
                                "value": ""}
                                ]
                    )

            behavior_qa = "What is the current behavior of the vehicle?"
            sources.append([
                                {"from": 'human',
                                "value": behavior_qa},
                                {"from": 'gpt',
                                "value": ""}
                                ]
                    )

        if not self.desc_qa:
                sources = []

        if self.use_meta_action:
            spt = random.choice(self.SPEED_SPT)
            sources += [
                    [{"from": 'human',
                    "value": "What actions should the car be taking?"},
                    {"from": 'gpt',
                        "value": f"The car should be {spt}"}]
                    ]

        if self.use_gen_token:
            
            if self.is_decoupling:
                sources += [
                        [{"from": 'human',
                        "value": "Based on the above information, please provide a safe, executable, and reasonable planning trajectory for the ego car."},
                        {"from": 'gpt',
                        "value": "Here is the planning trajectory <waypoint_ego> <path_waypoint_ego>"}]
                    ]
            else:
                sources += [
                    [{"from": 'human',
                    "value": "Please provide the planning trajectory for the ego car without reasons."},
                    {"from": 'gpt',
                    "value": "Here is the planning trajectory <waypoint_ego>"}]
                ]
            
    
        if self.planning_qa_command:
            drive_command = results['command']
            sources[-1][0]['value'] = ' ' + self.command_template[drive_command] + ' ' + sources[-1][0]['value']
        vlm_labels = [anno[0]['value'] for anno in sources]
        
        if self.use_meta_action:
            new_speed_tokens = ["<maintain_moderate_speed>", "<stop>", "<maintain_slow_speed>", "<speed_up>",'<slow_down>','<maintain_fast_speed>','<slow_down_rapidly>']
            new_path_tokens = ["<lanefollow>", '<straight>', '<turn_left>','<change_lane_left>','<turn_right>','<change_lane_right>']
            num_new_tokens = self.tokenizer.add_tokens(new_speed_tokens, special_tokens = True)            
            num_new_tokens = self.tokenizer.add_tokens(new_path_tokens, special_tokens = True)   

        if self.use_gen_token:
            vqa_anno = [item for pair in sources for item in pair]
            num_new_tokens = self.tokenizer.add_tokens(["<waypoint_ego>"], special_tokens = True)
            if self.is_decoupling:
                num_new_tokens = self.tokenizer.add_tokens(["<path_waypoint_ego>"], special_tokens = True)

            if self.single:
                for i in range(len(vqa_anno)):
                    if i % 2 == 0:  # 检查i是否为偶数
                        vqa_anno[i]['value'] = DEFAULT_IMAGE_TOKEN + '\n' + prompt + vqa_anno[i]['value']
            else:
                vqa_anno[0]['value'] = DEFAULT_IMAGE_TOKEN + '\n' + prompt + vqa_anno[0]['value']
        else:
            for anno in sources:
                anno[0]['value'] = DEFAULT_IMAGE_TOKEN + '\n' + prompt + anno[0]['value']  
                anno[1]['value'] = ''
            vqa_anno = [item for pair in sources for item in pair]
        
        if self.conv_template == 'llava_llama_3':
            vqa_converted = preprocess_llama3([vqa_anno], self.tokenizer, True,  training_mode=False, only_one_system_prompt = False)
        elif self.conv_template == 'llava_qwen2':
            vqa_converted = preprocess_qwen2([vqa_anno], self.tokenizer, True, training_mode=False, only_one_system_prompt = False)
        else:
            vqa_converted = preprocess(sources, self.tokenizer, has_image=True, training_mode=False, only_one_system_prompt = False)

        
        input_ids = vqa_converted['input_ids']

        results['input_ids'] = input_ids
        results['vlm_labels'] = vlm_labels
        
        return results