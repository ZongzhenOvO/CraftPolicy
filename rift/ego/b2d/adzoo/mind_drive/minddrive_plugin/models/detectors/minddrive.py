# ------------------------------------------------------------------------
# Modified from Orion(https://github.com/xiaomi-mlab/Orion)
# Copyright (c) Xiaomi Corporation. All rights reserved.
# ------------------------------------------------------------------------
# Copyright (c) 2022 megvii-model. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from DETR3D (https://github.com/WangYueFt/detr3d)
# Copyright (c) 2021 Wang, Yue
# ------------------------------------------------------------------------
# Modified from mmdetection3d (https://github.com/open-mmlab/mmdetection3d)
# Copyright (c) OpenMMLab. All rights reserved.
# ------------------------------------------------------------------------

import torch
import torch.nn.functional as F
import torch.nn as nn
import copy
import mmcv
import re
import numpy as np

from mmcv.core import bbox3d2result
from mmcv.models import DETECTORS
from mmcv.models.detectors.mvx_two_stage import MVXTwoStageDetector
from mmcv.models.utils.grid_mask import GridMask
from mmcv.models.bricks import Linear
from mmcv.utils import auto_fp16
from mmcv.models.builder import HEADS, build_loss, build_head
from mmcv.models.utils.transformer import inverse_sigmoid
from transformers import AutoTokenizer, GenerationConfig

from ..utils.misc import locations
from ...datasets.data_utils.data_utils import preprocess_qwen2
from ...datasets.data_utils.constants import IGNORE_INDEX, WAYPOINT_TOKEN, \
                                                LEFT_WAYPOINT_TOKEN, RIGHT_WAYPOINT_TOKEN, \
                                                STRAIGHT_WAYPOINT_TOKEN, FOLLOW_WAYPOINT_TOKEN, \
                                                CHANGE_LEFT_WAYPOINT_TOKEN, CHANGE_RIGHT_WAYPOINT_TOKEN, \
                                                EGO_WAYPOINT_TOKEN,EGO_PATH_WAYPOINT_TOKEN,MAINTAIN_MODERATE_SPEED,\
                                                STOP,MAINTAIN_SLOW_SPEED,SPEED_UP,SLOW_DOWN,MAIN_FAST_SPEED,SLOW_DOWN_RAPIDLY,\
                                                DEFAULT_IMAGE_TOKEN, \
                                                LANEFOLLOW,STRAIGHT,TURN_LEFT,CHANGE_LANE_LEFT,TURN_RIGHT,CHANGE_LANE_RIGHT
from ..utils.llava_llama import LlavaLlamaForCausalLM, add_special_token
from ..utils.misc import load_model
from ..utils.positional_encoding import pos2posemb2d
from ..utils.misc import MLN
from ..utils.freeze_module import freeze_module
from ..utils.sb3_distributions import CategoricalDistribution
from ..utils import DistributionModule, PredictModel, py_sigmoid_focal_loss

# ignore the llava-qwen2-0.5b loading info
from transformers.utils import logging as hf_logging
hf_logging.set_verbosity_error()


SCENE_QUESTIONS = [
    "What can you tell about the current driving conditions from the images?",
    "Where are the critical objects in the scene and what impact do they have on the ego vehicle?",
    "What actions should the car be taking?",
]


SPEED_MAPPING = {
    0: '<maintain_moderate_speed>',
    1: '<stop>',
    2: '<maintain_slow_speed>',
    3: '<speed_up>',
    4: '<slow_down>',
    5: '<maintain_fast_speed>',
    6: '<slow_down_rapidly>'
}

PATH_MAPPING = {
    0: '<turn_left>',    
    1: '<turn_right>',     
    2: '<straight>',       
    3: '<lanefollow>',     
    4: '<change_lane_left>',
    5: '<change_lane_right>'
}

@DETECTORS.register_module()
class Minddrive(MVXTwoStageDetector):
    """Minddrive."""
    def __init__(self,
        save_path='./results_vlm/',
        use_grid_mask=False,
        embed_dims=256,
        LID=True,
        position_range=[-61.2, -61.2, -10.0, 61.2, 61.2, 10.0],
        depth_num=64,
        depth_start = 1,
        pts_voxel_layer=None,
        pts_voxel_encoder=None,
        pts_middle_encoder=None,
        pts_fusion_layer=None,
        img_backbone=None,
        pts_backbone=None,
        img_neck=None,
        pts_neck=None,
        pts_bbox_head=None,
        map_head=None,
        img_roi_head=None,
        img_rpn_head=None,
        lm_head=None,
        tokenizer=None,
        lm_model_type = None,
        train_cfg=None,
        test_cfg=None,
        stride=16,
        position_level=0,
        aux_2d_only=True,
        frozen=True,
        use_lora=False,
        full_train = False,
        pretrained=None,
        fp16_infer=False,
        fp16_eval=False,
        fp32_infer=False,
        fut_ts=6,
        fut_ps =20,
        freeze_backbone=False,
        use_col_loss = False,
        use_gen_token=False,
        use_meta_action = False,
        is_decoupling = False,
        with_bound_loss=True,
        loss_plan_reg=dict(type='L1Loss', loss_weight=0.25),
        loss_plan_bound=dict(type='PlanMapBoundLoss', loss_weight=0.1),
        loss_plan_col=dict(type='PlanCollisionLoss', loss_weight=1.0),
        loss_vae_gen=dict(type='ProbabilisticLoss', loss_weight=1.0),
        use_critical_qa=False,
        temporal_prompt_input=False,
        fine_tuning=False,
        use_critic_feature=False,
        enable_text_output=False,
    ):
        super(Minddrive, self).__init__(pts_voxel_layer, pts_voxel_encoder,
                             pts_middle_encoder, pts_fusion_layer,
                             img_backbone, pts_backbone, img_neck, pts_neck,
                             pts_bbox_head, img_roi_head, img_rpn_head,
                             train_cfg, test_cfg, pretrained)
        self.save_path = save_path
        self.grid_mask = GridMask(True, True, rotate=1, offset=False, ratio=0.5, mode=1, prob=0.7)
        self.use_grid_mask = use_grid_mask
        self.stride = stride
        self.use_col_loss = use_col_loss
        self.position_level = position_level
        self.aux_2d_only = aux_2d_only
        self.lm_model_type = lm_model_type
        self.use_meta_action = use_meta_action
        self.use_gen_token = use_gen_token

        self.query_pos = nn.Sequential(
            nn.Linear(396, embed_dims),
            nn.ReLU(),
            nn.Linear(embed_dims, embed_dims),
        )
        self.fut_ts = fut_ts
        self.fut_ps = fut_ps
        self.time_embedding = nn.Sequential(
            nn.Linear(embed_dims, embed_dims),
            nn.LayerNorm(embed_dims)
        )

        self.ego_pose_pe = MLN(156)
        self.pts_bbox_head.query_pos = self.query_pos
        self.pts_bbox_head.time_embedding = self.time_embedding
        self.pts_bbox_head.ego_pose_pe = self.ego_pose_pe
        if map_head is not None:
            self.map_head = build_head(map_head)
            self.map_head.query_pos = self.query_pos
            self.map_head.time_embedding = self.time_embedding
            self.map_head.ego_pose_pe = self.ego_pose_pe

        # init tokenizer
        self.tokenizer =  AutoTokenizer.from_pretrained(tokenizer,
                                    model_max_length=2048,
                                    padding_side="right",
                                    use_fast=False,
                                    )
        if self.lm_model_type == 'llama_v3':
            self.tokenizer.eos_token_id = self.tokenizer.convert_tokens_to_ids('<|eot_id|>')
            self.tokenizer.pad_token = self.tokenizer.eos_token
        elif self.lm_model_type == 'qwen2' or self.lm_model_type == 'qwen25_3B':
            self.tokenizer.eos_token_id = self.tokenizer.convert_tokens_to_ids('<|im_end|>')
        else:
            self.tokenizer.pad_token = self.tokenizer.unk_token
        
        self.position_range = nn.Parameter(torch.tensor(position_range), requires_grad=False)
        
        if LID:
            index  = torch.arange(start=0, end=depth_num, step=1).float()
            index_1 = index + 1
            bin_size = (self.position_range[3] - depth_start) / (depth_num * (1 + depth_num))
            coords_d = depth_start + bin_size * index * index_1
        else:
            index  = torch.arange(start=0, end=depth_num, step=1).float()
            bin_size = (self.position_range[3] - depth_start) / depth_num
            coords_d = depth_start + bin_size * index

        self.coords_d = nn.Parameter(coords_d, requires_grad=False)

        self.position_encoder = nn.Sequential(
                nn.Linear(depth_num*3, embed_dims*4),
                nn.ReLU(),
                nn.Linear(embed_dims*4, embed_dims),
            )
        
        if lm_head is not None:
            lm_kwargs = dict(use_gen_token=use_gen_token,use_critical_qa=use_critical_qa, use_meta_action=self.use_meta_action)
            self.lm_head = load_model(lm_head, use_lora, frozen, lm_kwargs, fp16_infer, full_train, self.lm_model_type, adapter_names=["action_expert", "decision_expert"])          

        self.is_decoupling = is_decoupling
        waypoint_token_idx = None
        if use_meta_action:
            add_special_token([MAINTAIN_MODERATE_SPEED,STOP,MAINTAIN_SLOW_SPEED,SPEED_UP,SLOW_DOWN,MAIN_FAST_SPEED,\
                SLOW_DOWN_RAPIDLY,LANEFOLLOW,STRAIGHT,TURN_LEFT,CHANGE_LANE_LEFT,TURN_RIGHT,CHANGE_LANE_RIGHT], tokenizer = self.tokenizer, model = self.lm_head) 
            meta_action_token_idx = self.tokenizer([MAINTAIN_MODERATE_SPEED,STOP,MAINTAIN_SLOW_SPEED,SPEED_UP,SLOW_DOWN,MAIN_FAST_SPEED,\
                SLOW_DOWN_RAPIDLY,LANEFOLLOW,STRAIGHT,TURN_LEFT,CHANGE_LANE_LEFT,TURN_RIGHT,CHANGE_LANE_RIGHT], add_special_tokens=False).input_ids     
            self.meta_action_token_idx = [item[0] for item in meta_action_token_idx]
            self.lm_head.config.meta_action_token_idx = self.meta_action_token_idx
        
            self.SPT_MAPPING = {
                '<maintain_moderate_speed>': 0,
                '<stop>':1,
                '<maintain_slow_speed>':2,
                '<speed_up>':3,
                '<slow_down>':4,
                '<maintain_fast_speed>':5,
                '<slow_down_rapidly>':6
            }
            self.PA_MAPPING= {
                '<lanefollow>': 0,
                '<straight>':1,
                '<turn_left>': 2,
                '<change_lane_left>':3,
                '<turn_right>': 4,
                '<change_lane_right>':5, 
            }
            self.action_distribution = CategoricalDistribution(action_dim=len(SPEED_MAPPING))
        
        if self.use_gen_token:
            add_special_token([EGO_WAYPOINT_TOKEN], tokenizer = self.tokenizer, model = self.lm_head)
            waypoint_token_idx = self.tokenizer(EGO_WAYPOINT_TOKEN, add_special_tokens=False).input_ids[0]
            self.lm_head.config.waypoint_token_idx = waypoint_token_idx
            if self.is_decoupling:
                waypoint_token_idx = [waypoint_token_idx]
                add_special_token([EGO_PATH_WAYPOINT_TOKEN], tokenizer = self.tokenizer, model = self.lm_head)
                waypoint_token_idx.append(self.tokenizer(EGO_PATH_WAYPOINT_TOKEN, add_special_tokens=False).input_ids[0])
                self.lm_head.config.waypoint_token_idx = waypoint_token_idx

            self.layer_dim = 4
            self.with_bound_loss = with_bound_loss
            self.with_cur = True
            if self.lm_model_type == 'llama_v3':
                self.present_distribution_in_channels = 2048
            elif self.lm_model_type == 'qwen2':
                self.present_distribution_in_channels = 896
            elif self.lm_model_type == 'qwen25_3B':
                self.present_distribution_in_channels = 2048
            else:
                self.present_distribution_in_channels = 4096
            self.future_distribution_in_channels = self.present_distribution_in_channels+12
            self.now_pred_in_channels = 64
            self.PROBABILISTIC = True
            self.latent_dim = 32
            self.MIN_LOG_SIGMA = -5.0
            self.MAX_LOG_SIGMA = 5.0
            self.FUTURE_DIM = 6
            self.N_GRU_BLOCKS = 3
            self.N_RES_LAYERS = 3
            self.embed_dims = embed_dims

            self.speed_mode = len(SPEED_MAPPING)
            self.path_mode = len(PATH_MAPPING)

            if self.use_meta_action:
                self.ego_fut_mode = self.speed_mode
                self.pw_ego_fut_mode = self.path_mode
            else:
                self.ego_fut_mode = self.path_mode

            self.present_distribution = DistributionModule(
                self.present_distribution_in_channels,
                self.latent_dim,
                min_log_sigma=self.MIN_LOG_SIGMA,
                max_log_sigma=self.MAX_LOG_SIGMA,
            )

            self.future_distribution = DistributionModule(
                self.future_distribution_in_channels,
                self.latent_dim,
                min_log_sigma=self.MIN_LOG_SIGMA,
                max_log_sigma=self.MAX_LOG_SIGMA,
            )

            assert self.present_distribution_in_channels%self.layer_dim == 0
            self.predict_model = PredictModel(
                in_channels=self.latent_dim,
                out_channels=self.present_distribution_in_channels,
                hidden_channels=int(self.present_distribution_in_channels/self.layer_dim),
                num_layers=self.layer_dim
            )
            ego_fut_decoder = []
            for _ in range(2):
                ego_fut_decoder.append(Linear(self.present_distribution_in_channels*2, self.present_distribution_in_channels*2))
                ego_fut_decoder.append(nn.ReLU())
            ego_fut_decoder.append(Linear(self.present_distribution_in_channels*2, self.ego_fut_mode*2))
            self.ego_fut_decoder = nn.Sequential(*ego_fut_decoder)

            self.loss_plan_reg = build_loss(loss_plan_reg)
            self.loss_plan_bound = build_loss(loss_plan_bound)
            if self.use_col_loss:
                self.loss_plan_col = build_loss(loss_plan_col)
            self.loss_vae_gen = build_loss(loss_vae_gen)
            if self.is_decoupling:
                self.pw_present_distribution = DistributionModule(
                    self.present_distribution_in_channels,
                    self.latent_dim,
                    min_log_sigma=self.MIN_LOG_SIGMA,
                    max_log_sigma=self.MAX_LOG_SIGMA,
                    )
                self.pw_future_distribution_in_channels = self.present_distribution_in_channels+ 40
                self.pw_future_distribution = DistributionModule(
                    self.pw_future_distribution_in_channels,
                    self.latent_dim,
                    min_log_sigma=self.MIN_LOG_SIGMA,
                    max_log_sigma=self.MAX_LOG_SIGMA,
                )
                self.pw_predict_model = PredictModel(
                in_channels=self.latent_dim,
                out_channels=self.present_distribution_in_channels,
                hidden_channels=int(self.present_distribution_in_channels/self.layer_dim),
                num_layers=self.layer_dim
                    )
                pw_ego_fut_decoder = []
                
                for _ in range(2):
                    pw_ego_fut_decoder.append(Linear(self.present_distribution_in_channels*2, self.present_distribution_in_channels*2))
                    pw_ego_fut_decoder.append(nn.ReLU())
                pw_ego_fut_decoder.append(Linear(self.present_distribution_in_channels*2, self.pw_ego_fut_mode*2))
                self.pw_ego_fut_decoder = nn.Sequential(*pw_ego_fut_decoder)
        
        if fp16_infer:
            self.img_backbone.half()
        self.fp16_infer = fp16_infer
        self.fp16_eval = fp16_eval
        assert fp16_infer if fp16_eval else True
        self.fp32_infer = fp32_infer
        assert not fp16_infer if fp32_infer else True

        self.freeze_backbone = freeze_backbone
        self.temporal_prompt_input = temporal_prompt_input
        self.fine_tuning = fine_tuning
        self.use_critic_feature = use_critic_feature
        self.enable_text_output = enable_text_output

    def reset(self):
        # reset memory in data collection
        if self.with_pts_bbox:
            self.pts_bbox_head.reset_memory()
        if self.with_map_head:
            self.map_head.reset_memory()

    @property
    def with_map_head(self):
        """bool: Whether the detector has a map head."""
        return hasattr(self, 'map_head') and self.map_head is not None
    
    @property
    def with_lm_head(self):
        """bool: Whether the detector has a lm head."""
        return hasattr(self, 'lm_head') and self.lm_head is not None

    def forward(self, mode=None, **data):
        if self.training:
            if self.fine_tuning:
                # decision expert fine-tuning
                return self.forward_fine_tuning(**data)
            else:
                # map / bbox / VLM training
                return self.forward_train(**data)
        else:
            if self.fine_tuning:
                if mode == 'collect_data':
                    # collect data for fine-tuning
                    return self.forward_test(**data)
                else:
                    # decision expert val stage in fine_tuning
                    return self.forward_fine_tuning(**data)
            else:
                # evaluation
                return self.forward_test(**data)

    def forward_fine_tuning(self, inputs_embeds=None, new_input_ids=None, **data):
        # convert to fp32, requires_grad is necessary for gradient backpropagation
        inputs_embeds = inputs_embeds.float().requires_grad_(True)
        meta_action_info = {
            'inputs_embeds':inputs_embeds,  # [bs, seq_len, embed_dim]
            'new_input_ids':new_input_ids,  # [bs, seq_len]
        } 
        self.lm_head.set_adapter("decision_expert") # only_train decision_expert lora

        # forward with decision_expert adapter to get meta action logits and log probs
        meta_action_logits = self.lm_head.forward_rl(meta_action_info)  # [bs, num_meta_action]

        results = [
            {
                "planning_logits": logits
            } for logits in meta_action_logits
        ]  # list of dict, each dict contains the logits for meta action prediction

        return results

    def post_process_trajs(self, trajs):
        # for fp16 inference
        trajs = trajs.to(torch.float32)
        # Integrate delta trajectory into absolute coordinates.
        trajs = trajs.cumsum(dim=-2)
        trajs = torch.nan_to_num(trajs)
        return trajs

    def _get_vlm_query(self, img_metas, batch_idx, query_idx):
        query = ""
        if not isinstance(img_metas[batch_idx], dict):
            return query
        vlm_labels = img_metas[batch_idx].get('vlm_labels')
        if hasattr(vlm_labels, 'data'):
            vlm_labels = vlm_labels.data
        if isinstance(vlm_labels, (list, tuple)) and query_idx < len(vlm_labels):
            query = str(vlm_labels[query_idx])
        return query

    def _append_generated_text(self, sample_generated_text, img_metas, batch_idx, query_idx, output_ids):
        sample_generated_text.append(
            dict(
                Q=self._get_vlm_query(img_metas, batch_idx, query_idx),
                A=self.tokenizer.batch_decode(output_ids, skip_special_tokens=False)[0],
            )
        )

    def _build_text_only_input_ids(self, question):
        vqa_anno = [
            {"from": "human", "value": f"{DEFAULT_IMAGE_TOKEN}\nYou are driving a car. {question}"},
            {"from": "gpt", "value": ""},
        ]
        vqa_converted = preprocess_qwen2(
            [vqa_anno], self.tokenizer, has_image=True, training_mode=False, only_one_system_prompt=False
        )
        input_ids_list = vqa_converted.get("input_ids", [])
        if len(input_ids_list) == 0:
            return None
        input_ids = input_ids_list[0][:self.tokenizer.model_max_length]
        return input_ids.unsqueeze(0)

    def _decode_scene_answer(self, output_ids, prompt_ids=None):
        # Robustly handle both return styles: [prompt + generated] or [generated only].
        decode_ids = output_ids
        if prompt_ids is not None and output_ids.shape[-1] > prompt_ids.shape[-1]:
            prompt_len = prompt_ids.shape[-1]
            if torch.equal(output_ids[:, :prompt_len], prompt_ids):
                decode_ids = output_ids[:, prompt_len:]

        answer = self.tokenizer.batch_decode(decode_ids, skip_special_tokens=False)[0].strip()
        answer = re.sub(r'^\.\s*', '', answer)
        # Normalize duplicated sentence-ending punctuation such as '..'.
        answer = re.sub(r'([.!?])\1+', r'\1', answer)
        answer = re.sub(r'\s{2,}', ' ', answer).strip()
        return answer

    def _generate_decoupled_text(self, image_embed, speed_command, path_command):
        # set decision expert adapter for text generation
        self.lm_head.set_adapter("decision_expert")
        outputs = []
        for question in SCENE_QUESTIONS:
            # with self.lm_head.disable_adapter():
            text_input_ids = self._build_text_only_input_ids(question)
            if text_input_ids is None:
                continue
            text_input_ids = text_input_ids.to(image_embed.device)
            output_ids, _, _, _ = self.lm_head.generate(
                inputs=text_input_ids,
                images=image_embed,
                do_sample=False,
                num_beams=1,
                max_new_tokens=128,
                use_cache=True,
            )
            answer = self._decode_scene_answer(output_ids, prompt_ids=text_input_ids)
            outputs.append(dict(Q=question, A=answer))
        
        # back to action expert adapter
        self.lm_head.set_adapter("action_expert")
        
        # reuse decision expert output to create planning QA
        speed_text = speed_command.replace('_', ' ')
        path_text = path_command.replace('_', ' ')
        outputs.append(
            dict(
                Q="What actions is the car currently taking?",
                A=f"The car is {speed_text}, following the route command to {path_text}.",
            )
        )
        
        return outputs
        
    def extract_img_feat(self, img):
        """Extract features of images."""
        B = img.size(0)

        if img is not None:
            if img.dim() == 6:
                img = img.flatten(1, 2)
            if img.dim() == 5 and img.size(0) == 1:
                img.squeeze_()
            elif img.dim() == 5 and img.size(0) > 1:
                B, N, C, H, W = img.size()
                img = img.reshape(B * N, C, H, W)
            if self.use_grid_mask:
                img = self.grid_mask(img)

            img_feats = self.img_backbone(img)
            if isinstance(img_feats, dict):
                img_feats = list(img_feats.values())
        else:
            return None

        if self.with_img_neck:
            img_feats = self.img_neck(img_feats)

        BN, C, H, W = img_feats[self.position_level].size()

        # keep downstream branch behavior in fp32 even when backbone/neck run under autocast
        img_feats_reshaped = img_feats[self.position_level].view(B, int(BN/B), C, H, W).float()

        return img_feats_reshaped

    @auto_fp16(apply_to=('img'), out_fp32=True)
    def extract_feat(self, img):
        """Extract features from images and points."""
        img_feats = self.extract_img_feat(img)
        return img_feats

    def prepare_location(self, img_metas, **data):
        pad_h, pad_w, _ = img_metas[0]['pad_shape'][0]
        bs, n = data['img_feats'].shape[:2]
        x = data['img_feats'].flatten(0, 1)
        location = locations(x, self.stride, pad_h, pad_w)[None].repeat(bs*n, 1, 1, 1)
        return location

    def position_embeding(self, data, memory_centers, img_metas):
        eps = 1e-5
        BN, H, W, _ = memory_centers.shape
        B = data['cam_intrinsic'].size(0)

        intrinsic = torch.stack([data['cam_intrinsic'][..., 0, 0], data['cam_intrinsic'][..., 1, 1]], dim=-1)
        intrinsic = torch.abs(intrinsic) / 1e3
        intrinsic = intrinsic.repeat(1, H*W, 1).view(B, -1, 2)
        LEN = intrinsic.size(1)

        num_sample_tokens = LEN

        pad_h, pad_w, _ = img_metas[0]['pad_shape'][0]
        memory_centers[..., 0] = memory_centers[..., 0] * pad_w
        memory_centers[..., 1] = memory_centers[..., 1] * pad_h

        D = self.coords_d.shape[0]

        memory_centers = memory_centers.detach().view(B, LEN, 1, 2)
        topk_centers = memory_centers.repeat(1, 1, D, 1)
        coords_d = self.coords_d.view(1, 1, D, 1).repeat(B, num_sample_tokens, 1 , 1)
        coords = torch.cat([topk_centers, coords_d], dim=-1)
        coords = torch.cat((coords, torch.ones_like(coords[..., :1])), -1)
        coords[..., :2] = coords[..., :2] * torch.maximum(coords[..., 2:3], torch.ones_like(coords[..., 2:3])*eps)

        coords = coords.unsqueeze(-1)

        img2lidars = data['lidar2img'].inverse()
        img2lidars = img2lidars.view(BN, 1, 1, 4, 4).repeat(1, H*W, D, 1, 1).view(B, LEN, D, 4, 4)

        coords3d = torch.matmul(img2lidars, coords).squeeze(-1)[..., :3]
        coords3d[..., 0:3] = (coords3d[..., 0:3] - self.position_range[0:3]) / (self.position_range[3:6] - self.position_range[0:3])
        coords3d = coords3d.reshape(B, -1, D*3)
      
        pos_embed  = inverse_sigmoid(coords3d)
        coords_position_embeding = self.position_encoder(pos_embed)

        return coords_position_embeding

    def forward_pts_train(self,
        gt_bboxes_3d,
        gt_labels_3d,
        gt_attr_labels,
        map_gt_bboxes_3d,
        map_gt_labels_3d,   
        img_metas,
        input_ids, 
        vlm_labels, 
        vlm_attn_mask,
        ego_fut_trajs,
        **data
    ):
        """Forward function for point cloud branch.
        Args:
            pts_feats (list[torch.Tensor]): Features of point cloud branch
            gt_bboxes_3d (list[:obj:`BaseInstance3DBoxes`]): Ground truth
                boxes for each sample.
            gt_labels_3d (list[torch.Tensor]): Ground truth labels for
                boxes of each sampole
            img_metas (list[dict]): Meta information of samples.
            gt_bboxes_ignore (list[torch.Tensor], optional): Ground truth
                boxes to be ignored. Defaults to None.
        Returns:
            dict: Losses of each branch.
        """
        B = data['img'].shape[0]
        location = self.prepare_location(img_metas, **data) # (6, 40, 40, 2)

        pos_embed = self.position_embeding(data, location, img_metas) # (1, 9600, 256)
        losses = dict()

        if self.with_map_head:
            outs_lane, map_query = self.map_head(img_metas, pos_embed, **data)
            vision_embeded_map = map_query
            device = gt_labels_3d[0].device
            map_gt_vecs_list = copy.deepcopy(map_gt_bboxes_3d)
            lane_pts = [F.pad(map_gt_bboxes.fixed_num_sampled_points.to(device),(0,1)) for map_gt_bboxes in map_gt_vecs_list]
            loss_inputs = [lane_pts, map_gt_labels_3d, outs_lane, img_metas]
            losses.update(self.map_head.loss(*loss_inputs))

        if self.with_pts_bbox:
            outs_bbox, det_query = self.pts_bbox_head(img_metas, pos_embed, outs_lane, **data)
            vision_embeded_obj = det_query
            loss_inputs = [gt_bboxes_3d, gt_labels_3d, outs_bbox, gt_attr_labels]
            if self.pts_bbox_head.pred_traffic_light_state:
                loss_inputs.append(data['traffic_state'])
                loss_inputs.append(data['traffic_state_mask'])
            if self.use_col_loss:
                loss, agent_outs = self.pts_bbox_head.loss(*loss_inputs)
            else:
                loss = self.pts_bbox_head.loss(*loss_inputs)
            losses.update(loss)
        

        if self.with_lm_head:
            if self.use_gen_token:
                vision_embeded = torch.cat([vision_embeded_obj, vision_embeded_map], dim=1) 
                vlm_loss, ego_feature = self.lm_head(input_ids=input_ids, attention_mask=vlm_attn_mask, labels=vlm_labels, images=vision_embeded, use_cache=False, return_ego_feature=True)
                losses.update(vlm_loss=vlm_loss[0])
                if self.is_decoupling:
                    if self.lm_model_type == 'qwen2':
                        ego_feature = ego_feature.reshape(B, -1, 896) 
                    elif self.lm_model_type == 'qwen25_3B':
                        ego_feature = ego_feature.reshape(B, -1, 2048)
                    current_states = ego_feature[:,0].unsqueeze(1)
                    pw_current_states = ego_feature[:,1].unsqueeze(1)
                else:
                    current_states = ego_feature.unsqueeze(1)

                distribution_comp = {}

                noise = None
                if self.training:
                    future_distribution_inputs = ego_fut_trajs.reshape(B, ego_fut_trajs.shape[1], -1)
                    if self.is_decoupling:
                        pw_future_distribution_inputs = data['path_points_future'].reshape(B, data['path_points_future'].shape[1], -1)

                if self.PROBABILISTIC:
                    sample, output_distribution = self.distribution_forward(
                        current_states, future_distribution_inputs, noise
                    )
                    distribution_comp = {**distribution_comp, **output_distribution}
                    if self.is_decoupling:
                        pw_distribution_comp = {}
                        pw_sample, pw_output_distribution = self.pw_distribution_forward(
                            pw_current_states, pw_future_distribution_inputs, noise
                        )
                        pw_distribution_comp = {**pw_distribution_comp, **pw_output_distribution}

                if self.is_decoupling:
                    hidden_states = ego_feature[:,0].unsqueeze(1)
                    pw_hidden_states = ego_feature[:,1].unsqueeze(1)
                    states_hs, future_states_hs = \
                        self.future_states_predict(B, sample, hidden_states, current_states)
                    pw_states_hs, pw_future_states_hs = \
                        self.pw_future_states_predict(B, pw_sample, pw_hidden_states, pw_current_states)
                    ego_query_hs = \
                        states_hs[:, :, 0, :].unsqueeze(1).permute(0, 2, 1, 3)
                    pw_ego_query_hs = \
                        pw_states_hs[:, :, 0, :].unsqueeze(1).permute(0, 2, 1, 3)     
                    ego_fut_trajs_list = []
                    for i in range(self.fut_ts):
                        outputs_ego_trajs = self.ego_fut_decoder(ego_query_hs[i]).reshape(B, self.ego_fut_mode, 2)
                        ego_fut_trajs_list.append(outputs_ego_trajs) 

                    pw_ego_fut_trajs_list = []
                    for i in range(self.fut_ps):
                        pw_outputs_ego_trajs = self.pw_ego_fut_decoder(pw_ego_query_hs[i]).reshape(B, self.pw_ego_fut_mode, 2)
                        pw_ego_fut_trajs_list.append(pw_outputs_ego_trajs)
                    # for path trajs
                    pw_ego_fut_preds = torch.stack(pw_ego_fut_trajs_list, dim=2)  # [B, pw_ego_fut_mode, fut_ps, 2]
                    # for speed trajs
                    ego_fut_preds = torch.stack(ego_fut_trajs_list, dim=2)  # [B, ego_fut_mode, fut_ts, 2]
                else:
                    hidden_states = ego_feature.unsqueeze(1)
                    states_hs, future_states_hs = \
                        self.future_states_predict(B, sample, hidden_states, current_states)
                    ego_query_hs = \
                        states_hs[:, :, 0, :].unsqueeze(1).permute(0, 2, 1, 3)
                
                    ego_fut_trajs_list = []
                    for i in range(self.fut_ts):
                        outputs_ego_trajs = self.ego_fut_decoder(ego_query_hs[i]).reshape(B, self.ego_fut_mode, 2)
                        ego_fut_trajs_list.append(outputs_ego_trajs)
                    # for fut trajs
                    ego_fut_preds = torch.stack(ego_fut_trajs_list, dim=2)  # [B, ego_fut_mode, fut_ts, 2]

                lane_scores = outs_lane['all_lane_cls_one2one'][-1]
                lane_preds = outs_lane['all_lane_preds_one2one'][-1]
                for p in range(self.map_head.n_control):
                    lane_preds[..., 3 * p].clamp_(min=self.map_head.pc_range[0], max=self.map_head.pc_range[3])
                    lane_preds[..., 3 * p + 1].clamp_(min=self.map_head.pc_range[1], max=self.map_head.pc_range[4])
                lane_preds = lane_preds.reshape(lane_preds.shape[0],lane_preds.shape[1],-1,3)[...,:2]
                
                if self.with_bound_loss:
                    if self.use_meta_action:
                        loss_plan_input = [ego_fut_preds, ego_fut_trajs[:,0], data['ego_fut_masks'][:,0,0], data['cmd_speed'][:,0,0], lane_preds, lane_scores]
                    else:
                        loss_plan_input = [ego_fut_preds, ego_fut_trajs[:,0], data['ego_fut_masks'][:,0,0], data['ego_fut_cmd'][:,0,0], lane_preds, lane_scores]
                else:
                    loss_plan_input = [ego_fut_preds, ego_fut_trajs[:,0], data['ego_fut_masks'][:,0,0], data['ego_fut_cmd'][:,0,0]]
                
                if self.use_col_loss:
                    loss_planning_dict = self.loss_planning(*loss_plan_input, **agent_outs)
                else:
                    loss_planning_dict = self.loss_planning(*loss_plan_input)
                losses.update(loss_planning_dict)
                loss_vae_gen = self.loss_vae_gen(distribution_comp, data['ego_fut_masks'][:,0,0])
                loss_vae_gen = torch.nan_to_num(loss_vae_gen)
                losses.update(loss_vae_gen=loss_vae_gen)
                if self.is_decoupling:
                    if self.with_bound_loss:
                        if self.use_meta_action:
                            loss_plan_input = [pw_ego_fut_preds, data['path_points_future'][:,0], data['path_future_mask'][:,0,0], data['cmd_path'][:,0,0], lane_preds, lane_scores]
                        else:
                            loss_plan_input = [pw_ego_fut_preds, data['path_points_future'][:,0], data['path_future_mask'][:,0,0], data['ego_fut_cmd'][:,0,0], lane_preds, lane_scores]
                    else:
                        loss_plan_input = [pw_ego_fut_preds, data['path_points_future'][:,0], data['path_future_mask'][:,0,0], data['ego_fut_cmd'][:,0,0]]

                    loss_planning_dict = self.loss_planning(*loss_plan_input, path_loss=True) 
                    loss_plan_dict = {}
                    loss_plan_dict = {f"pw_{k}": v for k, v in loss_planning_dict.items()}
                    losses.update(loss_plan_dict)

                    loss_vae_gen = self.loss_vae_gen(pw_distribution_comp, data['path_future_mask'][:,0,0])
                    loss_vae_gen = torch.nan_to_num(loss_vae_gen)
                    losses.update(loss_pw_vae_gen=loss_vae_gen)          
            else:
                vision_embeded = torch.cat([vision_embeded_obj, vision_embeded_map], dim=1) 
                vlm_loss= self.lm_head(input_ids=input_ids, attention_mask=vlm_attn_mask, labels=vlm_labels, images=vision_embeded, use_cache=False)
                losses.update(vlm_loss=vlm_loss[0])

        return losses

    def forward_train(self,
        img_metas=None,
        gt_bboxes_3d=None,
        gt_labels_3d=None,
        gt_attr_labels= None,
        map_gt_bboxes_3d=None,
        map_gt_labels_3d=None,
        input_ids=None,
        vlm_labels=None,
        vlm_attn_mask = None,
        gt_bboxes_ignore=None,
        map_gt_bboxes_ignore=None,
        ego_fut_trajs = None,
        **data
    ):
        """Forward training function.
        Args:
            points (list[torch.Tensor], optional): Points of each sample.
                Defaults to None.
            img_metas (list[dict], optional): Meta information of each sample.
                Defaults to None.
            gt_bboxes_3d (list[:obj:`BaseInstance3DBoxes`], optional):
                Ground truth 3D boxes. Defaults to None.
            gt_labels_3d (list[torch.Tensor], optional): Ground truth labels
                of 3D boxes. Defaults to None.
            gt_labels (list[torch.Tensor], optional): Ground truth labels
                of 2D boxes in images. Defaults to None.
            gt_bboxes (list[torch.Tensor], optional): Ground truth 2D boxes in
                images. Defaults to None.
            img (torch.Tensor optional): Images of each sample with shape
                (N, C, H, W). Defaults to None.
            proposals ([list[torch.Tensor], optional): Predicted proposals
                used for training Fast RCNN. Defaults to None.
            gt_bboxes_ignore (list[torch.Tensor], optional): Ground truth
                2D boxes in images to be ignored. Defaults to None.
        Returns:
            dict: Losses of different branches.
        """
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids, # [(76,)]
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id) # (1, 76)
        
        vlm_labels = torch.nn.utils.rnn.pad_sequence(vlm_labels, # [(76,)]
                                                batch_first=True,
                                                padding_value=IGNORE_INDEX) # (1, 76)
        vlm_attn_mask = torch.nn.utils.rnn.pad_sequence(vlm_attn_mask, # [(76,)]
                                                batch_first=True,
                                                padding_value=0) # (1, 76)
        
        input_ids = input_ids[:, :self.tokenizer.model_max_length] # 2048
        vlm_labels = vlm_labels[:, :self.tokenizer.model_max_length] # 2048
        vlm_attn_mask = vlm_attn_mask[:, :self.tokenizer.model_max_length].bool()

        img_metas = [img_meta[0] for img_meta in img_metas]

        data['img_feats'] = self.extract_feat(data['img'])
        
        losses = self.forward_pts_train(gt_bboxes_3d, gt_labels_3d, gt_attr_labels,map_gt_bboxes_3d, map_gt_labels_3d, img_metas,input_ids, vlm_labels, vlm_attn_mask, ego_fut_trajs,**data)
        
        loss, log_vars = self._parse_losses(losses)
        
        output = dict(loss=loss, log_vars=log_vars, num_samples=len(data['img_metas']))
        
        return output
  
    def forward_test(self, img_metas, **data):
        for key in data:
            if key in ['img', 'input_ids', 'gt_bboxes_3d', 'vlm_labels']:
                data[key] = data[key][0]
            else:
                value = data[key][0]
                if isinstance(value, (list, tuple)) and len(value) > 0 and torch.is_tensor(value[0]):
                    value = torch.stack(list(value), dim=0)
                data[key] = value
        
        return self.simple_test(img_metas[0], **data)

    def simple_test_pts(self, img_metas, **data):
        """Test function of point cloud branch."""
        B = data['img'].shape[0]
        location = self.prepare_location(img_metas, **data)
        pos_embed = self.position_embeding(data, location, img_metas)
        bbox_results = []
        lane_results = None
        if self.with_map_head:
            outs, map_query = self.map_head(img_metas, pos_embed, **data)
            vision_embeded_map = map_query
            lane_results = self.map_head.get_bboxes(outs, img_metas)

        if self.with_pts_bbox:
            outs, det_query = self.pts_bbox_head(img_metas, pos_embed, outs, **data)
            vision_embeded_obj = det_query
            if self.use_col_loss:
                bbox_list = self.pts_bbox_head.get_motion_bboxes(
                outs, img_metas)
                for bboxes, scores, labels, trajs in bbox_list:
                    bbox_result = bbox3d2result(bboxes, scores, labels)
                    bbox_result['trajs_3d'] = trajs.cpu()
                    bbox_results.append(bbox_result)
            else:
                bbox_list = self.pts_bbox_head.get_bboxes(
                    outs, img_metas)
                for bboxes, scores, labels in bbox_list:
                    bbox_results.append(bbox3d2result(bboxes, scores, labels))
    
        generated_text = [[] for _ in range(B)]
        # new for fine-tuning
        critic_feature = torch.zeros(B, device='cpu')
        infer_feature_list = [None for _ in range(B)]
        planning_info = [
            dict(
                planning_logits=None,
                spat_trajectories=None,
                speed_trajectories=None,
                final_log_prob=None,
                final_mode=None,
                critic_feature=None,
                infer_feature=None,
            ) for _ in range(B)
        ]
            
        if self.with_lm_head:
            vision_embeded = torch.cat([vision_embeded_obj, vision_embeded_map], dim=1) # (1, 513, 4096)
            # build extra critical feature for RL value net
            if self.use_critic_feature:
                pooled_obj = vision_embeded_obj.mean(dim=1)
                pooled_map = vision_embeded_map.mean(dim=1)
                critic_stats = torch.zeros((B, 3), device=vision_embeded.device, dtype=vision_embeded.dtype)
                critic_feature = torch.cat([pooled_obj, pooled_map, critic_stats], dim=1).detach().cpu()

            for b in range(B):
                history_input_output_id = []
                sample_generated_text = []
                sample_ego_fut_preds = None
                sample_pw_ego_fut_preds = None
                speed_command = None
                path_command = None

                for i, input_ids in enumerate(data['input_ids'][b]):
                    input_ids = input_ids.unsqueeze(0)
                    special_token_inputs = False
                    special_meta_action_inputs = False
                    if hasattr(self.lm_head.config,'waypoint_token_idx'):
                        if isinstance(self.lm_head.config.waypoint_token_idx,list):
                            for sptoken in self.lm_head.config.waypoint_token_idx:
                                if sptoken in input_ids:
                                    special_token_inputs = True
                                    break
                        else:
                            special_token_inputs = self.lm_head.config.waypoint_token_idx in input_ids
                        if isinstance(self.meta_action_token_idx, list):
                            for sptoken in self.meta_action_token_idx:
                                if sptoken in input_ids:
                                    special_meta_action_inputs = True
                                    break
                    if self.use_gen_token and special_meta_action_inputs:
                        ## --------- Decision phase ---------
                        ## set the adapter to 'decision expert' for high-level decision making
                        self.lm_head.set_adapter("decision_expert")
                        action_logits, inputs_embeds, new_input_ids = self.lm_head.inference_action_distribution(
                            inputs=input_ids,
                            images=vision_embeded[b:b + 1],
                            do_sample=True,
                            temperature=0.1,
                            top_p=0.75,
                            num_beams=1,
                            max_new_tokens=320,
                            use_cache=True,
                            )  # action_logits [1, speed_mode]
                        infer_feature = {
                            'inputs_embeds':inputs_embeds,
                            'new_input_ids':new_input_ids,
                        }
                        infer_feature_list[b] = infer_feature
                        # action distribution for high-level speed command
                        self.action_distribution.proba_distribution(action_logits=action_logits)

                        # sample the speed index
                        if self.fine_tuning:
                            # collecting data for fine-tuning
                            action_speed_idx = self.action_distribution.sample()
                        else:
                            # evaluation use argmax to get deterministic result
                            action_speed_idx = torch.argmax(action_logits)
                        
                        # rl related outputs for fine-tuning
                        action_log_prob = self.action_distribution.log_prob(action_speed_idx)  # [1]
                            
                        speed_command = SPEED_MAPPING.get(action_speed_idx.item(), '<unknown_speed>')

                        std_cmd_tensors = data['ego_fut_cmd'][b:b + 1, 0, 0]
                        
                        for cmd_tensor in std_cmd_tensors:
                            path_idx = torch.argmax(cmd_tensor).item()
                            path_command = PATH_MAPPING.get(path_idx, '<unknown_path>')

                        ## set the adapter to 'action expert' for low-level path generation
                        self.lm_head.set_adapter("action_expert")

                    elif self.use_gen_token and special_token_inputs: # must be the final round conversation
                        history_input_output_id.append(input_ids)
                        context_input_ids = torch.cat(history_input_output_id,dim=-1)
                        ego_feature = self.lm_head.inference_waypoints(
                            inputs=context_input_ids,
                            images=vision_embeded[b:b + 1],
                            do_sample=True,
                            temperature=0.1,
                            top_p=0.75,
                            num_beams=1,
                            max_new_tokens=320,
                            use_cache=True,
                            return_ego_feature=True
                        )
                        ego_feature = ego_feature.to(torch.float32)
                        if self.is_decoupling:
                            if self.lm_model_type == 'qwen2':
                                ego_feature = ego_feature.reshape(1, -1, 896)
                            elif self.lm_model_type == 'qwen25_3B':
                                ego_feature = ego_feature.reshape(1, -1, 2048)
                            current_states = ego_feature[:,0].unsqueeze(1)
                            pw_current_states = ego_feature[:,1].unsqueeze(1)
                        else:
                            current_states = ego_feature.unsqueeze(1)

                        distribution_comp = {}
                        noise = None
                        if self.PROBABILISTIC:
                            # Do probabilistic computation
                            sample, output_distribution = self.distribution_forward(
                                current_states, None, noise
                            )
                            distribution_comp = {**distribution_comp, **output_distribution}
                            if self.is_decoupling:
                                pw_distribution_comp = {}
                                pw_sample, pw_output_distribution = self.pw_distribution_forward(
                                    pw_current_states, None, noise
                                )
                                pw_distribution_comp = {**pw_distribution_comp, **pw_output_distribution}

                        if self.is_decoupling:
                            hidden_states = ego_feature[:,0].unsqueeze(1)
                            pw_hidden_states = ego_feature[:,1].unsqueeze(1)
                            states_hs, future_states_hs = \
                                self.future_states_predict(1, sample, hidden_states, current_states)
                            pw_states_hs, pw_future_states_hs = \
                                self.pw_future_states_predict(1, pw_sample, pw_hidden_states, pw_current_states)
                            ego_query_hs = \
                                states_hs[:, :, 0, :].unsqueeze(1).permute(0, 2, 1, 3)
                            pw_ego_query_hs = \
                                pw_states_hs[:, :, 0, :].unsqueeze(1).permute(0, 2, 1, 3)
                            ego_fut_trajs_list = []
                            for i in range(self.fut_ts):
                                outputs_ego_trajs = self.ego_fut_decoder(ego_query_hs[i]).reshape(1, self.ego_fut_mode, 2)
                                ego_fut_trajs_list.append(outputs_ego_trajs)

                            pw_ego_fut_trajs_list = []
                            for i in range(self.fut_ps):
                                pw_outputs_ego_trajs = self.pw_ego_fut_decoder(pw_ego_query_hs[i]).reshape(1, self.pw_ego_fut_mode, 2)
                                pw_ego_fut_trajs_list.append(pw_outputs_ego_trajs)
                            # for path trajs
                            sample_pw_ego_fut_preds = torch.stack(pw_ego_fut_trajs_list, dim=2)  # [1, pw_ego_fut_mode, fut_ps, 2]
                            # for speed trajs
                            sample_ego_fut_preds = torch.stack(ego_fut_trajs_list, dim=2)  # [1, ego_fut_mode, fut_ts, 2]
                            # post process for finetuning
                            speed_trajs = self.post_process_trajs(sample_ego_fut_preds[0])  # [ego_fut_mode, fut_ts, 2]
                        else:
                            hidden_states = ego_feature.unsqueeze(1)
                            states_hs, future_states_hs = \
                                self.future_states_predict(1, sample, hidden_states, current_states)
                            ego_query_hs = \
                                states_hs[:, :, 0, :].unsqueeze(1).permute(0, 2, 1, 3)
                        
                            ego_fut_trajs_list = []
                            for i in range(self.fut_ts):
                                outputs_ego_trajs = self.ego_fut_decoder(ego_query_hs[i]).reshape(1, self.ego_fut_mode, 2)
                                ego_fut_trajs_list.append(outputs_ego_trajs)
                            # fut trajs
                            sample_ego_fut_preds = torch.stack(ego_fut_trajs_list, dim=2)  # [1, ego_fut_mode, fut_ts, 2]
                            # post process for finetuning
                            speed_trajs = self.post_process_trajs(sample_ego_fut_preds[0])  # [ego_fut_mode, fut_ts, 2]

                    else:
                        history_input_output_id.append(input_ids)
                        context_input_ids = torch.cat(history_input_output_id, dim=-1)
                        output_ids, inputs_embeds, output_embeds, new_input_ids = self.lm_head.generate(
                            inputs=context_input_ids,
                            images=vision_embeded[b:b + 1],
                            do_sample=True,
                            temperature=0.1,
                            top_p=0.75,
                            num_beams=1,
                            max_new_tokens=320,
                            use_cache=True
                        )
                        self._append_generated_text(sample_generated_text, img_metas, b, i, output_ids)
                        history_input_output_id.append(output_ids)

                full_match = False

                if self.use_gen_token and sample_ego_fut_preds is not None:
                    if self.use_meta_action:
                        speed_value = self.SPT_MAPPING[speed_command]
                        path_value = self.PA_MAPPING[path_command]
                        cmd_speed = self.command2hot(speed_value, max_dim=self.speed_mode)
                        cmd_path = self.command2hot(path_value, max_dim=self.path_mode)
                        lat_onehot = torch.tensor(cmd_speed, device=sample_ego_fut_preds.device).unsqueeze(0)
                        lon_onehot = torch.tensor(cmd_path, device=sample_ego_fut_preds.device).unsqueeze(0)
                        if self.is_decoupling:
                            mask_active_cmd = lat_onehot == 1
                            pw_mask_active_cmd = lon_onehot == 1
                    else:
                        mask_active_cmd = data['ego_fut_cmd'][b:b + 1, 0, 0] == 1

                    sample_ego_fut_preds_inactive = sample_ego_fut_preds[~mask_active_cmd]
                    sample_ego_fut_preds = sample_ego_fut_preds[mask_active_cmd].flatten(0,1) # (fut_ts, 2)
                    if self.is_decoupling and sample_pw_ego_fut_preds is not None:
                        if not self.use_meta_action:
                            sample_pw_ego_fut_preds_inactive = sample_pw_ego_fut_preds[~mask_active_cmd]
                            sample_pw_ego_fut_preds = sample_pw_ego_fut_preds[mask_active_cmd].flatten(0,1) # (pw_ego_fut_mode, 2)
                        else:
                            sample_pw_ego_fut_preds_inactive = sample_pw_ego_fut_preds[~pw_mask_active_cmd]
                            sample_pw_ego_fut_preds = sample_pw_ego_fut_preds[pw_mask_active_cmd].flatten(0,1) # (pw_ego_fut_mode, 2)
                elif not self.use_gen_token and len(sample_generated_text) > 0:
                    traj = sample_generated_text[0]['A'][0]
                    full_match = re.search(r'\[PT, \((\+?[\d\.-]+, \+?[\d\.-]+)\)(, \(\+?[\d\.-]+, \+?[\d\.-]+\))*\]', traj)

                    if full_match:
                        coordinates_matches = re.findall(r'\(\+?[\d\.-]+, \+?[\d\.-]+\)', full_match.group(0))
                        coordinates = [tuple(map(float, re.findall(r'-?\d+\.\d+', coord))) for coord in coordinates_matches]
                        coordinates_array = np.array(coordinates)
                        sample_ego_fut_preds = torch.tensor(coordinates_array)

                if (self.use_gen_token and sample_ego_fut_preds is not None) or full_match:
                    sample_ego_fut_preds = sample_ego_fut_preds.to(torch.float32) # for fp16 infer

                    ego_fut_pred = sample_ego_fut_preds.cumsum(dim=-2)
                    if self.is_decoupling and sample_pw_ego_fut_preds is not None:
                        pw_ego_fut_pred = sample_pw_ego_fut_preds.cumsum(dim=-2)

                    lane_results[b]['ego_fut_preds'] = torch.nan_to_num(ego_fut_pred)  # [fut_ts, 2]
                    lane_results[b]['ego_fut_cmd'] = data['ego_fut_cmd'][b:b + 1]

                    if self.is_decoupling and sample_pw_ego_fut_preds is not None:
                        lane_results[b]['pw_ego_fut_pred'] = torch.nan_to_num(pw_ego_fut_pred)  # [fut_ps, 2]
                    if self.use_meta_action:
                        lane_results[b]['speed_value'] = speed_value
                        lane_results[b]['path_value'] = path_value
                else:
                    lane_results[b]['ego_fut_preds'] = torch.zeros((6, 2), dtype=torch.float32).to(location.device)
                    lane_results[b]['ego_fut_cmd'] = data['ego_fut_cmd'][b:b + 1]

                cmd_idx = int(torch.argmax(data['ego_fut_cmd'][b, 0, 0]).item())
                mode_idx = int(action_speed_idx.item())
                planning_info[b]['planning_logits'] = action_logits.squeeze(0)  # [ego_fut_mode] / [speed_mode]
                planning_info[b]['final_mode'] = torch.tensor([cmd_idx, mode_idx], dtype=torch.long)  # [cmd_idx, mode_idx]
                planning_info[b]['final_log_prob'] = action_log_prob  # [1]
                planning_info[b]['speed_trajectories'] = speed_trajs  # [ego_fut_mode, fut_ts, 2]
                planning_info[b]['spat_trajectories'] = lane_results[b]['pw_ego_fut_pred']  # [fut_ps, 2]

                if self.enable_text_output and self.use_gen_token:
                    generated_text[b] = self._generate_decoupled_text(
                        vision_embeded[b:b + 1],
                        speed_command=speed_command,
                        path_command=path_command,
                    )
                else:
                    generated_text[b] = sample_generated_text

        for b in range(B):
            planning_info[b]['critic_feature'] = critic_feature[b]
            planning_info[b]['infer_feature'] = infer_feature_list[b]

        return bbox_results, generated_text, lane_results, planning_info
    
    def simple_test(self, img_metas, **data):
        """Test function without augmentaiton."""    
        data['img_feats'] = self.extract_feat(data['img']) 

        bbox_list = [dict() for i in range(len(img_metas))]
        if data['img'].dim() == 4:  # [6,3,640,640]
            data['img'] = data['img'].unsqueeze(0)  # (1,6,3,640,640)
        bbox_pts, generated_text, lane_results, planning_info = self.simple_test_pts(img_metas, **data)
        
        for batch_idx, (result_dict, pts_bbox) in enumerate(zip(bbox_list, bbox_pts)):
            result_dict['pts_bbox'] = pts_bbox

        for batch_idx, result_dict in enumerate(bbox_list):
            result_dict['text_out'] = generated_text[batch_idx]
            
            if lane_results is not None and len(lane_results) > batch_idx:
                result_dict['pts_bbox'].update(lane_results[batch_idx])
            
            # RL related info for fine-tuning
            if planning_info is not None and len(planning_info) > batch_idx:
                result_dict.update(planning_info[batch_idx])
       
        return bbox_list

    def command2hot(self,command,max_dim=6):
        cmd_one_hot = np.zeros(max_dim)
        cmd_one_hot[command] = 1
        return cmd_one_hot

    def future_states_predict(self, batch_size, sample, hidden_states, current_states):

        future_prediction_input = sample.unsqueeze(0).expand(self.fut_ts, -1, -1, -1) # (6, 1, 32, 1)
        #
        # future_states = self.future_prediction(future_prediction_input, hidden_state)
        future_prediction_input = future_prediction_input.reshape(self.fut_ts, -1, self.latent_dim) # (6, 1, 32)

        hidden_states = hidden_states.permute(1,0,2)
        if self.lm_model_type == 'llama_v3':
            hidden_state = hidden_states.reshape(self.layer_dim, -1, int(2048/4))
        elif self.lm_model_type == 'qwen2':
            hidden_state = hidden_states.reshape(self.layer_dim, -1, int(896/4))
        elif self.lm_model_type == 'qwen25_3B':
            hidden_state = hidden_states.reshape(self.layer_dim, -1, int(2048/4))
        else:
            hidden_state = hidden_states.reshape(self.layer_dim, -1, int(4096/4))
        # future_states, future_hidden = self.state_gru(future_prediction_input, hidden_state)
        future_states = self.predict_model(future_prediction_input, hidden_state.contiguous()) # (6, 1, 4096)

        current_states_hs = current_states.unsqueeze(0).repeat(self.fut_ts, 1, 1, 1)
        future_states_hs = future_states.reshape(self.fut_ts, batch_size, -1, future_states.shape[2]) # （6，1，1，4096）

        if self.with_cur:
            states_hs = torch.cat((current_states_hs, future_states_hs), dim=-1)
        else:
            states_hs = future_states_hs

        return states_hs, future_states_hs
    
    def pw_future_states_predict(self, batch_size, sample, hidden_states, current_states):

        future_prediction_input = sample.unsqueeze(0).expand(self.fut_ps, -1, -1, -1) # (6, 1, 32, 1)
        #
        # future_states = self.future_prediction(future_prediction_input, hidden_state)
        future_prediction_input = future_prediction_input.reshape(self.fut_ps, -1, self.latent_dim) # (6, 1, 32)

        hidden_states = hidden_states.permute(1,0,2)
        if self.lm_model_type == 'llama_v3':
            hidden_state = hidden_states.reshape(self.layer_dim, -1, int(2048/4))
        elif self.lm_model_type == 'qwen2':
            hidden_state = hidden_states.reshape(self.layer_dim, -1, int(896/4))
        elif self.lm_model_type == 'qwen25_3B':
            hidden_state = hidden_states.reshape(self.layer_dim, -1, int(2048/4))
        else:
            hidden_state = hidden_states.reshape(self.layer_dim, -1, int(4096/4))
        # future_states, future_hidden = self.state_gru(future_prediction_input, hidden_state)
        future_states = self.pw_predict_model(future_prediction_input, hidden_state.contiguous()) # (6, 1, 4096)

        current_states_hs = current_states.unsqueeze(0).repeat(self.fut_ps, 1, 1, 1)
        future_states_hs = future_states.reshape(self.fut_ps, batch_size, -1, future_states.shape[2]) # （6，1，1，4096）

        if self.with_cur:
            states_hs = torch.cat((current_states_hs, future_states_hs), dim=-1)
        else:
            states_hs = future_states_hs

        return states_hs, future_states_hs

    def distribution_forward(self, present_features, future_distribution_inputs=None, noise=None):
        """
        Parameters
        ----------
            present_features: 5-D output from dynamics module with shape (b, 1, c, h, w)
            future_distribution_inputs: 5-D tensor containing labels shape (b, s, cfg.PROB_FUTURE_DIM, h, w)
            noise: a sample from a (0, 1) gaussian with shape (b, s, latent_dim). If None, will sample in function

        Returns
        -------
            sample: sample taken from present/future distribution, broadcast to shape (b, s, latent_dim, h, w)
            present_distribution_mu: shape (b, s, latent_dim)
            present_distribution_log_sigma: shape (b, s, latent_dim)
            future_distribution_mu: shape (b, s, latent_dim)
            future_distribution_log_sigma: shape (b, s, latent_dim)
        """

        b = present_features.shape[0]
        c = present_features.shape[1]
        present_mu, present_log_sigma = self.present_distribution(present_features) # (1, 1, 32)

        future_mu, future_log_sigma = None, None
        if future_distribution_inputs is not None:
            # Concatenate future labels to z_t
            # future_features = future_distribution_inputs[:, 1:].contiguous().view(b, 1, -1, h, w)
            future_features = torch.cat([present_features, future_distribution_inputs], dim=2)
            future_mu, future_log_sigma = self.future_distribution(future_features)

        if noise is None:
            if self.training:
                noise = torch.randn_like(present_mu)
            else:
                noise = torch.randn_like(present_mu)

        if self.training:
            mu = future_mu
            sigma = torch.exp(future_log_sigma)
        else:
            mu = present_mu
            sigma = torch.exp(present_log_sigma)
        sample = mu + sigma * noise # （1, 1, 32）

        # Spatially broadcast sample to the dimensions of present_features
        sample = sample.permute(0, 2, 1).expand(b, self.latent_dim, c)
        
        output_distribution = {
            'present_mu': present_mu,
            'present_log_sigma': present_log_sigma,
            'future_mu': future_mu,
            'future_log_sigma': future_log_sigma,
        }

        return sample, output_distribution

    def pw_distribution_forward(self, present_features, future_distribution_inputs=None, noise=None):
        """
        Parameters
        ----------
            present_features: 5-D output from dynamics module with shape (b, 1, c, h, w)
            future_distribution_inputs: 5-D tensor containing labels shape (b, s, cfg.PROB_FUTURE_DIM, h, w)
            noise: a sample from a (0, 1) gaussian with shape (b, s, latent_dim). If None, will sample in function

        Returns
        -------
            sample: sample taken from present/future distribution, broadcast to shape (b, s, latent_dim, h, w)
            present_distribution_mu: shape (b, s, latent_dim)
            present_distribution_log_sigma: shape (b, s, latent_dim)
            future_distribution_mu: shape (b, s, latent_dim)
            future_distribution_log_sigma: shape (b, s, latent_dim)
        """

        b = present_features.shape[0]
        c = present_features.shape[1]
        present_mu, present_log_sigma = self.pw_present_distribution(present_features) # (1, 1, 32)

        future_mu, future_log_sigma = None, None
        if future_distribution_inputs is not None:
            # Concatenate future labels to z_t
            # future_features = future_distribution_inputs[:, 1:].contiguous().view(b, 1, -1, h, w)
            future_features = torch.cat([present_features, future_distribution_inputs], dim=2)
            future_mu, future_log_sigma = self.pw_future_distribution(future_features)

        if noise is None:
            if self.training:
                noise = torch.randn_like(present_mu)
            else:
                noise = torch.randn_like(present_mu)

        if self.training:
            mu = future_mu
            sigma = torch.exp(future_log_sigma)
        else:
            mu = present_mu
            sigma = torch.exp(present_log_sigma)
        sample = mu + sigma * noise # （1, 1, 32）

        # Spatially broadcast sample to the dimensions of present_features
        sample = sample.permute(0, 2, 1).expand(b, self.latent_dim, c)
        
        output_distribution = {
            'present_mu': present_mu,
            'present_log_sigma': present_log_sigma,
            'future_mu': future_mu,
            'future_log_sigma': future_log_sigma,
        }

        return sample, output_distribution

    def loss_planning(self,
                      ego_fut_preds,
                      ego_fut_gt,
                      ego_fut_masks,
                      ego_fut_cmd,
                      lane_preds = None,
                      lane_score_preds = None,
                      agent_preds= None,
                      agent_fut_preds= None,
                      agent_score_preds= None,
                      agent_fut_cls_preds= None,
                      path_loss = False,
                      ):
        """"Loss function for ego vehicle planning.
        Args:
            ego_fut_preds (Tensor): [B, ego_fut_mode, fut_ts, 2]
            ego_fut_gt (Tensor): [B, fut_ts, 2]
            ego_fut_masks (Tensor): [B, fut_ts]
            ego_fut_cmd (Tensor): [B, ego_fut_mode]
            lane_preds (Tensor): [B, num_vec, num_pts, 2]
            lane_score_preds (Tensor): [B, num_vec, 3]
            agent_preds (Tensor): [B, num_agent, 2]
            agent_fut_preds (Tensor): [B, num_agent, fut_mode, fut_ts, 2]
            agent_score_preds (Tensor): [B, num_agent, 10]
            agent_fut_cls_scores (Tensor): [B, num_agent, fut_mode]
        Returns:
            loss_plan_reg (Tensor): planning reg loss.
            loss_plan_bound (Tensor): planning map boundary constraint loss.
            loss_plan_col (Tensor): planning col constraint loss.
            loss_plan_dir (Tensor): planning directional constraint loss.
        """
        if path_loss:
            self.mode = self.pw_ego_fut_mode
            use_col_loss = False
        else:
            self.mode = self.ego_fut_mode

            if self.use_col_loss:
                use_col_loss = True
            else:
                use_col_loss = False
        ego_fut_gt = ego_fut_gt.unsqueeze(1).repeat(1, self.mode , 1, 1)
        loss_plan_l1_weight = ego_fut_cmd[..., None, None] * ego_fut_masks[:, None, :, None] # ego_fut_masks (4,6) ego_fut_cmd (4,6)
        loss_plan_l1_weight = loss_plan_l1_weight.repeat(1, 1, 1, 2) # 4 6 6 1

        loss_plan_l1 = self.loss_plan_reg(
            ego_fut_preds, # (4, 6, 6, 2)
            ego_fut_gt,
            loss_plan_l1_weight
        )

        if lane_preds is not None and lane_score_preds is not None:
            loss_plan_bound = self.loss_plan_bound(
                ego_fut_preds[ego_fut_cmd==1],
                lane_preds,
                lane_score_preds,
                weight=ego_fut_masks,
                denormalize=False,
            )
        if use_col_loss:
            loss_plan_col = self.loss_plan_col(
                ego_fut_preds[ego_fut_cmd==1],
                agent_preds,
                agent_fut_preds,
                agent_score_preds,
                agent_fut_cls_preds,
                weight=ego_fut_masks[:, :, None].repeat(1, 1, 2)
            )

        loss_plan_dict = dict()
        loss_plan_dict['loss_plan_reg'] = torch.nan_to_num(loss_plan_l1)
        if lane_preds is not None and lane_score_preds is not None:
            loss_plan_dict['loss_plan_bound'] = torch.nan_to_num(loss_plan_bound)
        if use_col_loss:
            loss_plan_dict['loss_plan_col'] = torch.nan_to_num(loss_plan_col)

        return loss_plan_dict
