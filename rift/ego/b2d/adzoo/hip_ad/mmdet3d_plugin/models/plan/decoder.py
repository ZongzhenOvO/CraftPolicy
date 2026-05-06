import torch
import numpy as np
from mmcv.core.bbox.builder import BBOX_CODERS
from ...core.box3d import *
from ...models.det.decoder import *


SPEED_AREAS = [
    (0, 0.4),
    (0.4, 3),
    (3, 999),
]


def check_collision(boxes1, boxes2):
    """
    Batched SAT collision detection for one-to-one BEV oriented boxes.

    Parameters
    ----------
    boxes1 : torch.Tensor
        Tensor with shape [N, 7], [x, y, z, w, l, h, yaw].
    boxes2 : torch.Tensor
        Tensor with shape [N, 7], [x, y, z, w, l, h, yaw].

    Returns
    -------
    torch.BoolTensor
        Tensor with shape [N], True indicates collision.
    """
    if boxes1.ndim != 2 or boxes2.ndim != 2 or boxes1.shape[1] < 7 or boxes2.shape[1] < 7:
        raise ValueError("check_collision expects boxes1/boxes2 with shape [N, 7]")
    if boxes1.shape[0] != boxes2.shape[0]:
        raise ValueError("check_collision expects the same number of boxes in boxes1 and boxes2")

    num_boxes = boxes1.shape[0]
    if num_boxes == 0:
        return torch.zeros(0, dtype=torch.bool, device=boxes1.device)

    centers1 = boxes1[:, [X, Y]]
    centers2 = boxes2[:, [X, Y]]
    half_w1 = 0.5 * boxes1[:, W]
    half_l1 = 0.5 * boxes1[:, L]
    half_w2 = 0.5 * boxes2[:, W]
    half_l2 = 0.5 * boxes2[:, L]

    yaw1 = boxes1[:, YAW]
    yaw2 = boxes2[:, YAW]
    cos1, sin1 = torch.cos(yaw1), torch.sin(yaw1)
    cos2, sin2 = torch.cos(yaw2), torch.sin(yaw2)

    u1 = torch.stack([cos1, sin1], dim=-1)
    v1 = torch.stack([-sin1, cos1], dim=-1)
    u2 = torch.stack([cos2, sin2], dim=-1)
    v2 = torch.stack([-sin2, cos2], dim=-1)

    center_diff = centers2 - centers1

    dot_u1_u2 = (u1 * u2).sum(dim=-1).abs()
    dot_u1_v2 = (u1 * v2).sum(dim=-1).abs()
    dot_v1_u2 = (v1 * u2).sum(dim=-1).abs()
    dot_v1_v2 = (v1 * v2).sum(dim=-1).abs()

    proj_t_u1 = (center_diff * u1).sum(dim=-1).abs()
    proj_t_v1 = (center_diff * v1).sum(dim=-1).abs()
    proj_t_u2 = (center_diff * u2).sum(dim=-1).abs()
    proj_t_v2 = (center_diff * v2).sum(dim=-1).abs()

    eps = 1e-8

    cond_u1 = proj_t_u1 <= (half_w1 + half_w2 * dot_u1_u2 + half_l2 * dot_u1_v2 + eps)
    cond_v1 = proj_t_v1 <= (half_l1 + half_w2 * dot_v1_u2 + half_l2 * dot_v1_v2 + eps)
    cond_u2 = proj_t_u2 <= (half_w2 + half_w1 * dot_u1_u2 + half_l1 * dot_v1_u2 + eps)
    cond_v2 = proj_t_v2 <= (half_l2 + half_w1 * dot_u1_v2 + half_l1 * dot_v1_v2 + eps)

    return cond_u1 & cond_v1 & cond_u2 & cond_v2


@BBOX_CODERS.register_module()
class SparsePlanDecoder(object):
    def __init__(
            self,
            ego_fut_ts=6,
            ego_fut_cmd=3,
            ego_fut_mode=3,
            ego_vehicle='nus',
            anchor_types=None,
            anchor_refer=None,
            speed_refer=None,
            use_rescore=False,
            adapt_status=False,
            temperature=1.0,
    ):
        super(SparsePlanDecoder, self).__init__()
        self.ego_fut_ts = ego_fut_ts
        self.ego_fut_cmd = ego_fut_cmd
        self.ego_fut_mode = ego_fut_mode
        self.ego_vehicle = ego_vehicle
        self.use_rescore = use_rescore
        self.adapt_status = adapt_status
        self.temperature = temperature

        self.anchor_types = anchor_types
        self.anchor_refer = anchor_refer

        self.speed_refer = speed_refer

        assert anchor_types is not None
        self.num_group = len(anchor_types)

        if self.ego_vehicle == 'nus':
            self.ego_size = [4.08, 1.73, 1.56]
        elif self.ego_vehicle == 'b2d':
            self.ego_size = [4.89, 1.84, 1.49]
        else:
            raise NotImplementedError

    def decode(self, ego_output, det_output, motion_output, planning_output, data, deterministic=True):

        prediction = planning_output['prediction'][-1]
        classification = planning_output['classification'][-1]

        critic_feature = planning_output["critic_feature"]

        reg_preds = list(prediction.chunk(chunks=self.num_group, dim=2))
        cls_preds = list(classification.chunk(chunks=self.num_group, dim=2))

        batch_size = classification.shape[0]
        for i in range(self.num_group):
            cls_preds[i] = cls_preds[i].reshape(batch_size, self.ego_fut_cmd, -1)
            reg_preds[i] = reg_preds[i].reshape(batch_size, self.ego_fut_cmd, -1, self.ego_fut_ts, 2).cumsum(dim=-2)

        (
            selected_cls,           # list of [bs, fut_mode]
            selected_reg,           # list of [bs, fut_mode, fut_ts, 2]
            selected_speed_idx,     # [bs] or None
            final_mode,             # [bs]
            final_log_prob,         # [bs]
            planning_logits,        # [bs, num_joint_mode]
            path_logits,            # [bs, fut_mode]
            speed_logits,           # [bs, fut_mode, num_speed_area] or None
            path_trajectories,      # [bs, num_joint_mode, fut_ts, 2]
            speed_trajectories,     # [bs, num_joint_mode, fut_ts, 2]
        ) = self.select(ego_output, det_output, motion_output, cls_preds, reg_preds, data, deterministic)

        outputs = []
        for i in range(batch_size):
            output = dict()
            speed_dict = dict()
            speed_index_dict = dict()
            
            for idx, anchor_type in enumerate(self.anchor_types):
                if anchor_type[0] in ["temp", "spat"]:
                    output["plan_{}_{}".format(anchor_type[0], anchor_type[1])] = selected_reg[idx][i]  # [fut_ts, 2]
                elif anchor_type[0] == "speed":
                    if anchor_type[1] not in speed_dict:
                        speed_dict[anchor_type[1]] = {
                            "cls_preds": [selected_cls[idx][i]],  # list of [fut_mode]
                            "reg_preds": [selected_reg[idx][i]],  # list of [fut_mode, fut_ts, 2]
                            "speed_areas": [anchor_type[2]]    
                        }
                    else:
                        speed_dict[anchor_type[1]]["cls_preds"].append(selected_cls[idx][i])  # list of [fut_mode]
                        speed_dict[anchor_type[1]]["reg_preds"].append(selected_reg[idx][i])  # list of [fut_mode, fut_ts, 2]
                        speed_dict[anchor_type[1]]["speed_areas"].append(anchor_type[2])
                else:
                    raise NotImplementedError

            if len(speed_dict):
                for speed_type in speed_dict:
                    speed_dict[speed_type]["cls_preds"] = torch.stack(speed_dict[speed_type]["cls_preds"])
                    speed_dict[speed_type]["reg_preds"] = torch.stack(speed_dict[speed_type]["reg_preds"])

                if deterministic and self.use_rescore and len(det_output["prediction"]) > 0 and len(motion_output["prediction"]) > 0:
                    speed_dict = self.rescore_speed(speed_dict, det_output, motion_output, sample_idx=i)

                for speed_type in speed_dict:
                    speed_cls_preds = speed_dict[speed_type]["cls_preds"]  # [speed_area_mode]
                    speed_reg_preds = speed_dict[speed_type]["reg_preds"]  # [speed_area_mode, fut_ts, 2]

                    if selected_speed_idx is not None and not deterministic:
                        speed_idx = int(selected_speed_idx[i].item())
                    else:
                        speed_idx = torch.argmax(speed_cls_preds)
                    speed_index_dict[speed_type] = speed_idx  # record selected speed index
                    if deterministic and self.adapt_status:
                        status_idx = -1
                        ego_speed = ego_output['status'][-1][i, 0, 0].item()
                        for idx, (start, end) in enumerate(speed_dict[speed_type]["speed_areas"]):
                            if ego_speed >= start and ego_speed < end:
                                status_idx = idx
                        if status_idx != -1:
                            speed_idx = status_idx

                    output["plan_speed_{}".format(speed_type)] = speed_reg_preds[speed_idx].cpu()

            # RL fine-tuning consumes planning_logits directly, so it must already encode both path and speed evidence.
            output["planning_logits"] = planning_logits[i]
            output["path_logits"] = path_logits[i]
            output["speed_logits"] = speed_logits[i]
            output["final_mode"] = final_mode[i]             # [2]
            output["final_log_prob"] = final_log_prob[i]     # [1]
            output["critic_feature"] = critic_feature[i]     # [2*D + 3]
            output["path_trajectories"] = path_trajectories[i]                   # [num_joint_mode, fut_ts, 2]
            output["speed_trajectories"] = speed_trajectories[i]                 # [num_joint_mode, fut_ts, 2]
            outputs.append(output)

        return outputs

    def select(self, ego_output, det_output, motion_output, cls_preds, reg_preds, data, deterministic):
        if len(det_output["prediction"]) > 0:
            det_classification = det_output["classification"][-1].sigmoid()
            det_anchors = det_output["prediction"][-1]
            det_confidence = det_classification.max(dim=-1).values

        if len(motion_output["prediction"]) > 0:
            motion_cls = motion_output["classification"][-1].sigmoid()
            motion_reg = motion_output["prediction"][-1].cumsum(-2)

        # cmd select
        bs, fut_cmd, fut_mode = cls_preds[0].shape
        bs_indices = torch.arange(bs, device=cls_preds[0].device)

        # step1. select command
        cmd = data['gt_ego_fut_cmd'].argmax(dim=-1) if fut_cmd > 1 else torch.zeros(bs, dtype=torch.long, device=cls_preds[0].device)  # [bs]
        for i in range(self.num_group):
            cls_preds[i] = cls_preds[i][bs_indices, cmd]  # [bs, fut_mode]
            reg_preds[i] = reg_preds[i][bs_indices, cmd]  # [bs, fut_mode, fut_ts, 2]

        # rescore
        if self.use_rescore and len(det_output["prediction"]) > 0 and len(motion_output["prediction"]) > 0:
            for anchor_type in self.anchor_types:
                if anchor_type == ("temp", "2hz"):
                    idx = self.anchor_types.index(anchor_type)
                    ego_fut_mode = reg_preds[idx].shape[1]
                    cls_preds[idx], _ = self.rescore(
                        cls_preds[idx], reg_preds[idx], motion_cls, motion_reg, det_anchors, det_confidence, ego_fut_mode=ego_fut_mode)

        # todo notice: temp & spat plan share the same pred cls score
        # todo while speed plan share the same cls score in the same speed areas
        # todo which means that they share the rescored cls score (including self.anchor_refer)

        # step2. build joint path-speed logits while keeping the action space on the path mode axis.
        ref_idx = self.anchor_types.index(self.anchor_refer)
        path_idx = self.anchor_types.index(("spat", "2m"))
        path_logits = cls_preds[ref_idx]            # [bs, fut_mode]
        planning_logits = path_logits
        speed_logits = None
        path_mode_trajectories = reg_preds[path_idx]   # [bs, fut_mode, fut_ts, 2]
        path_trajectories = path_mode_trajectories
        speed_trajectories = path_mode_trajectories
        selected_speed_idx = None
        num_speed_mode = 1

        speed_freq = self.speed_refer[1]
        speed_cls_list = []
        speed_reg_list = []
        for anchor_type, cls_pred, reg_pred in zip(self.anchor_types, cls_preds, reg_preds):
            if anchor_type[0] == "speed" and anchor_type[1] == speed_freq:
                speed_cls_list.append(cls_pred)
                speed_reg_list.append(reg_pred)

        if len(speed_cls_list) > 0:
            # speed_cls: [bs, fut_mode, num_speed_area]
            speed_logits = torch.stack(speed_cls_list, dim=-1)
            # speed_reg: [bs, fut_mode, num_speed_area, fut_ts, 2]
            speed_reg = torch.stack(speed_reg_list, dim=2)
            num_speed_mode = speed_logits.shape[-1]

            # Joint action logits over the Cartesian product of path and speed modes.
            joint_logits = path_logits.unsqueeze(-1) + speed_logits
            planning_logits = joint_logits.flatten(1, 2)

            path_trajectories = (
                path_mode_trajectories.unsqueeze(2)
                .expand(-1, -1, num_speed_mode, -1, -1)
                .flatten(1, 2)
            )
            speed_trajectories = speed_reg.flatten(1, 2)

        # Keep evaluation-time mode selection aligned with the original HiP-AD path-only policy,
        # while exposing joint path-speed logits for closed-loop fine-tuning.
        decision_logits = path_logits if deterministic else planning_logits

        if deterministic:
            # for evaluation, select the highest score mode
            path_mode_idx = decision_logits.argmax(dim=-1)  # [bs]
            plan_log_prob = torch.log_softmax(decision_logits / self.temperature, dim=-1)
            final_log_prob = plan_log_prob[bs_indices, path_mode_idx] # [bs]
            final_mode = torch.stack([cmd, path_mode_idx], dim=-1)  # [bs, 2]
        else:
            # For RL fine-tuning, sample directly from the joint path-speed action space.
            dist = torch.distributions.Categorical(logits=decision_logits / self.temperature)
            joint_mode_idx = dist.sample()  # [bs]
            final_log_prob = dist.log_prob(joint_mode_idx)  # [bs]
            path_mode_idx = joint_mode_idx // num_speed_mode
            selected_speed_idx = joint_mode_idx % num_speed_mode
            final_mode = torch.stack([cmd, joint_mode_idx], dim=-1)  # [bs, 2]

        selected_cls = [
            p[bs_indices, path_mode_idx]       # [bs]
            for p in cls_preds
        ]
        selected_reg = [
            t[bs_indices, path_mode_idx]       # [bs, fut_ts, 2]
            for t in reg_preds
        ]

        return (
            selected_cls,
            selected_reg,
            selected_speed_idx,
            final_mode,
            final_log_prob,
            planning_logits,
            path_logits,
            speed_logits,
            path_trajectories,
            speed_trajectories,
        )

    def rescore(self,
                plan_cls,
                plan_reg,
                motion_cls,
                motion_reg,
                det_anchors,
                det_confidence,
                score_thresh=0.15,
                static_dis_thresh=0.5,
                dim_scale=1.1,
                num_motion_mode=1,
                offset=0.5,
                ego_fut_ts=None,
                ego_fut_mode=None
    ):
        if ego_fut_ts is None:
            ego_fut_ts = self.ego_fut_ts
        if ego_fut_mode is None:
            ego_fut_mode = self.ego_fut_mode
        def cat_with_zero(traj):
            zeros = traj.new_zeros(traj.shape[:-2] + (1, 2))
            traj_cat = torch.cat([zeros, traj], dim=-2)
            return traj_cat

        def get_yaw(traj, start_yaw=np.pi / 2):
            yaw = traj.new_zeros(traj.shape[:-1])
            yaw[..., 1:-1] = torch.atan2(
                traj[..., 2:, 1] - traj[..., :-2, 1],
                traj[..., 2:, 0] - traj[..., :-2, 0],
            )
            yaw[..., -1] = torch.atan2(
                traj[..., -1, 1] - traj[..., -2, 1],
                traj[..., -1, 0] - traj[..., -2, 0],
            )
            yaw[..., 0] = start_yaw
            # for static object, estimated future yaw would be unstable
            start = traj[..., 0, :]
            end = traj[..., -1, :]
            dist = torch.linalg.norm(end - start, dim=-1)
            mask = dist < static_dis_thresh
            start_yaw = yaw[..., 0].unsqueeze(-1)
            yaw = torch.where(
                mask.unsqueeze(-1),
                start_yaw,
                yaw,
            )
            return yaw.unsqueeze(-1)

        ## ego
        bs = plan_reg.shape[0]
        plan_reg_cat = cat_with_zero(plan_reg)
        ego_box = det_anchors.new_zeros(bs, ego_fut_mode, ego_fut_ts + 1, 7)
        ego_box[..., [X, Y]] = plan_reg_cat
        ego_box[..., [W, L, H]] = ego_box.new_tensor(self.ego_size) * dim_scale
        ego_box[..., [YAW]] = get_yaw(plan_reg_cat)

        ## motion
        motion_reg = motion_reg[..., :ego_fut_ts, :]
        motion_reg = cat_with_zero(motion_reg) + det_anchors[:, :, None, None, :2]
        _, motion_mode_idx = torch.topk(motion_cls, num_motion_mode, dim=-1)
        motion_mode_idx = motion_mode_idx[..., None, None].repeat(1, 1, 1, ego_fut_ts + 1, 2)
        motion_reg = torch.gather(motion_reg, 2, motion_mode_idx)

        motion_box = motion_reg.new_zeros(motion_reg.shape[:-1] + (7,))
        motion_box[..., [X, Y]] = motion_reg
        motion_box[..., [W, L, H]] = det_anchors[..., None, None, [W, L, H]].exp()
        box_yaw = torch.atan2(
            det_anchors[..., SIN_YAW],
            det_anchors[..., COS_YAW],
        )
        motion_box[..., [YAW]] = get_yaw(motion_reg, box_yaw.unsqueeze(-1))

        filter_mask = det_confidence < score_thresh
        motion_box[filter_mask] = 1e6

        ego_box = ego_box[..., 1:, :]
        motion_box = motion_box[..., 1:, :]

        bs, num_ego_mode, ts, _ = ego_box.shape  # [B, E, T, 7]
        bs, num_anchor, num_motion_mode, ts, _ = motion_box.shape  # [B, A, M, T, 7]
        ego_box = ego_box[:, None, None].repeat(1, num_anchor, num_motion_mode, 1, 1, 1)   # [B,A,M,E,T,7]
        motion_box = motion_box.unsqueeze(3).repeat(1, 1, 1, num_ego_mode, 1, 1)           # [B,A,M,E,T,7]

        assert ego_box.shape[:-1] == motion_box.shape[:-1], f"Pre-flatten shape mismatch: ego={ego_box.shape}, motion={motion_box.shape}"

        ego_box = ego_box.flatten(0, -2)     # [N, 7]
        motion_box = motion_box.flatten(0, -2)  # [N, 7]

        ego_box[:, X] += offset * torch.cos(ego_box[:, YAW])
        ego_box[:, Y] += offset * torch.sin(ego_box[:, YAW])

        assert ego_box.shape[0] == motion_box.shape[0], f"Flattened lengths mismatch: ego={ego_box.shape[0]}, motion={motion_box.shape[0]}"
    
        col = check_collision(ego_box, motion_box)
        col = col.reshape(bs, num_anchor, num_motion_mode, num_ego_mode, ts).permute(0, 3, 1, 2, 4)
        col = col.flatten(2, -1).any(dim=-1)
        all_col = col.all(dim=-1)
        col[all_col] = False  # for case that all modes collide, no need to rescore
        score_offset = col.float() * -999
        plan_cls = plan_cls + score_offset

        return plan_cls, all_col

    def rescore_speed(self, speed_dict, det_output, motion_output, sample_idx: int):
        i = int(sample_idx)
        # slice single sample but keep batch dim (i:i+1)
        det_classification = det_output["classification"][-1][i:i+1].sigmoid()
        det_anchors = det_output["prediction"][-1][i:i+1]
        det_confidence = det_classification.max(dim=-1).values

        motion_cls = motion_output["classification"][-1][i:i+1].sigmoid()
        motion_reg = motion_output["prediction"][-1][i:i+1].cumsum(-2)

        if "2hz" in speed_dict and self.speed_refer[1] == '2hz':
            speed_cls = speed_dict["2hz"]["cls_preds"].unsqueeze(0)
            speed_reg = speed_dict["2hz"]["reg_preds"].unsqueeze(0)
            rescore_plan_reg = speed_reg
            rescore_motion_reg = motion_reg
        elif "5hz" in speed_dict and self.speed_refer[1] == '5hz':
            speed_cls = speed_dict["5hz"]["cls_preds"].unsqueeze(0)
            speed_reg = speed_dict["5hz"]["reg_preds"].unsqueeze(0)
            rescore_plan_reg = speed_reg[:, :, [2, 5]]  # approxmite
            rescore_motion_reg = motion_reg[:, :, :, [0, 1]]
        else:
            raise NotImplementedError

        speed_cls, all_col = self.rescore(speed_cls, rescore_plan_reg, motion_cls, rescore_motion_reg,
                                          det_anchors, det_confidence, \
                                          ego_fut_ts=rescore_plan_reg.shape[2],
                                          ego_fut_mode=rescore_plan_reg.shape[1])

        for sp_type in speed_dict:
            # speed_cls: [1, K] -> [K]
            speed_dict[sp_type]["cls_preds"] = speed_cls.squeeze(0)
            # all_col: [1, K] -> [K], broadcast to [K,T,2]
            mask_keep = (1 - all_col.float().squeeze(0)).unsqueeze(-1).unsqueeze(-1)
            speed_dict[sp_type]["reg_preds"] = speed_dict[sp_type]["reg_preds"] * mask_keep

        return speed_dict
