import numpy as np
import torch

from mmcv.core.bbox.builder import BBOX_CODERS

from ...core.box3d import *
from ...models.detection3d.decoder import *


@BBOX_CODERS.register_module()
class SparseBox3DMotionDecoder(SparseBox3DDecoder):
    def __init__(self):
        super(SparseBox3DMotionDecoder, self).__init__()

    def decode(
        self,
        cls_scores,
        box_preds,
        instance_id=None,
        quality=None,
        motion_output=None,
        output_idx=-1,
    ):
        squeeze_cls = instance_id is not None

        cls_scores = cls_scores[output_idx].sigmoid()

        if squeeze_cls:
            cls_scores, cls_ids = cls_scores.max(dim=-1)
            cls_scores = cls_scores.unsqueeze(dim=-1)

        box_preds = box_preds[output_idx]
        bs, num_pred, num_cls = cls_scores.shape
        cls_scores, indices = cls_scores.flatten(start_dim=1).topk(
            self.num_output, dim=1, sorted=self.sorted
        )
        if not squeeze_cls:
            cls_ids = indices % num_cls
        if self.score_threshold is not None:
            mask = cls_scores >= self.score_threshold

        if quality[output_idx] is None:
            quality = None
        if quality is not None:
            centerness = quality[output_idx][..., CNS]
            centerness = torch.gather(centerness, 1, indices // num_cls)
            cls_scores_origin = cls_scores.clone()
            cls_scores *= centerness.sigmoid()
            cls_scores, idx = torch.sort(cls_scores, dim=1, descending=True)
            if not squeeze_cls:
                cls_ids = torch.gather(cls_ids, 1, idx)
            if self.score_threshold is not None:
                mask = torch.gather(mask, 1, idx)
            indices = torch.gather(indices, 1, idx)

        output = []
        anchor_queue = motion_output["anchor_queue"]
        anchor_queue = torch.stack(anchor_queue, dim=2)
        period = motion_output["period"]

        for i in range(bs):
            category_ids = cls_ids[i]
            if squeeze_cls:
                category_ids = category_ids[indices[i]]
            scores = cls_scores[i]
            box = box_preds[i, indices[i] // num_cls]
            if self.score_threshold is not None:
                category_ids = category_ids[mask[i]]
                scores = scores[mask[i]]
                box = box[mask[i]]
            if quality is not None:
                scores_origin = cls_scores_origin[i]
                if self.score_threshold is not None:
                    scores_origin = scores_origin[mask[i]]

            box = decode_box(box)
            trajs = motion_output["prediction"][-1]
            traj_cls = motion_output["classification"][-1].sigmoid()
            traj = trajs[i, indices[i] // num_cls]
            traj_cls = traj_cls[i, indices[i] // num_cls]
            if self.score_threshold is not None:
                traj = traj[mask[i]]
                traj_cls = traj_cls[mask[i]]
            traj = traj.cumsum(dim=-2) + box[:, None, None, :2]
            output.append(
                {
                    "trajs_3d": traj.cpu(),
                    "trajs_score": traj_cls.cpu()
                }
            )

            temp_anchor = anchor_queue[i, indices[i] // num_cls]
            temp_period = period[i, indices[i] // num_cls]
            if self.score_threshold is not None:
                temp_anchor = temp_anchor[mask[i]]
                temp_period = temp_period[mask[i]]
            num_pred, queue_len = temp_anchor.shape[:2]
            temp_anchor = temp_anchor.flatten(0, 1)
            temp_anchor = decode_box(temp_anchor)
            temp_anchor = temp_anchor.reshape([num_pred, queue_len, box.shape[-1]])
            output[-1]['anchor_queue'] = temp_anchor.cpu()
            output[-1]['period'] = temp_period.cpu()
        
        return output


@BBOX_CODERS.register_module()
class HierarchicalPlanningDecoder(object):
    def __init__(
        self,
        ego_fut_ts,
        ego_fut_mode,
        use_rescore=False,
        temperature=1.0,
        num_cmd=3,
    ):
        super(HierarchicalPlanningDecoder, self).__init__()
        self.ego_fut_ts = ego_fut_ts
        self.ego_fut_mode = ego_fut_mode
        self.use_rescore = use_rescore
        self.temperature = temperature
        self.num_cmd = num_cmd
    
    def decode(
        self, 
        det_output,
        motion_output,
        planning_output, 
        data,
        deterministic=True
    ):
        classification = planning_output['classification'][-1]
        prediction = planning_output['prediction'][-1]
        bs = classification.shape[0]
        classification = classification.reshape(bs, self.num_cmd, self.ego_fut_mode)
        prediction = prediction.reshape(bs, self.num_cmd, self.ego_fut_mode, self.ego_fut_ts, 2).cumsum(dim=-2)
        plan_trajs, plan_logits, final_planning, final_log_prob, final_mode = self.select(det_output, motion_output, classification, prediction, data, deterministic)
        anchor_queue = planning_output["anchor_queue"]
        anchor_queue = torch.stack(anchor_queue, dim=2)
        period = planning_output["period"]
        critic_feature = planning_output["critic_feature"]
        output = []

        # loop the batch size to store the results
        for i, (logits, trajs) in enumerate(zip(plan_logits, plan_trajs)):
            output.append(
                {
                    "planning_logits": logits,            # [num_mode]
                    "planning_trajectories": trajs,       # [num_mode, ego_fut_ts, 2]
                    "final_planning": final_planning[i],  # [ego_fut_ts, 2]
                    "final_log_prob": final_log_prob[i],  # [1]
                    "final_mode": final_mode[i],          # [2] -> [cmd, mode]
                    "critic_feature": critic_feature[i],  # [4D (1024) ] the feature from the last refine layer for RL use
                    "ego_period": period[i],
                    "ego_anchor_queue": decode_box(anchor_queue[i]),
                }
            )

        return output

    def select(
        self,
        det_output,
        motion_output,
        plan_cls,
        plan_reg,
        data,
        deterministic
    ):
        det_classification = det_output["classification"][-1].sigmoid()
        det_anchors = det_output["prediction"][-1]
        det_confidence = det_classification.max(dim=-1).values
        motion_cls = motion_output["classification"][-1].sigmoid()
        motion_reg = motion_output["prediction"][-1]
        
        # cmd select
        bs = motion_cls.shape[0]
        bs_indices = torch.arange(bs, device=motion_cls.device)
        cmd = data['gt_ego_fut_cmd'].argmax(dim=-1)
        plan_cls = plan_cls[bs_indices, cmd]   # [bs, num_mode]
        plan_reg = plan_reg[bs_indices, cmd]   # [bs, num_mode, ego_fut_ts, 2]

        # rescore
        if self.use_rescore:
            plan_cls = self.rescore(
                plan_cls,
                plan_reg, 
                motion_cls,
                motion_reg, 
                det_anchors,
                det_confidence,
            )

        if deterministic:
            # for evaluation, select the highest score mode
            mode_idx = plan_cls.argmax(dim=-1)
            plan_log_prob = torch.log_softmax(plan_cls / self.temperature, dim=-1)
            final_log_prob = plan_log_prob[bs_indices, mode_idx]
        else:
            # for fine-tuning, sample the mode with the score distribution
            dist = torch.distributions.Categorical(logits=plan_cls / self.temperature)
            mode_idx = dist.sample()
            final_log_prob = dist.log_prob(mode_idx)

        final_mode = torch.stack([cmd, mode_idx], dim=-1)   # [bs, 2]     
        final_planning = plan_reg[bs_indices, mode_idx]     # [bs, ego_fut_ts, 2]

        return plan_reg, plan_cls, final_planning, final_log_prob, final_mode

    def rescore(
        self, 
        plan_cls,
        plan_reg, 
        motion_cls,
        motion_reg, 
        det_anchors,
        det_confidence,
        score_thresh=0.5,
        static_dis_thresh=0.5,
        dim_scale=1.1,
        num_motion_mode=1,
        offset=0.5,
        collision_window=2,
    ):
        
        def cat_with_zero(traj):
            zeros = traj.new_zeros(traj.shape[:-2] + (1, 2))
            traj_cat = torch.cat([zeros, traj], dim=-2)
            return traj_cat
        
        def get_yaw(traj, start_yaw=np.pi/2):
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
        ego_box = det_anchors.new_zeros(bs, self.ego_fut_mode, self.ego_fut_ts + 1, 7)
        ego_box[..., [X, Y]] = plan_reg_cat
        ego_box[..., [W, L, H]] = ego_box.new_tensor([4.08, 1.73, 1.56]) * dim_scale
        ego_box[..., [YAW]] = get_yaw(plan_reg_cat)

        ## motion
        motion_reg = motion_reg[..., :self.ego_fut_ts, :].cumsum(-2)
        motion_reg = cat_with_zero(motion_reg) + det_anchors[:, :, None, None, :2]
        _, motion_mode_idx = torch.topk(motion_cls, num_motion_mode, dim=-1)
        motion_mode_idx = motion_mode_idx[..., None, None].repeat(1, 1, 1, self.ego_fut_ts + 1, 2)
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

        bs, num_ego_mode, ts, _ = ego_box.shape
        bs, num_anchor, num_motion_mode, ts, _ = motion_box.shape
        ego_box = ego_box[:, None, None].repeat(1, num_anchor, num_motion_mode, 1, 1, 1).flatten(0, -2)
        motion_box = motion_box.unsqueeze(3).repeat(1, 1, 1, num_ego_mode, 1, 1).flatten(0, -2)

        ego_box[0] += offset * torch.cos(ego_box[6])
        ego_box[1] += offset * torch.sin(ego_box[6])
        col = check_collision(ego_box, motion_box)
        col = col.reshape(bs, num_anchor, num_motion_mode, num_ego_mode, ts).permute(0, 3, 1, 2, 4)
        ts_window = min(ts, collision_window)
        col = col[..., :ts_window].flatten(2, -1).any(dim=-1)
        all_col = col.all(dim=-1)
        col[all_col] = False # for case that all modes collide, no need to rescore
        score_offset = col.float() * -999
        plan_cls = plan_cls + score_offset

        return plan_cls


@BBOX_CODERS.register_module()
class TemporalTrajDecoder(object):
    def __init__(
        self,
        plan_config=dict(),
        use_rescore=False,
        temperature=1.0,
        rescore_thresh=0.5,
    ):
        super(TemporalTrajDecoder, self).__init__()
        self.plan_config = plan_config
        self.use_rescore = use_rescore
        self.temperature = temperature
        self.rescore_thresh = rescore_thresh
    
    def decode(
        self, 
        det_output,
        motion_output,
        planning_output, 
        data,
        deterministic=True
    ):
        planning_results = planning_output["classification"][-1]
        anchor_queue = planning_output["anchor_queue"]
        critic_feature = planning_output["critic_feature"]
        anchor_queue = torch.stack(anchor_queue, dim=2)
        period = planning_output["period"]
        bs = period.shape[0]
        bs_indices = torch.arange(bs, device=period.device)
        output = [{} for _ in range(bs)]

        for b in range(bs):
            output[b]["ego_period"] = period[b]
            output[b]["ego_anchor_queue"] = decode_box(anchor_queue[b])

        traj_cls = planning_results["traj_cls"].squeeze(-1)  # [B, num_mode]
        traj_reg = planning_results["traj_reg"]            # [B, num_mode, ego_fut_ts, 2]

        plan_cls = traj_cls
        if self.use_rescore:
            det_cls = det_output["classification"][-1].sigmoid()
            det_confidence = det_cls.max(dim=-1).values
            plan_cls = self.rescore(
                plan_cls=traj_cls,
                plan_reg=traj_reg,
                motion_cls=motion_output["classification"][-1].sigmoid(),
                motion_reg=motion_output["prediction"][-1],
                det_anchors=det_output["prediction"][-1],
                det_confidence=det_confidence,
                score_thresh=self.rescore_thresh,
            )
        
        if deterministic:
            # for evaluation, select the highest score mode
            traj_mode_idx = plan_cls.argmax(dim=-1)  # [B]
            plan_log_prob = torch.log_softmax(plan_cls / self.temperature, dim=-1)  # [B, num_mode]
            final_log_prob = plan_log_prob[bs_indices, traj_mode_idx]  # [B]
        else:
            # for fine-tuning, sample the mode with the score distribution
            dist = torch.distributions.Categorical(logits=plan_cls / self.temperature)
            traj_mode_idx = dist.sample()  # [B]
            final_log_prob = dist.log_prob(traj_mode_idx)  # [B]

        # Align with prior interface: shape [B, 2] where the true mode index is stored at [:, 1]
        final_mode = torch.stack([
            torch.zeros_like(traj_mode_idx),  # placeholder slot
            traj_mode_idx,
        ], dim=-1)
        for b in range(bs):
            output[b]["planning_logits"] = plan_cls[b]  # [num_mode]
            output[b]["planning_trajectories"] = traj_reg[b]  # [num_mode, ego_fut_ts, 2]
            output[b]["final_planning"] = traj_reg[b, traj_mode_idx[b]]  # [ego_fut_ts, 2]
            output[b]["final_log_prob"] = final_log_prob[b]  # [1]
            output[b]["final_mode"] = final_mode[b]  # [2], use [:, 1] to access the actual index
            output[b]["critic_feature"] = critic_feature[b]  # [4D (1024) ] the feature from the last refine layer for RL use

        return output

    def rescore(
        self,
        plan_cls,
        plan_reg,
        motion_cls,
        motion_reg,
        det_anchors,
        det_confidence,
        score_thresh=0.5,
        static_dis_thresh=0.5,
        dim_scale=1.1,
        num_motion_mode=1,
        offset=0.5,
        collision_window=2,
    ):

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

        bs, num_ego_mode, ego_fut_ts, _ = plan_reg.shape
        plan_reg_cat = cat_with_zero(plan_reg)
        ego_box = det_anchors.new_zeros(bs, num_ego_mode, ego_fut_ts + 1, 7)
        ego_box[..., [X, Y]] = plan_reg_cat
        ego_box[..., [W, L, H]] = ego_box.new_tensor([4.08, 1.73, 1.56]) * dim_scale
        ego_box[..., [YAW]] = get_yaw(plan_reg_cat)

        motion_reg = motion_reg[..., :ego_fut_ts, :].cumsum(-2)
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

        bs, num_ego_mode, ts, _ = ego_box.shape
        bs, num_anchor, num_motion_mode, ts, _ = motion_box.shape
        ego_box = ego_box[:, None, None].repeat(1, num_anchor, num_motion_mode, 1, 1, 1).flatten(0, -2)
        motion_box = motion_box.unsqueeze(3).repeat(1, 1, 1, num_ego_mode, 1, 1).flatten(0, -2)

        ego_box[0] += offset * torch.cos(ego_box[6])
        ego_box[1] += offset * torch.sin(ego_box[6])
        col = check_collision(ego_box, motion_box)
        col = col.reshape(bs, num_anchor, num_motion_mode, num_ego_mode, ts).permute(0, 3, 1, 2, 4)
        ts_window = min(ts, collision_window)
        col = col[..., :ts_window].flatten(2, -1).any(dim=-1)
        all_col = col.all(dim=-1)
        col[all_col] = False
        score_offset = col.float() * -999
        plan_cls = plan_cls + score_offset

        return plan_cls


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