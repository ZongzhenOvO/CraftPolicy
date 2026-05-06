import torch

from mmcv.core.bbox.builder import BBOX_SAMPLERS

__all__ = ["MotionTarget", "PlanningTarget"]


def get_cls_target(
    reg_preds, 
    reg_target,
    reg_weight,
):
    bs, num_pred, mode, ts, d = reg_preds.shape
    reg_preds_cum = reg_preds.cumsum(dim=-2)
    reg_target_cum = reg_target.cumsum(dim=-2)
    dist = torch.linalg.norm(reg_target_cum.unsqueeze(2) - reg_preds_cum, dim=-1)
    dist = dist * reg_weight.unsqueeze(2)
    dist = dist.mean(dim=-1)
    mode_idx = torch.argmin(dist, dim=-1)
    return mode_idx

def get_best_reg(
    reg_preds, 
    reg_target,
    reg_weight,
):
    bs, num_pred, mode, ts, d = reg_preds.shape
    reg_preds_cum = reg_preds.cumsum(dim=-2)
    reg_target_cum = reg_target.cumsum(dim=-2)
    dist = torch.linalg.norm(reg_target_cum.unsqueeze(2) - reg_preds_cum, dim=-1)
    dist = dist * reg_weight.unsqueeze(2)
    dist = dist.mean(dim=-1)
    mode_idx = torch.argmin(dist, dim=-1)
    mode_idx = mode_idx[..., None, None, None].repeat(1, 1, 1, ts, d)
    best_reg = torch.gather(reg_preds, 2, mode_idx).squeeze(2)
    return best_reg


@BBOX_SAMPLERS.register_module()
class MotionTarget():
    def __init__(
        self,
    ):
        super(MotionTarget, self).__init__()

    def sample(
        self,
        reg_pred,
        gt_reg_target,
        gt_reg_mask,
        motion_loss_cache,
    ):
        bs, num_anchor, mode, ts, d = reg_pred.shape
        reg_target = reg_pred.new_zeros((bs, num_anchor, ts, d))
        reg_weight = reg_pred.new_zeros((bs, num_anchor, ts))
        indices = motion_loss_cache['indices']
        num_pos = reg_pred.new_tensor([0])
        for i, (pred_idx, target_idx) in enumerate(indices):
            if len(gt_reg_target[i]) == 0:
                continue
            reg_target[i, pred_idx] = gt_reg_target[i][target_idx]
            reg_weight[i, pred_idx] = gt_reg_mask[i][target_idx]
            num_pos += len(pred_idx)
        
        cls_target = get_cls_target(reg_pred, reg_target, reg_weight)
        cls_weight = reg_weight.any(dim=-1)
        best_reg = get_best_reg(reg_pred, reg_target, reg_weight)

        return cls_target, cls_weight, best_reg, reg_target, reg_weight, num_pos


@BBOX_SAMPLERS.register_module()
class PlanningTarget():
    def __init__(
        self,
        ego_fut_ts,
        ego_fut_mode,
        num_cmd=3,
    ):
        super(PlanningTarget, self).__init__()
        self.ego_fut_ts = ego_fut_ts
        self.ego_fut_mode = ego_fut_mode
        self.num_cmd = num_cmd

    def sample(
        self,
        cls_pred,
        reg_pred,
        gt_reg_target,
        gt_reg_mask,
        data,
    ):
        gt_reg_target = gt_reg_target.unsqueeze(1)
        gt_reg_mask = gt_reg_mask.unsqueeze(1)

        bs = reg_pred.shape[0]
        bs_indices = torch.arange(bs, device=reg_pred.device)
        cmd = data['gt_ego_fut_cmd'].argmax(dim=-1)

        cls_pred = cls_pred.reshape(bs, self.num_cmd, 1, self.ego_fut_mode)
        reg_pred = reg_pred.reshape(bs, self.num_cmd, 1, self.ego_fut_mode, self.ego_fut_ts, 2)
        cls_pred = cls_pred[bs_indices, cmd]
        reg_pred = reg_pred[bs_indices, cmd]
        cls_target = get_cls_target(reg_pred, gt_reg_target, gt_reg_mask)
        cls_weight = gt_reg_mask.any(dim=-1)
        best_reg = get_best_reg(reg_pred, gt_reg_target, gt_reg_mask)

        return cls_pred, cls_target, cls_weight, best_reg, gt_reg_target, gt_reg_mask


@BBOX_SAMPLERS.register_module()
class TemporalTrajPlanningTarget():  ### temporal traj
    def __init__(
        self, 
        plan_config=None,
    ):
        super(TemporalTrajPlanningTarget, self).__init__()
        self.plan_config = plan_config

    def sample(
        self,
        plan_result,
        data,
    ):
        ## ------------- traj ------------- ##
        traj_cls = plan_result["traj_cls"].squeeze(-1)
        traj_reg = plan_result["traj_reg"]
        gt_traj = data["gt_traj"]
        gt_traj_mask = data["gt_traj_mask"]
        traj_dist = self.traj_match(traj_reg, gt_traj, gt_traj_mask).float()

        bs, num_traj_mode = traj_cls.shape
        num_pos = self.plan_config["traj"]["pos"]["num"]
        num_ignore = self.plan_config["traj"]["ignore"]["num"]
        num_neg = num_traj_mode - num_pos - num_ignore

        row_idx = torch.arange(bs, device=traj_cls.device).view(-1, 1).expand(-1, num_traj_mode)
        pos_row_idx = row_idx[:, : num_pos]
        ignore_row_idx = row_idx[:, num_pos : num_pos + num_ignore]
        neg_row_idx = row_idx[:, num_pos + num_ignore :]

        sorted_dist, sorted_idx = torch.topk(traj_dist, num_traj_mode, dim=1, largest=False, sorted=True)
        pos_col_idx = sorted_idx[:, : num_pos]
        ignore_col_idx = sorted_idx[:, num_pos : num_pos + num_ignore]
        neg_col_idx = sorted_idx[:, num_pos + num_ignore :]

        traj_cls_target = traj_cls.new_zeros(traj_cls.shape)
        traj_cls_weight = traj_cls.new_zeros(traj_cls.shape)

        ## pos
        if self.plan_config["traj"]["pos"]["target_mode"] == "norm":
            pos_target = 1.0
        elif self.plan_config["traj"]["pos"]["target_mode"] == "dist":
            pos_dist = traj_dist[pos_row_idx, pos_col_idx]
            pos_target = torch.softmax(-pos_dist, dim=-1)
        traj_cls_target[pos_row_idx, pos_col_idx] = pos_target

        if self.plan_config["traj"]["pos"]["weight_mode"] == "norm":
            pos_weight = 1.0
        elif self.plan_config["traj"]["pos"]["weight_mode"] == "dist":
            pos_dist = traj_dist[pos_row_idx, pos_col_idx]
            pos_weight = torch.softmax(-pos_dist, dim=-1)
            pos_weight /= pos_weight.mean(dim=-1, keepdims=True)
        traj_cls_weight[pos_row_idx, pos_col_idx] = pos_weight * self.plan_config["traj"]["pos"]["weight"]

        ## neg
        if self.plan_config["traj"]["neg"]["weight_mode"] == "norm":
            neg_dist = traj_dist[neg_row_idx, neg_col_idx]
            neg_weight = neg_dist.mean(dim=-1,keepdim=True)
        elif self.plan_config["traj"]["neg"]["weight_mode"] == "dist":
            neg_dist = traj_dist[neg_row_idx, neg_col_idx]
            neg_weight = neg_dist
        traj_cls_weight[neg_row_idx, neg_col_idx] = neg_weight * self.plan_config["traj"]["neg"]["weight"]

        traj_mask = (gt_traj_mask.sum(dim=1) >= 1).unsqueeze(-1)
        traj_cls_weight = traj_cls_weight * traj_mask

        return traj_cls, traj_cls_target, traj_cls_weight

    def traj_match(self, reg_pred, reg_target, reg_mask):
        dist = torch.linalg.norm(reg_target.unsqueeze(1) - reg_pred, dim=-1)
        dist = dist * reg_mask.unsqueeze(1)
        dist = dist.mean(dim=-1)
        return dist