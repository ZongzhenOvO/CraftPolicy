"""
Registry for shared reward models used by both ego and CBV fine-tune wrappers.
Keeps direct class imports working while allowing lazy lookup via REWARD_MODELS.
"""

from rift.gym_carla.reward.reward_model.carl_reward import CaRLRewardModel
from rift.gym_carla.reward.reward_model.gigaflow_reward import GigaFlowRewardModel
from rift.gym_carla.reward.reward_model.corrective_reward import CorrectiveRewardModel
from rift.gym_carla.reward.reward_model.sparse_reward import SparseRewardModel
from rift.util.lazy_registry import LazyClassRegistry


REWARD_MODELS = LazyClassRegistry({
    "carl": "rift.gym_carla.reward.reward_model.carl_reward.CaRLRewardModel",
    "corrective": "rift.gym_carla.reward.reward_model.corrective_reward.CorrectiveRewardModel",
    "gigaflow": "rift.gym_carla.reward.reward_model.gigaflow_reward.GigaFlowRewardModel",
    "sparse": "rift.gym_carla.reward.reward_model.sparse_reward.SparseRewardModel",
})

__all__ = [
    "CaRLRewardModel",
    "CorrectiveRewardModel",
    "GigaFlowRewardModel",
    "SparseRewardModel",
    "REWARD_MODELS",
]