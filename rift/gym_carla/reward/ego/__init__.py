from rift.util.lazy_registry import LazyClassRegistry


EGO_REWARD_MODELS = LazyClassRegistry({
    'carl': 'rift.gym_carla.reward.ego.carl_reward.EgoCaRLReward',
    'corrective': 'rift.gym_carla.reward.ego.corrective_reward.EgoCorrectiveReward',
    'gigaflow': 'rift.gym_carla.reward.ego.gigaflow_reward.EgoGigaFlowReward',
    'sparse': 'rift.gym_carla.reward.ego.sparse_reward.EgoSparseReward',
    'none': 'rift.gym_carla.reward.ego.none_reward.EgoNoneReward',
})


__all__ = ["EGO_REWARD_MODELS"]