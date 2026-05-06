from rift.util.lazy_registry import LazyClassRegistry


CBV_REWARD_MODELS = LazyClassRegistry({
    'gigaflow': 'rift.gym_carla.reward.cbv.gigaflow_reward.CBVGigaFlowReward',
    'sparse': 'rift.gym_carla.reward.cbv.sparse_reward.CBVSparseReward',
    'none': 'rift.gym_carla.reward.cbv.none_reward.CBVNoneReward',
})

__all__ = ["CBV_REWARD_MODELS"]