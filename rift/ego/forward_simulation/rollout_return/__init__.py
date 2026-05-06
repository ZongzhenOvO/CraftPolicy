from rift.util.lazy_registry import LazyClassRegistry


RETURN_MODELS = LazyClassRegistry({
    "carl": "rift.ego.forward_simulation.rollout_return.carl.CaRLReturnModel",
    "gigaflow": "rift.ego.forward_simulation.rollout_return.gigaflow.GigaFlowReturnModel",
})

__all__ = ["RETURN_MODELS"]