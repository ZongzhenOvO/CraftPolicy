import math

from torch.optim.lr_scheduler import _LRScheduler


class WarmupCosLR(_LRScheduler):
    """Warmup + cosine annealing scheduler for ego fine-tuning."""

    def __init__(
        self, optimizer, min_lr, lr, warmup_epochs, epochs, last_epoch=-1, verbose=False
    ) -> None:
        self.min_lr = min_lr
        self.lr = lr
        self.epochs = epochs
        self.warmup_epochs = warmup_epochs
        super(WarmupCosLR, self).__init__(optimizer, last_epoch, verbose)

    def state_dict(self):
        return {
            key: value for key, value in self.__dict__.items() if key != "optimizer"
        }

    def load_state_dict(self, state_dict):
        self.__dict__.update(state_dict)

    def get_init_lr(self):
        if self.warmup_epochs <= 0:
            return self.lr
        return self.lr / self.warmup_epochs

    def get_lr(self):
        warmup_epochs = max(int(self.warmup_epochs), 0)
        total_epochs = max(int(self.epochs), 1)

        if warmup_epochs > 0 and self.last_epoch < warmup_epochs:
            lr = self.lr * (self.last_epoch + 1) / self.warmup_epochs
        else:
            cosine_epochs = max(total_epochs - warmup_epochs, 1)
            cosine_step = min(max(self.last_epoch - warmup_epochs, 0), cosine_epochs)
            lr = self.min_lr + 0.5 * (self.lr - self.min_lr) * (
                1 + math.cos(math.pi * cosine_step / cosine_epochs)
            )

        if "lr_scale" in self.optimizer.param_groups[0]:
            return [lr * group["lr_scale"] for group in self.optimizer.param_groups]

        return [lr for _ in self.optimizer.param_groups]
