import torch

from rift.util.torch_util import get_device_name


class BatchPIDTorch:
    """GPU-friendly batched PID controller."""

    def __init__(self, K_P=1.0, K_I=0.0, K_D=0.0, n=20,
                 device = None,
                 dtype = torch.float32):
        self.K_P, self.K_I, self.K_D = K_P, K_I, K_D
        self.n = n
        self.device = torch.device(device) if device else torch.device("cpu")
        self.dtype = dtype

        # Lazily initialised buffers
        self._buf = None          # (B, n)
        self._ptr = None          # (B,)
        self._len = None          # (B,)
        self._max_error = None    # (B,)

    # ------------------------------------------------------------------ #
    # Allocate / extend per-trajectory state to match current batch size
    # ------------------------------------------------------------------ #
    def _ensure_capacity(self, B: int):
        if self._buf is None:                 # first call
            self._buf       = torch.zeros((B, self.n), dtype=self.dtype, device=self.device)
            self._ptr       = torch.zeros(B, dtype=torch.long, device=self.device)
            self._len       = torch.zeros(B, dtype=torch.long, device=self.device)
            self._max_error = torch.zeros(B, dtype=self.dtype, device=self.device)
        elif self._buf.size(0) < B:           # batch has grown → pad arrays
            extra = B - self._buf.size(0)
            self._buf       = torch.cat([self._buf,
                                         torch.zeros((extra, self.n), dtype=self.dtype, device=self.device)], dim=0)
            self._ptr       = torch.cat([self._ptr,
                                         torch.zeros(extra, dtype=torch.long, device=self.device)], dim=0)
            self._len       = torch.cat([self._len,
                                         torch.zeros(extra, dtype=torch.long, device=self.device)], dim=0)
            self._max_error = torch.cat([self._max_error,
                                         torch.zeros(extra, dtype=self.dtype, device=self.device)], dim=0)

    # ------------------------------------------------------------------ #
    # Optional: clear integral / derivative history
    # ------------------------------------------------------------------ #
    def reset(self):
        if self._buf is not None:
            self._buf.zero_()
            self._ptr.zero_()
            self._len.zero_()
            self._max_error.zero_()

    # ------------------------------------------------------------------ #
    # Vectorised PID update
    # ------------------------------------------------------------------ #
    @torch.inference_mode()
    def step(self, error: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        error : (B,) torch.Tensor
            Current error for each trajectory (should already be on self.device).

        Returns
        -------
        (B,) torch.Tensor : PID output
        """
        error = error.to(device=self.device, dtype=self.dtype)
        B = error.size(0)
        self._ensure_capacity(B)

        idx = self._ptr[:B]                                    # where to write
        prev_error = self._buf[torch.arange(B, device=self.device), idx]

        # Circular buffer update
        self._buf[torch.arange(B, device=self.device), idx] = error
        self._ptr[:B] = (idx + 1) % self.n
        self._len[:B] = torch.clamp(self._len[:B] + 1, max=self.n)

        # Track running |error| max (kept only to mirror your original code)
        self._max_error[:B] = torch.maximum(self._max_error[:B], error.abs())

        integral   = self._buf[:B].sum(dim=1) / self._len[:B].clamp(min=1).to(self.dtype)
        derivative = error - prev_error

        return (self.K_P * error +
                self.K_I * integral +
                self.K_D * derivative)


class BatchPIDController:
    """Batched version of your PIDController that runs entirely on torch."""

    def __init__(self, sample_interval=10, max_throttle=0.75,
                 brake_speed=0.4, brake_ratio=1.2, brake_max_ratio=1.6, clip_delta=0.25,
                 dtype: torch.dtype = torch.float32):
        device_name = get_device_name()
        self.device = torch.device(device_name)
        self.dtype = dtype

        self.sample_interval = int(sample_interval)

        self.turn_controller  = BatchPIDTorch(1.25, 0.75, 0.3, n=20,
                                              device=self.device, dtype=self.dtype)
        self.speed_controller = BatchPIDTorch(5.0,  0.5,  1.0, n=20,
                                              device=self.device, dtype=self.dtype)

        # Hyper-parameters
        self.alpha, self.beta = 0.5, 2.5
        self.min_aim_dis, self.max_aim_dis = 5.0, 8.0
        self.max_throttle = max_throttle
        self.brake_speed  = brake_speed
        self.brake_ratio  = brake_ratio
        self.brake_max_ratio = brake_max_ratio
        self.clip_delta   = clip_delta

        # Debug hooks
        self.desired_speed = None
        self.delta_angle   = None

    # ------------------------------------------------------------------ #
    # Main control step (all GPU)
    # ------------------------------------------------------------------ #
    @torch.inference_mode()
    def control_pid(self,
                    local_pos: torch.Tensor,   # (B, T, 2)
                    speed:     torch.Tensor):  # (B,)
        """Return action tensor (B, 3) throttle, steer, brake on same device as controller."""

        local_pos = local_pos.to(device=self.device, dtype=self.dtype)
        speed     = speed.to(device=self.device, dtype=self.dtype)
        B, T, _ = local_pos.shape

        # 1. Resample waypoints ----------------------------------------------------
        if T >= self.sample_interval:
            local_pos_rs = local_pos[:, self.sample_interval-1::self.sample_interval]
        else:                                   # take the very last waypoint
            local_pos_rs = local_pos[:, -1:, :]

        # 2. Desired speed ---------------------------------------------------------
        seg_vec = local_pos_rs[:, 1:] - local_pos_rs[:, :-1]      # (B, T'-1, 2)
        if seg_vec.numel() == 0:                                 # only one waypoint
            desired_v = torch.zeros(B, device=self.device, dtype=self.dtype)
        else:
            seg_len = seg_vec.norm(dim=2)                        # (B, T'-1)
            desired_v = seg_len.mean(dim=1)                      # (B,)

        # 3. Aim point -------------------------------------------------------------
        aim_dist = torch.clamp(self.alpha * speed + self.beta,
                               min=self.min_aim_dis,
                               max=self.max_aim_dis)              # (B,)

        if local_pos_rs.size(1) == 1:
            aim = local_pos_rs[:, 0]                             # (B, 2)
        else:
            norms = local_pos_rs[:, :-1].norm(dim=2)             # (B, T'-1)
            idx = (norms - aim_dist[:, None]).abs().argmin(dim=1)  # (B,)
            aim = local_pos_rs[torch.arange(B, device=self.device), idx]  # (B, 2)

        # 4. Brake / throttle ------------------------------------------------------
        speed_ratio = speed / desired_v.clamp(min=1e-4)  # avoid division by zero
        brake_flag = (desired_v < self.brake_speed) | \
                (speed_ratio > self.brake_ratio)

        delta    = torch.clamp(desired_v - speed, min=-self.clip_delta, max=self.clip_delta)
        throttle = self.speed_controller.step(delta)
        throttle = torch.clamp(throttle, min=0.0, max=self.max_throttle)
        throttle = throttle * (~brake_flag)                           # zero throttle if braking

        # 5. Steering --------------------------------------------------------------
        angle = torch.rad2deg(torch.atan2(aim[:, 1], aim[:, 0])) / 90.0  # IMPORTANT !! for right-hand execution
        angle = torch.where((speed < 0.01) | brake_flag, torch.zeros_like(angle), angle)

        steer = self.turn_controller.step(angle)
        steer = torch.clamp(steer, min=-1.0, max=1.0)

        # 6. Debug -----------------------------------------------------------------
        self.desired_speed = desired_v
        self.delta_angle   = angle

        # 7.recalulate brake ratio
        denom     = max(self.brake_max_ratio - self.brake_ratio, 1e-6)   # avoid division by zero
        lin_part  = ((speed_ratio - self.brake_ratio) / denom).clamp_(0.0, 1.0)
        brake     = torch.where(desired_v < self.brake_speed,            # low speed boolen brake
                                torch.ones_like(speed_ratio), lin_part)  # high speed linear brake

        return torch.stack([throttle, steer, brake], dim=1)  # (B, 3)

    # ------------------------------------------------------------------ #
    # Reset both embedded PID filters
    # ------------------------------------------------------------------ #
    def reset(self):
        self.turn_controller.reset()
        self.speed_controller.reset()
