import math
import torch


class BatchPIDTorch:
    """GPU-friendly batched PID controller."""

    def __init__(self, K_P=1.0, K_I=0.0, K_D=0.0, n=20,
                 device = None,
                 dtype = torch.float32):
        self.K_P, self.K_I, self.K_D = K_P, K_I, K_D
        self.n = n
        self.dtype = dtype

        # Lazily initialised buffers
        self._buf = None          # (B, n)
        self._ptr = None          # (B,)
        self._len = None          # (B,)
        self._max_error = None    # (B,)

    def to(self, device):
        target = torch.device(device)
        self.device = target
        return self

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
            Current error for each trajectory.

        Returns
        -------
        (B,) torch.Tensor : PID output
        """
        error = error.to(dtype=self.dtype)
        B = error.size(0)
        self._ensure_capacity(B)

        idx = self._ptr[:B]                                    # where to write
        prev_error = self._buf[torch.arange(B), idx]

        # Circular buffer update
        self._buf[torch.arange(B), idx] = error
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

    def __init__(self, max_throttle=1.0, brake_speed=0.4, brake_ratio=1.2, clip_delta=0.25, waypoint_time=0.5, dtype: torch.dtype = torch.float32):

        self.dtype = dtype

        self.turn_controller  = BatchPIDTorch(1.0, 0.75, 0.4, n=20, dtype=self.dtype)
        self.speed_controller = BatchPIDTorch(5.0,  0.5,  1.0, n=20, dtype=self.dtype)

        # Hyper-parameters
        self.alpha, self.beta = 0.5, 2.5
        self.min_aim_dis, self.max_aim_dis = 4.0, 8.0
        self.max_throttle = max_throttle
        self.brake_speed  = brake_speed
        self.brake_ratio  = brake_ratio
        self.clip_delta   = clip_delta
        self.waypoint_time = waypoint_time

        # Debug hooks
        self.desired_speed = None
        self.delta_angle   = None

    def to(self, device):
        target = torch.device(device)
        self.turn_controller.to(target)
        self.speed_controller.to(target)
        return self

    @torch.inference_mode()
    def control_pid(
        self,
        local_pos: torch.Tensor,   # (B, T, 2)
        speed:     torch.Tensor,   # (B,)
    ):
        """
        Torch batch version aligned with the NumPy controller logic.
        Return: (B, 3) => [throttle, steer, brake]
        """

        device = local_pos.device
        local_pos = local_pos.to(dtype=self.dtype)
        speed     = speed.to(dtype=self.dtype)

        B, T, _ = local_pos.shape

        # ---------------------------
        # 1) desired_speed (match NumPy)
        # desired_speed = mean(||p_{t+1}-p_t||) / 0.5
        # ---------------------------
        if T >= 2:
            seg_vec = local_pos[:, 1:] - local_pos[:, :-1]            # (B, T-1, 2)
            seg_len = seg_vec.norm(dim=-1)                            # (B, T-1)
            desired_speed = seg_len.mean(dim=1) / self.waypoint_time  # (B,)
        else:
            desired_speed = torch.zeros(B, dtype=self.dtype, device=device)

        # ---------------------------
        # 2) aim point (match NumPy)
        # aim_dist = clip(alpha*speed + beta, min_aim_dis, max_aim_dis)
        # closest_index = argmin(|norm(local_pos[:-1]) - aim_dist|)
        # aim = local_pos[closest_index]
        # ---------------------------
        aim_dist = torch.clamp(
            self.alpha * speed + self.beta,
            min=self.min_aim_dis,
            max=self.max_aim_dis
        )  # (B,)

        if T == 1:
            aim = local_pos[:, 0, :]  # (B, 2)
        else:
            norms = local_pos[:, :-1, :].norm(dim=-1)               # (B, T-1)
            idx = (norms - aim_dist[:, None]).abs().argmin(dim=1)   # (B,)
            aim = local_pos[torch.arange(B, device=device), idx, :] # (B, 2)

        # ---------------------------
        # 3) brake (match NumPy boolean logic)
        # brake = desired_speed < brake_speed OR (speed/desired_speed) > brake_ratio
        # ---------------------------
        speed_ratio = speed / desired_speed.clamp(min=1e-4)
        brake_flag = (desired_speed < self.brake_speed) | (speed_ratio > self.brake_ratio)

        # ---------------------------
        # 4) throttle (match NumPy)
        # delta = clip(desired_speed - speed, 0, clip_delta)
        # throttle = PID(delta); clip to [0, max_throttle]; if brake -> 0
        # ---------------------------
        delta = torch.clamp(desired_speed - speed, min=0.0, max=self.clip_delta)  # (B,)
        throttle = self.speed_controller.step(delta)                               # (B,)
        throttle = torch.clamp(throttle, min=0.0, max=self.max_throttle)
        throttle = torch.where(brake_flag, torch.zeros_like(throttle), throttle)

        # ---------------------------
        # 5) steer (match NumPy)
        # angle = degrees(pi/2 - atan2(y,x))/90
        # if speed < 0.01 -> angle=0
        # if brake -> angle=0
        # ---------------------------
        angle = torch.rad2deg(torch.atan2(aim[:, 1], aim[:, 0])) / 90.0  # radians
        angle = torch.where(speed < 0.01, torch.zeros_like(angle), angle)
        angle = torch.where(brake_flag, torch.zeros_like(angle), angle)

        steer = self.turn_controller.step(angle)
        steer = torch.clamp(steer, min=-1.0, max=1.0)

        # ---------------------------
        # 6) outputs
        # NumPy brake is bool; return float (0/1) for action tensor
        # ---------------------------
        brake = brake_flag.to(dtype=self.dtype)

        # debug
        self.desired_speed = desired_speed
        self.delta_angle   = angle

        return torch.stack([throttle, steer, brake], dim=1)  # (B, 3)

    # ------------------------------------------------------------------ #
    # Reset both embedded PID filters
    # ------------------------------------------------------------------ #
    def reset(self):
        self.turn_controller.reset()
        self.speed_controller.reset()
