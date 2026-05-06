from functools import lru_cache
import numpy as np
import torch
import torch.nn.functional as F
from typing import Tuple, Optional

def compute_agents_vertices_numpy(
    center: np.ndarray,
    heading: np.ndarray,
    shape: np.ndarray,
) -> np.ndarray:
    """
    Args:
        position: (N, T, 2)
        heading: (N, T)
        shape: (N, 2) [width, length]
    Returns:
        4 corners of oriented box (FL, RL, RR, FR)
        vertices: (N, T, 4, 2)
    """
    # Extracting dimensions
    N, T = center.shape[0], center.shape[1]

    # Reshaping the arrays for calculations
    center = center.reshape(N * T, 2)
    heading = heading.reshape(N * T)

    if shape.ndim == 2:
        shape = (shape / 2).repeat(T, axis=0)
    else:
        shape = (shape / 2).reshape(N * T, 2)

    # Calculating half width and half_l
    half_w = shape[:, 0]
    half_l = shape[:, 1]

    # Calculating cos and sin of headings
    cos_heading = np.cos(heading)[:, None]
    sin_heading = np.sin(heading)[:, None]
    rot_mat = np.stack([cos_heading, sin_heading, -sin_heading, cos_heading], axis=-1).reshape(
        N * T, 2, 2
    )

    offset_width = np.stack([half_w, half_w, -half_w, -half_w], axis=-1)
    offset_length = np.stack([half_l, -half_l, -half_l, half_l], axis=-1)

    vertices = np.stack([offset_length, offset_width], axis=-1)
    vertices = np.matmul(vertices, rot_mat) + center[:, None]

    # Calculating vertices
    vertices = vertices.reshape(N, T, 4, 2)

    return vertices


def compute_agents_vertices_torch(
    center:  torch.Tensor,  # [..., Tr, 2] – agent centres (x, y)
    heading: torch.Tensor,  # [..., Tr]    – heading in radians
    shape:   torch.Tensor   # [..., 2] or [..., Tr, 2] – [width, length]
) -> torch.Tensor:
    """
    Compute the four corner vertices of an oriented bounding box for each agent.

    Parameters
    ----------
    center : torch.Tensor
        Agent centre positions in world frame, shape [..., Tr, 2].
    heading : torch.Tensor
        Agent headings (yaw angles, radians), shape [..., Tr].
    shape : torch.Tensor
        Vehicle size given as [width, length].  
        It can be time‑invariant with shape [..., 2] or
        time‑variant with shape [..., Tr, 2].

    Returns
    -------
    torch.Tensor
        Corner vertices in world frame, shape [..., Tr, 4, 2],
        ordered as Front‑Left, Rear‑Left, Rear‑Right, Front‑Right.
    """

    # ──────────────────────────────
    # 1. Make shape time‑aligned
    # ──────────────────────────────
    if shape.dim() == center.dim() - 1:
        # Expand width/length over the time dimension without real copy
        shape = shape.unsqueeze(-2).expand(*center.shape[:-2], center.shape[-2], 2)

    half_w = 0.5 * shape[..., 0]          # [..., Tr]
    half_l = 0.5 * shape[..., 1]          # [..., Tr]

    # ──────────────────────────────
    # 2. Local corner offsets (vehicle frame)
    #    Shape [..., Tr, 4]
    # ──────────────────────────────
    dx = torch.stack(( half_l, -half_l, -half_l,  half_l), dim=-1)
    dy = torch.stack(( half_w,  half_w, -half_w, -half_w), dim=-1)

    # ──────────────────────────────
    # 3. Rotate offsets into world frame
    #    (avoid building full 2×2 matrices)
    # ──────────────────────────────
    cos_h = torch.cos(heading).unsqueeze(-1)  # [..., Tr, 1]
    sin_h = torch.sin(heading).unsqueeze(-1)

    x_world = dx * cos_h - dy * sin_h         # [..., Tr, 4]
    y_world = dx * sin_h + dy * cos_h         # [..., Tr, 4]

    # ──────────────────────────────
    # 4. Translate to world centres and stack
    # ──────────────────────────────
    vertices = torch.stack((x_world, y_world), dim=-1)     # [..., Tr, 4, 2]

    return vertices + center.unsqueeze(-2)                 # broadcast translation


def _heading_wrap(delta: torch.Tensor) -> torch.Tensor:
    """Wrap angle difference to (‑π, π]."""
    return torch.atan2(torch.sin(delta), torch.cos(delta))


def _central_diff(x: torch.Tensor, time_step: float) -> torch.Tensor:
    """
    Second‑order central difference with first‑order fallback at the ends.

    Parameters
    ----------
    x : torch.Tensor
        Shape (N, T, …) – N is any flattenable batch size,
        differentiation is along dim 1 (time).
    time_step : float
        Sampling period.

    Returns
    -------
    torch.Tensor
        Same shape as `x`, containing ∂x/∂t.
    """
    mid = (x[:, 2:]   - x[:, :-2]) / (2.0 * time_step)   # (N, T‑2, …)
    fst = (x[:, 1:2]  - x[:, :1])   /  time_step         # (N, 1 , …)
    lst = (x[:, -1:]  - x[:, -2:-1]) / time_step         # (N, 1 , …)
    return torch.cat([fst, mid, lst], dim=1)


def _sg_smooth(
    x: torch.Tensor,               # (N, 1, T)  – batched 1‑D signals
    window: int,                   # SG window length (must be odd)
    order: int,                    # polynomial order (< window)
    chunk_size: int = 30_000       # batch splitting to save memory
) -> torch.Tensor:
    """
    Savitzky–Golay smoothing (0‑th derivative) implemented with 1‑D convolution.

    * Works with FP16 and FP32 inputs.
    * The SG kernel is computed in higher precision when needed, then
      cast back to the original dtype for the convolution itself.
    """
    # ─── Sanity checks ──────────────────────────────────────────────────────────
    assert window % 2 == 1,   "`window` must be odd."
    assert order < window,    "`order` must be smaller than `window`."

    device      = x.device
    orig_dtype  = x.dtype                         # keep track of input precision

    # Use higher precision only to build the kernel if necessary (pinv not in FP16)
    calc_dtype  = torch.float32 if orig_dtype == torch.float16 else orig_dtype

    # ─── Kernel constructor with memoisation ───────────────────────────────────
    @lru_cache(maxsize=None)                      # reuse for identical args
    def _make_kernel(window: int,
                     order:  int,
                     dtype:  torch.dtype,
                     device: torch.device) -> torch.Tensor:
        """Return a 1‑D SG kernel (shape: [1, 1, window])."""
        half_len = window // 2
        t = torch.arange(-half_len,
                          half_len + 1,
                          dtype=dtype,
                          device=device)          # (window,)
        A = torch.stack([t ** i for i in range(order + 1)], dim=1)  # (window, order+1)
        pinv = torch.linalg.pinv(A.T @ A) @ A.T                      # (order+1, window)
        k0   = pinv[0].flip(0)                                      # 0‑th row → kernel
        return k0.view(1, 1, -1)                                    # (1, 1, window)

    # Build / fetch kernel, then cast to the original dtype
    kernel = _make_kernel(window, order, calc_dtype, device).to(orig_dtype)

    half_len = window // 2            # needed for padding below
    outputs  = []

    # ─── Chunked convolution to limit peak memory ──────────────────────────────
    for i in range(0, x.size(0), chunk_size):
        x_chunk = x[i:i + chunk_size]                                       # (b, 1, T)
        x_pad   = F.pad(x_chunk, (half_len, half_len), mode='reflect')      # (b, 1, T+2h)
        smoothed = F.conv1d(x_pad, kernel).squeeze(1)                       # (b, T)
        outputs.append(smoothed)

    return torch.cat(outputs, dim=0)    # (N, T)

# ================================================================
#  Main kinematics function (generic leading dims)
# ================================================================
def derive_kinematics(
    headings: torch.Tensor,                       # [..., T]
    positions: Optional[torch.Tensor] = None,     # [..., T, 2]  (exclusive)
    speed:     Optional[torch.Tensor] = None,     # [..., T]
    time_step: float = 0.1,
    smooth_window: Optional[int] = 5,             # odd ⇒ enable SG smoothing
    smooth_order:  int = 2
) -> Tuple[torch.Tensor, torch.Tensor,
           torch.Tensor, torch.Tensor]:
    """
    Estimate physically consistent speed, acceleration, yaw‑rate,
    and yaw‑acceleration from either positions *or* speed plus headings.

    Works with any leading dimensions; results are returned in the
    same layout.

    Returns
    -------
    speed              : [..., T]
    acceleration       : [..., T]
    yaw_rate           : [..., T]
    yaw_acceleration   : [..., T]
    """
    # ------------------------------------------------------------
    # 0)  Input checks and flatten to (N_flat, T)
    # ------------------------------------------------------------
    assert (positions is not None) or (speed is not None), \
    "Provide at least one of `positions` or `speed`."

    lead_shape = headings.shape[:-1]               # arbitrary leading dims
    T = headings.shape[-1]
    N_flat = int(torch.prod(torch.tensor(lead_shape))) or 1

    device, dtype = headings.device, headings.dtype
    head_f = headings.reshape(N_flat, T)

    # Short sequences → zeros
    if T < 3:
        zeros = torch.zeros_like(head_f)
        zeros_full = zeros.reshape(*lead_shape, T)
        return zeros_full, zeros_full, zeros_full, zeros_full

    # ------------------------------------------------------------
    # 1)  Linear speed
    # ------------------------------------------------------------
    if speed is not None:
        speed_f = speed.reshape(N_flat, T).to(device=device, dtype=dtype)
    else:
        # Positions given, compute speed from them
        pos_f = positions.reshape(N_flat, T, 2)

        disp_mid  = pos_f[:, 2:] - pos_f[:, :-2]               # (N, T‑2, 2)
        speed_mid = disp_mid.norm(dim=-1) / (2 * time_step)    # (N, T‑2)

        speed_f = torch.zeros_like(head_f)
        speed_f[:, 1:-1] = speed_mid
        speed_f[:, 0]  = (pos_f[:, 1]  - pos_f[:, 0]).norm(dim=-1) / time_step
        speed_f[:, -1] = (pos_f[:, -1] - pos_f[:, -2]).norm(dim=-1) / time_step

    # Optional Savitzky–Golay smoothing (0‑th order only)
    if smooth_window is not None and smooth_window > 2 and smooth_window % 2 == 1:
        speed_f = _sg_smooth(speed_f.unsqueeze(1), smooth_window, smooth_order)

    # ------------------------------------------------------------
    # 2)  Linear acceleration
    # ------------------------------------------------------------
    accel_f = _central_diff(speed_f.unsqueeze(-1), time_step).squeeze(-1)

    # ------------------------------------------------------------
    # 3)  Yaw‑rate
    # ------------------------------------------------------------
    head_proc = head_f
    if smooth_window is not None and smooth_window > 2 and smooth_window % 2 == 1:
        head_proc = _sg_smooth(head_f.unsqueeze(1), smooth_window, smooth_order)

    dtheta_mid = _heading_wrap(head_proc[:, 2:] - head_proc[:, :-2])

    yaw_rate_f = torch.zeros_like(head_f)
    yaw_rate_f[:, 1:-1] = dtheta_mid / (2 * time_step)
    yaw_rate_f[:, 0]  = _heading_wrap(head_proc[:, 1]  - head_proc[:, 0])  / time_step
    yaw_rate_f[:, -1] = _heading_wrap(head_proc[:, -1] - head_proc[:, -2]) / time_step

    # ------------------------------------------------------------
    # 4)  Yaw‑acceleration
    # ------------------------------------------------------------
    yaw_accel_f = _central_diff(yaw_rate_f.unsqueeze(-1), time_step).squeeze(-1)

    # ------------------------------------------------------------
    # 5)  Restore original leading dims
    # ------------------------------------------------------------
    out_shape = (*lead_shape, T)
    speed_out          = speed_f.reshape(out_shape)
    accel_out          = accel_f.reshape(out_shape)
    yaw_rate_out       = yaw_rate_f.reshape(out_shape)
    yaw_accel_out      = yaw_accel_f.reshape(out_shape)

    return speed_out, accel_out, yaw_rate_out, yaw_accel_out