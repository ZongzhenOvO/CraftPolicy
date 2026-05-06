import torch


def merge_spatial_and_speed_trajectories(
    spat_traj: torch.Tensor,
    speed_traj: torch.Tensor,
    speed_hz: float = 5.0,
    target_hz: float = 2.0,
) -> torch.Tensor:
    """
    Combines a spatial path with a speed profile to create a timed trajectory.
    Supports linear extrapolation if the required distance exceeds the path length.

    Args:
        spat_traj: [num_mode, T_s, 2] - Geometric coordinates (~1m/2m spacing).
        speed_traj: [num_mode, T_v, 2] - Reference positions to derive speed.
        speed_hz: Input sampling rate of the speed profile.
        target_hz: Desired output sampling rate for the final trajectory.
    """
    num_mode, T_s, _ = spat_traj.shape
    _, T_v, _ = speed_traj.shape
    device = spat_traj.device

    # -----------------------------------------------------------
    # 1) Calculate Cumulative Distance (Arc-Length) for the Spatial Path
    # -----------------------------------------------------------
    spat_diff = spat_traj[:, 1:] - spat_traj[:, :-1]
    spat_step_dists = torch.norm(spat_diff, dim=-1)
    zeros_path = torch.zeros((num_mode, 1), device=device)
    # spat_cum_dists: [num_mode, T_s]
    spat_cum_dists = torch.cat([zeros_path, torch.cumsum(spat_step_dists, dim=1)], dim=1)

    # -----------------------------------------------------------
    # 2) Calculate Cumulative Distance for the Speed Profile
    # -----------------------------------------------------------
    dt_in = 1.0 / speed_hz
    speed_diff = speed_traj[:, 1:] - speed_traj[:, :-1]
    speed_step_dists = torch.norm(speed_diff, dim=-1)
    zeros_speed = torch.zeros((num_mode, 1), device=device)
    # speed_cum_dists: [num_mode, T_v] representing distance traveled over time
    speed_cum_dists = torch.cat([zeros_speed, torch.cumsum(speed_step_dists, dim=1)], dim=1)

    # Input time grid based on speed_hz
    t_in = torch.arange(T_v, device=device, dtype=torch.float32) * dt_in

    # -----------------------------------------------------------
    # 3) Resample Time to target_hz and Determine Target Distances
    # -----------------------------------------------------------
    dt_out = 1.0 / target_hz
    # Create target time grid [0.0, 0.5, 1.0, ...]
    t_out = torch.arange(0.0, t_in[-1] + 1e-6, dt_out, device=device)
    
    # Find which input time intervals the target times fall into
    idx_time = torch.searchsorted(t_in, t_out, right=True)
    idx_time = torch.clamp(idx_time, min=1, max=T_v - 1)

    t_lower, t_upper = t_in[idx_time - 1], t_in[idx_time]
    s_lower = speed_cum_dists[:, idx_time - 1] # [num_mode, T_out]
    s_upper = speed_cum_dists[:, idx_time]     # [num_mode, T_out]

    # Linear interpolation of distance over time
    alpha_time = (t_out - t_lower) / torch.clamp(t_upper - t_lower, min=1e-6)
    # target_s: The distance the agent should have traveled at each t_out
    target_s = s_lower + alpha_time * (s_upper - s_lower)

    # -----------------------------------------------------------
    # 4) Map Target Distances back to Spatial Coordinates (Vectorized)
    # -----------------------------------------------------------
    # Find the segments in the spatial path corresponding to target_s
    idx_path = torch.searchsorted(spat_cum_dists, target_s, right=True)
    # Clamp to [1, T_s-1] to ensure we always have a valid segment (lower and upper)
    # If target_s > max distance, idx_path stays at T_s-1, enabling extrapolation
    idx_path = torch.clamp(idx_path, min=1, max=T_s - 1)

    # Gather coordinates for interpolation
    idx_expanded = idx_path.unsqueeze(-1).expand(-1, -1, 2)
    coord_upper = torch.gather(spat_traj, 1, idx_expanded)
    coord_lower = torch.gather(spat_traj, 1, (idx_path - 1).unsqueeze(-1).expand(-1, -1, 2))

    # Gather arc-length boundaries
    s_upper_path = torch.gather(spat_cum_dists, 1, idx_path)
    s_lower_path = torch.gather(spat_cum_dists, 1, idx_path - 1)

    # Calculate interpolation factor alpha
    # If target_s > s_upper_path, alpha_path becomes > 1.0 (Extrapolation)
    denom_path = torch.clamp(s_upper_path - s_lower_path, min=1e-6)
    alpha_path = (target_s - s_lower_path) / denom_path
    
    # Final Spatiotemporal Trajectory: [num_mode, T_out, 2]
    final_traj = coord_lower + alpha_path.unsqueeze(-1) * (coord_upper - coord_lower)

    return final_traj

# ==========================================
# Verification Code
# ==========================================
if __name__ == "__main__":
    # Example: path with 2 m spacing, speed at 5 Hz, resample to 2 Hz
    num_mode = 1
    T_s = 7  # 0,2,4,6,8,10,12 meters
    spat_traj = torch.zeros(num_mode, T_s, 2)
    spat_traj[0, :, 0] = torch.arange(0, 14, 2.0)

    T_v = 11  # 2 seconds at 5 Hz (0.2s step)
    speed_traj = torch.zeros(num_mode, T_v, 2)
    for t in range(T_v):
        speed_traj[0, t, 0] = t * 1.5  # 1.5 m every 0.2s -> 7.5 m/s

    result = merge_spatial_and_speed_trajectories(spat_traj, speed_traj, speed_hz=5.0, target_hz=2.0)

    print("Input speed Hz -> output target Hz: 5 -> 2")
    print("Path ends at x =", spat_traj[0, -1, 0].item())
    print("Output steps (2 Hz):", result.shape[1])
    print("Final trajectory x coords:", result[0, :, 0].tolist())