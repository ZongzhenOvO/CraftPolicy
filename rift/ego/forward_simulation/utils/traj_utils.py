import torch


def traj_extend(traj: torch.Tensor, dt: float = 0.5, out_steps: int = 6) -> torch.Tensor:
    """
    traj:  [B, G, T, 2]  at times dt,2dt,...,T*dt (future, no t=0)
    out :  [B, G, out_steps, 2]  at times dt..out_steps*dt (default 3s@2Hz => 6)
    """
    B, G, T, _ = traj.shape
    BG = B * G
    x = traj.reshape(BG, T, 2)  # merge for GPU throughput

    # --- target times: dt..out_steps*dt ---
    t_out = (torch.arange(1, out_steps + 1, device=traj.device, dtype=traj.dtype) * dt)  # [out_steps]
    K = min(T, out_steps)  # known horizon in output grid

    # --------- 1) smooth resample on [dt, K*dt] ----------
    if K == 1:
        known = x[:, :1, :]  # [BG,1,2]
    else:
        # tangents m: [BG,T,2], units: pos/sec
        m = torch.empty_like(x)
        m[:, 0]  = (x[:, 1] - x[:, 0]) / dt
        m[:, -1] = (x[:, -1] - x[:, -2]) / dt
        if T > 2:
            m[:, 1:-1] = 0.5 * (x[:, 2:] - x[:, :-2]) / dt

        # query times for known part: dt..K*dt
        tq = t_out[:K]                                  # [K]
        s  = tq / dt - 1.0                              # [K] in [0, K-1]
        i  = torch.floor(s).to(torch.long).clamp(0, T-2)  # [K]
        u  = (s - i.to(traj.dtype)).clamp(0.0, 1.0)     # [K]

        i1 = i + 1
        # fast gather: index_select creates [BG,K,2] directly (no huge expanded indices)
        p0 = x.index_select(1, i)
        p1 = x.index_select(1, i1)
        m0 = m.index_select(1, i)
        m1 = m.index_select(1, i1)

        # Hermite basis (broadcast over BG)
        u  = u.view(1, K, 1)
        u2 = u * u
        u3 = u2 * u
        h00 =  2*u3 - 3*u2 + 1
        h10 =      u3 - 2*u2 + u
        h01 = -2*u3 + 3*u2
        h11 =      u3 -   u2

        known = h00*p0 + h10*(dt*m0) + h01*p1 + h11*(dt*m1)  # [BG,K,2]

    if K == out_steps:
        return known.reshape(B, G, out_steps, 2)

    # --------- 2) extend along terminal heading (terminal velocity) ----------
    last = known[:, -1, :]                 # [BG,2]
    v = (known[:, -1, :] - known[:, -2, :]) / dt if K >= 2 else torch.zeros_like(last)  # [BG,2]

    r = out_steps - K
    steps = (torch.arange(1, r + 1, device=traj.device, dtype=traj.dtype) * dt).view(1, r, 1)  # [1,r,1]
    ext = last.view(BG, 1, 2) + v.view(BG, 1, 2) * steps  # [BG,r,2]

    out = torch.cat([known, ext], dim=1)  # [BG,out_steps,2]

    return out.reshape(B, G, out_steps, 2)
