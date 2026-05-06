#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Generate toy examples and visualize critical metrics.
Run manually: `python -m rift.util.critical_metrics.test.plot_toy_examples`
Outputs PNGs under the same folder.
"""
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')  # headless backend for CI
import matplotlib.pyplot as plt
import numpy as np

from rift.util.critical_metrics.a2a import get_a2a_metrics
from rift.util.critical_metrics.ea import compute_ea
from rift.util.critical_metrics.mei import compute_mei_bundle
from rift.util.critical_metrics.rttc import compute_RTTC


OUTPUT_DIR = Path(__file__).parent / "images"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _pair(distance=5.0, speed=5.0):
    return dict(
        x_A=0.0,
        y_A=0.0,
        v_A=speed,
        h_A=0.0,
        l_A=4.8,
        w_A=1.8,
        x_B=distance,
        y_B=0.0,
        v_B=speed,
        h_B=math.pi,
        l_B=4.8,
        w_B=1.8,
    )


def plot_rttc_vs_distance():
    distances = np.linspace(6.0, 60.0, num=30)
    rttc_values = []
    for d in distances:
        params = _pair(distance=d, speed=8.0)
        rttc_values.append(compute_RTTC(**params))

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(distances, rttc_values, marker='o')
    ax.set_xlabel('Initial distance (m)')
    ax.set_ylabel('RTTC (s)')
    ax.set_title('RTTC vs distance (head-on, equal speed)')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = OUTPUT_DIR / 'toy_rttc_distance.png'
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_act_mei_grid():
    distances = np.linspace(6.0, 40.0, num=20)
    rel_speeds = np.linspace(2.0, 12.0, num=20)
    ACT = np.zeros((len(rel_speeds), len(distances)))
    MEI = np.zeros_like(ACT)

    for i, v in enumerate(rel_speeds):
        for j, d in enumerate(distances):
            params = _pair(distance=d, speed=v)
            metrics = get_a2a_metrics(**params)
            ACT[i, j] = metrics['ACT']
            MEI[i, j] = metrics['MEI']

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    im0 = ax[0].imshow(ACT, origin='lower', aspect='auto',
                      extent=[distances[0], distances[-1], rel_speeds[0], rel_speeds[-1]],
                      cmap='viridis')
    ax[0].set_title('ACT heatmap')
    ax[0].set_xlabel('Distance (m)')
    ax[0].set_ylabel('Speed (m/s)')
    fig.colorbar(im0, ax=ax[0], fraction=0.046, pad=0.04)

    im1 = ax[1].imshow(MEI, origin='lower', aspect='auto',
                      extent=[distances[0], distances[-1], rel_speeds[0], rel_speeds[-1]],
                      cmap='plasma')
    ax[1].set_title('MEI heatmap')
    ax[1].set_xlabel('Distance (m)')
    fig.colorbar(im1, ax=ax[1], fraction=0.046, pad=0.04)

    fig.tight_layout()
    out = OUTPUT_DIR / 'toy_act_mei_heatmap.png'
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_mei_heatmap():
    distances = np.linspace(6.0, 40.0, num=20)
    rel_speeds = np.linspace(2.0, 12.0, num=20)
    MEI = np.zeros((len(rel_speeds), len(distances)))

    for i, v in enumerate(rel_speeds):
        for j, d in enumerate(distances):
            params = _pair(distance=d, speed=v)
            bundle = compute_mei_bundle(**params)
            MEI[i, j] = bundle['MEI']

    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(MEI, origin='lower', aspect='auto',
                   extent=[distances[0], distances[-1], rel_speeds[0], rel_speeds[-1]],
                   cmap='magma')
    ax.set_title('MEI heatmap')
    ax.set_xlabel('Distance (m)')
    ax.set_ylabel('Speed (m/s)')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='MEI')
    fig.tight_layout()
    out = OUTPUT_DIR / 'toy_mei_heatmap.png'
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_ea_lateral_grid():
    distances = np.linspace(8.0, 40.0, num=16)
    lateral_offsets = np.linspace(-8.0, 8.0, num=25)
    EA = np.zeros((len(lateral_offsets), len(distances)))
    speed = 10.0

    for i, dy in enumerate(lateral_offsets):
        for j, dx in enumerate(distances):
            params = _pair(distance=dx, speed=speed)
            params['y_B'] = dy
            EA[i, j] = compute_ea(**params)

    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(EA, origin='lower', aspect='auto',
                   extent=[distances[0], distances[-1], lateral_offsets[0], lateral_offsets[-1]],
                   cmap='cividis')
    ax.set_title('EA heatmap (lateral offset)')
    ax.set_xlabel('Longitudinal distance (m)')
    ax.set_ylabel('Lateral offset (m)')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='EA (m/s²)')
    fig.tight_layout()
    out = OUTPUT_DIR / 'toy_ea_heatmap.png'
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main():
    outputs = [
        plot_rttc_vs_distance(),
        plot_act_mei_grid(),
        plot_mei_heatmap(),
        plot_ea_lateral_grid(),
    ]
    print('Saved figures:')
    for path in outputs:
        print(path)


if __name__ == '__main__':
    main()

