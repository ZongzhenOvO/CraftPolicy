import argparse
import os
import time
from pathlib import Path

import torch
import pytest
from shapely.geometry import Polygon, LineString

from nuplan_plugin.maps.maps_datatypes import SemanticMapLayer
from rift.ego.forward_simulation.traj_eval.route_geometry_check import (
    get_road_matrix,
    get_route_geometry_matrix,
    longitudinal_division_points,
)


def _make_box(cx: float, cy: float, length: float = 2.0, width: float = 2.0):
    """Return FL, RL, RR, FR vertices for an axis-aligned box."""
    half_l, half_w = length * 0.5, width * 0.5
    return [
        [cx + half_l, cy + half_w],  # FL
        [cx - half_l, cy + half_w],  # RL
        [cx - half_l, cy - half_w],  # RR
        [cx + half_l, cy - half_w],  # FR
    ]


def _build_batch():
    lane_poly = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
    connector_poly = Polygon([(4, 1), (8, 1), (8, 3), (4, 3)])

    ego_vertices = torch.tensor(
        [[
            [
                _make_box(2.0, 2.0),   # inside lane only
                _make_box(6.0, 2.0),   # inside lane connector
                _make_box(20.0, 20.0), # outside everything
            ]
        ]],
        dtype=torch.float32,
    )

    batch_data = {
        "map_polys": [
            {
                "lane": {"polygon": lane_poly, "type": SemanticMapLayer.LANE},
                "connector": {"polygon": connector_poly, "type": SemanticMapLayer.LANE_CONNECTOR},
            }
        ]
    }

    batch_rollout = {"ego_vertices": ego_vertices}
    return batch_data, batch_rollout


def _build_route_geom_batch():
    """Return small synthetic batch for route_geometry_matrix tests."""
    lane_poly = Polygon([(-5, -2), (5, -2), (5, 2), (-5, 2)])
    lane_centerline = LineString([(-5, 0), (5, 0)])

    batch_data = {
        "map_polys": [
            {
                1: {
                    "polygon": lane_poly,
                    "centerline": lane_centerline,
                    "road_id": 10,
                    "lane_id": 1,
                    "width": 4.0,
                    "opposite_lane": False,
                    "type": SemanticMapLayer.LANE,
                }
            }
        ]
    }

    rollout_center = torch.tensor(
        [[[
            [0.0, 0.0],   # on center → ratio 0
            [0.0, 1.0],   # 1m lateral → ratio 0.5 with width 4
            [0.0, 3.5],   # outside polygon → off-road
        ]]],
        dtype=torch.float32,
    )  # [B=1, G=1, T=3, 2]

    batch_rollout = {
        "center": rollout_center,
        # reuse ego_vertices to keep get_road_matrix happy (boxes aligned with centers)
        "ego_vertices": torch.tensor(
            [[
                [
                    _make_box(0.0, 0.0),
                    _make_box(0.0, 1.0),
                    _make_box(0.0, 3.5),
                ]
            ]],
            dtype=torch.float32,
        ),
        # zero speed → no amplification
        "speed": torch.zeros((1, 1, 3), dtype=torch.float32),
    }

    return batch_data, batch_rollout


def test_lane_and_connector_masks():
    batch_data, batch_rollout = _build_batch()
    off_road, off_connector = get_road_matrix(batch_data, batch_rollout, majority_k=2)

    assert off_road.shape == (1, 1, 3)
    assert off_connector.shape == (1, 1, 3)

    # Inside lane only → on road but off connector; inside connector → both on; outside → both off
    expected_off_road = torch.tensor([[[False, False, True]]])
    expected_off_connector = torch.tensor([[[True, False, True]]])

    assert torch.equal(off_road.cpu(), expected_off_road)
    assert torch.equal(off_connector.cpu(), expected_off_connector)


def test_get_route_geometry_matrix_values(tmp_path):
    batch_data, batch_rollout = _build_route_geom_batch()
    lateral_dist = torch.zeros((1, 1, 3), dtype=torch.float32)

    center_dev_ratio, opp_lane, emergency_lane, off_road = get_route_geometry_matrix(batch_data, batch_rollout, lateral_dist)

    # Shapes
    assert center_dev_ratio.shape == (1, 1, 3)
    assert off_road.shape == (1, 1, 3)
    assert opp_lane.shape == (1, 1, 3)

    # Expected masks
    expected_off_road = torch.tensor([[[0.0, 0.0, 1.0]]], dtype=torch.float32)
    expected_center_ratio = torch.tensor([[[0.0, 0.5, 0.0]]], dtype=torch.float32)
    expected_opp = torch.tensor([[[False, False, False]]], dtype=torch.bool)

    assert torch.allclose(off_road.cpu(), expected_off_road)
    assert torch.allclose(center_dev_ratio.cpu(), expected_center_ratio)
    assert torch.equal(opp_lane.cpu(), expected_opp)

    # Visualization: centerline + rollout centers colored by ratio
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Polygon as MplPolygon

    lane_poly = next(iter(batch_data["map_polys"][0].values()))["polygon"]
    lane_cl = next(iter(batch_data["map_polys"][0].values()))["centerline"]

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.add_patch(MplPolygon(lane_poly.exterior.coords, facecolor="#d0f0c0", edgecolor="#4c8c3f", alpha=0.6, label="lane"))
    ax.plot(*lane_cl.xy, color="#2d6cdf", lw=2, label="centerline")

    centers = batch_rollout["center"][0, 0].cpu().numpy()
    ratios = center_dev_ratio[0, 0].cpu().numpy()
    colors = ["#1b7837", "#4dac26", "#d73027"]
    for i, (pt, r) in enumerate(zip(centers, ratios)):
        ax.scatter(pt[0], pt[1], color=colors[i], s=60, label=f"t={i}, ratio={r:.2f}")

    ax.set_xlim(-6, 6)
    ax.set_ylim(-4, 5)
    ax.set_aspect("equal")
    ax.legend(loc="upper right")
    ax.set_title("route_geometry_matrix sanity")

    out_file = tmp_path / "route_geometry_matrix.png"
    fig.savefig(out_file, dpi=120)
    plt.close(fig)

    assert out_file.exists()


def test_visualize_route_geometry(tmp_path):
    """Generate a quick visualization of lane vs connector coverage for sanity checks."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Polygon as MplPolygon
    batch_data, batch_rollout = _build_batch()
    off_road, off_connector = get_road_matrix(batch_data, batch_rollout, majority_k=2)

    division_pts = longitudinal_division_points(batch_rollout["ego_vertices"])[0, 0].cpu().numpy()

    fig, ax = plt.subplots(figsize=(5, 5))
    lane_poly = batch_data["map_polys"][0]["lane"]["polygon"]
    connector_poly = batch_data["map_polys"][0]["connector"]["polygon"]

    ax.add_patch(MplPolygon(lane_poly.exterior.coords, facecolor="#d0d8ff", edgecolor="#4a63af", alpha=0.6, label="lane"))
    ax.add_patch(MplPolygon(connector_poly.exterior.coords, facecolor="#ffe4b3", edgecolor="#c27a30", alpha=0.8, label="lane connector"))

    colors = ["red", "green", "black"]
    for t in range(division_pts.shape[0]):
        pts_t = division_pts[t]
        ax.scatter(pts_t[:, 0], pts_t[:, 1], color=colors[t], s=30, label=f"t={t}")

    ax.set_xlim(-1, 22)
    ax.set_ylim(-1, 22)
    ax.set_aspect("equal")
    ax.legend(loc="upper right")
    ax.set_title("Route geometry mask sanity")

    out_file = tmp_path / "route_geometry.png"
    fig.savefig(out_file, dpi=120)
    plt.close(fig)

    assert out_file.exists()
    assert off_road[0, 0, 0].item() is False
    assert off_connector[0, 0, 1].item() is False


def run_tests(save_dir: str = "images") -> None:
    batch_data, batch_rollout = _build_batch()
    off_road, off_connector = get_road_matrix(batch_data, batch_rollout, majority_k=2)

    expected_off_road = torch.tensor([[[False, False, True]]])
    expected_off_connector = torch.tensor([[[True, False, True]]])

    if not torch.equal(off_road.cpu(), expected_off_road):
        raise AssertionError("off_road mask mismatch")
    if not torch.equal(off_connector.cpu(), expected_off_connector):
        raise AssertionError("off_connector mask mismatch")

    try:
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
        from matplotlib.patches import Polygon as MplPolygon
    except ImportError:
        print("[WARN] matplotlib not installed; skipping visualization save.")
        return

    division_pts = longitudinal_division_points(batch_rollout["ego_vertices"])[0, 0].cpu().numpy()

    fig, ax = plt.subplots(figsize=(5, 5))
    lane_poly = batch_data["map_polys"][0]["lane"]["polygon"]
    connector_poly = batch_data["map_polys"][0]["connector"]["polygon"]

    ax.add_patch(MplPolygon(lane_poly.exterior.coords, facecolor="#d0d8ff", edgecolor="#4a63af", alpha=0.6, label="lane"))
    ax.add_patch(MplPolygon(connector_poly.exterior.coords, facecolor="#ffe4b3", edgecolor="#c27a30", alpha=0.8, label="lane connector"))

    colors = ["red", "green", "black"]
    for t in range(division_pts.shape[0]):
        pts_t = division_pts[t]
        ax.scatter(pts_t[:, 0], pts_t[:, 1], color=colors[t], s=30, label=f"t={t}")

    ax.set_xlim(-1, 22)
    ax.set_ylim(-1, 22)
    ax.set_aspect("equal")
    ax.legend(loc="best")
    ax.set_title("Route geometry mask sanity")

    out_dir = Path(__file__).parent / save_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "off_road.png"
    fig.savefig(out_file, dpi=120)
    plt.close(fig)

    print("[OK] get_road_matrix masks verified.")
    print(f"[OK] Visualization saved to {out_file.resolve()}")


def run_route_geom_demo(save_dir: str = "images") -> None:
    """Run get_route_geometry_matrix on a small batch, print tensors, and save a viz."""
    batch_data, batch_rollout = _build_route_geom_batch()
    lateral_dist = torch.zeros((1, 1, 3), dtype=torch.float32)
    center_dev_ratio, opp_lane, emergency_lane, off_road = get_route_geometry_matrix(batch_data, batch_rollout, lateral_dist)

    print("[ROUTE_GEOM] center_dev_ratio:\n", center_dev_ratio)
    print("[ROUTE_GEOM] off_road:\n", off_road)
    print("[ROUTE_GEOM] opposite_lane:\n", opp_lane)

    try:
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
        from matplotlib.patches import Polygon as MplPolygon
    except ImportError:
        print("[WARN] matplotlib not installed; skipping route geom visualization save.")
        return

    lane_poly = next(iter(batch_data["map_polys"][0].values()))["polygon"]
    lane_cl = next(iter(batch_data["map_polys"][0].values()))["centerline"]

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.add_patch(MplPolygon(lane_poly.exterior.coords, facecolor="#d0f0c0", edgecolor="#4c8c3f", alpha=0.6, label="lane"))
    ax.plot(*lane_cl.xy, color="#2d6cdf", lw=2, label="centerline")

    centers = batch_rollout["center"][0, 0].cpu().numpy()
    ratios = center_dev_ratio[0, 0].cpu().numpy()
    colors = ["#1b7837", "#4dac26", "#d73027"]
    for i, (pt, r) in enumerate(zip(centers, ratios)):
        ax.scatter(pt[0], pt[1], color=colors[i], s=60, label=f"t={i}, ratio={r:.2f}")

    ax.set_xlim(-6, 6)
    ax.set_ylim(-4, 5)
    ax.set_aspect("equal")
    ax.legend(loc="best")
    ax.set_title("route_geometry_matrix demo")

    out_dir = Path(__file__).parent / save_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "route_geometry_matrix_demo.png"
    fig.savefig(out_file, dpi=120)
    plt.close(fig)

    print(f"[OK] Route geometry visualization saved to {out_file.resolve()}")


def run_benchmarks():
    for B, G, T in [(128, 6, 16), (1500, 6, 40)]:
        lane_poly = Polygon([(-20, -3), (20, -3), (20, 3), (-20, 3)])
        lane_cl = LineString([(-20, 0), (20, 0)])

        map_entry = {
            1: {
                "polygon": lane_poly,
                "centerline": lane_cl,
                "road_id": 1,
                "lane_id": 1,
                "width": 6.0,
                "opposite_lane": False,
                "type": SemanticMapLayer.LANE,
            }
        }
        batch_map_polys = [map_entry for _ in range(B)]

        centers = torch.randn(B, G, T, 2, dtype=torch.float32) * 0.5
        centers[..., 1] += 0.2
        speeds = torch.zeros(B, G, T, dtype=torch.float32)

        boxes = torch.zeros(B, G, T, 4, 2, dtype=torch.float32)
        half = 0.5
        boxes[..., 0, 0] = centers[..., 0] + half
        boxes[..., 0, 1] = centers[..., 1] + half
        boxes[..., 1, 0] = centers[..., 0] - half
        boxes[..., 1, 1] = centers[..., 1] + half
        boxes[..., 2, 0] = centers[..., 0] - half
        boxes[..., 2, 1] = centers[..., 1] - half
        boxes[..., 3, 0] = centers[..., 0] + half
        boxes[..., 3, 1] = centers[..., 1] - half

        batch_data = {"map_polys": batch_map_polys}
        batch_rollout = {"center": centers, "ego_vertices": boxes, "speed": speeds}

        lateral_dist = torch.zeros((B, G, T), dtype=torch.float32)

        start = time.time()
        center_ratio, opp_lane, emergency_lane, off_road = get_route_geometry_matrix(batch_data, batch_rollout, lateral_dist)
        elapsed = time.time() - start

        print(
            f"[BENCH] B={B}, G={G}, T={T}: {elapsed:.3f}s, points={B*G*T}, per-pt={elapsed/(B*G*T):.6f}s"
        )
        print("    center_ratio mean/max:", center_ratio.mean().item(), center_ratio.max().item())
        print("    off_road sum:", off_road.sum().item(), "opp_lane sum:", opp_lane.sum().item())


@pytest.mark.skipif(not os.environ.get("ROUTE_GEOM_BENCH"), reason="Set ROUTE_GEOM_BENCH=1 to run benchmarks")
@pytest.mark.parametrize(
    "B,G,T",
    [
        (32, 4, 8),
        (128, 6, 16),
    ],
)
def test_route_geometry_matrix_benchmark(B, G, T):
    torch.manual_seed(0)

    # Simple shared lane for all batches
    lane_poly = Polygon([(-20, -3), (20, -3), (20, 3), (-20, 3)])
    lane_cl = LineString([(-20, 0), (20, 0)])

    map_entry = {
        1: {
            "polygon": lane_poly,
            "centerline": lane_cl,
            "road_id": 1,
            "lane_id": 1,
            "width": 6.0,
            "opposite_lane": False,
            "type": SemanticMapLayer.LANE,
        }
    }
    batch_map_polys = [map_entry for _ in range(B)]

    # Centers roughly around the centerline with small noise
    centers = torch.randn(B, G, T, 2, dtype=torch.float32) * 0.5
    centers[..., 0] += 0.0
    centers[..., 1] += 0.2

    speeds = torch.zeros(B, G, T, dtype=torch.float32)

    # Build ego vertices aligned with centers (square boxes)
    boxes = torch.zeros(B, G, T, 4, 2, dtype=torch.float32)
    half = 0.5
    boxes[..., 0, 0] = centers[..., 0] + half
    boxes[..., 0, 1] = centers[..., 1] + half
    boxes[..., 1, 0] = centers[..., 0] - half
    boxes[..., 1, 1] = centers[..., 1] + half
    boxes[..., 2, 0] = centers[..., 0] - half
    boxes[..., 2, 1] = centers[..., 1] - half
    boxes[..., 3, 0] = centers[..., 0] + half
    boxes[..., 3, 1] = centers[..., 1] - half

    batch_data = {"map_polys": batch_map_polys}
    batch_rollout = {"center": centers, "ego_vertices": boxes, "speed": speeds}

    lateral_dist = torch.zeros((B, G, T), dtype=torch.float32)

    start = time.time()
    center_ratio, opp_lane, emergency_lane, off_road = get_route_geometry_matrix(batch_data, batch_rollout, lateral_dist)
    elapsed = time.time() - start

    assert center_ratio.shape == (B, G, T)
    assert off_road.shape == (B, G, T)
    assert opp_lane.shape == (B, G, T)

    print(f"[BENCH] B={B}, G={G}, T={T}: {elapsed:.3f}s, points={B*G*T}, per-pt={elapsed/(B*G*T):.6f}s")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Test route geometry helpers with synthetic cases")
    parser.add_argument("--save-dir", type=str, default="images", help="Where to save visualization under test directory")
    parser.add_argument("--bench", action="store_true", help="Run lightweight benchmarks for get_route_geometry_matrix")
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    run_tests(save_dir=args.save_dir)
    run_route_geom_demo(save_dir=args.save_dir)
    if args.bench:
        run_benchmarks()


if __name__ == "__main__":
    main()
