#!/usr/bin/env python3
"""
Simple correctness + performance test for decoder.check_collision.

Usage:
  conda run -n plansynth310 python tools/test/test_decoder_collision_check.py
  conda run -n plansynth310 python tools/test/test_decoder_collision_check.py --num-random 20000 --num-bench 200000
"""

import argparse
import ast
import time
from pathlib import Path

import torch


X, Y, Z, W, L, H, SIN_YAW, COS_YAW, VX, VY, VZ = list(range(11))
YAW = 6


def load_check_collision_from_decoder(decoder_path: Path):
    source = decoder_path.read_text(encoding="utf-8")
    module = ast.parse(source)

    check_collision_src = None
    for node in module.body:
        if isinstance(node, ast.FunctionDef) and node.name == "check_collision":
            check_collision_src = ast.get_source_segment(source, node)
            break

    if check_collision_src is None:
        raise RuntimeError("Cannot find function 'check_collision' in decoder.py")

    namespace = {
        "torch": torch,
        "X": X,
        "Y": Y,
        "W": W,
        "L": L,
        "YAW": YAW,
    }
    exec(check_collision_src, namespace)
    return namespace["check_collision"]


def reference_check_collision(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.BoolTensor:
    """Slow but simple reference SAT implementation with per-sample loop."""

    def corners_of_box(box: torch.Tensor) -> torch.Tensor:
        cx, cy = box[X], box[Y]
        hw = box[W] * 0.5
        hl = box[L] * 0.5
        yaw = box[YAW]

        c = torch.cos(yaw)
        s = torch.sin(yaw)
        rot = torch.tensor([[c, -s], [s, c]], dtype=box.dtype, device=box.device)

        local = torch.tensor(
            [[hw, hl], [hw, -hl], [-hw, -hl], [-hw, hl]],
            dtype=box.dtype,
            device=box.device,
        )
        return local @ rot.T + torch.tensor([cx, cy], dtype=box.dtype, device=box.device)

    def sat_pair(c1: torch.Tensor, c2: torch.Tensor) -> bool:
        edges = []
        for i in range(4):
            j = (i + 1) % 4
            edges.append(c1[j] - c1[i])
            edges.append(c2[j] - c2[i])

        for e in edges:
            axis = torch.tensor([-e[1], e[0]], dtype=e.dtype, device=e.device)
            n = torch.linalg.norm(axis)
            if n < 1e-8:
                continue
            axis = axis / n
            p1 = c1 @ axis
            p2 = c2 @ axis
            if (p1.max() < p2.min()) or (p2.max() < p1.min()):
                return False
        return True

    assert boxes1.shape == boxes2.shape
    out = torch.zeros(boxes1.shape[0], dtype=torch.bool, device=boxes1.device)
    for i in range(boxes1.shape[0]):
        c1 = corners_of_box(boxes1[i])
        c2 = corners_of_box(boxes2[i])
        out[i] = sat_pair(c1, c2)
    return out


def build_random_boxes(n: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    b1 = torch.zeros((n, 7), dtype=torch.float32, device=device)
    b2 = torch.zeros((n, 7), dtype=torch.float32, device=device)

    b1[:, X:Y + 1] = torch.rand((n, 2), device=device) * 100 - 50
    b2[:, X:Y + 1] = b1[:, X:Y + 1] + torch.randn((n, 2), device=device) * 1.5

    b1[:, W] = torch.rand(n, device=device) * 2.5 + 1.5
    b1[:, L] = torch.rand(n, device=device) * 3.5 + 2.0
    b2[:, W] = torch.rand(n, device=device) * 2.5 + 1.5
    b2[:, L] = torch.rand(n, device=device) * 3.5 + 2.0

    b1[:, H] = 1.5
    b2[:, H] = 1.5
    b1[:, YAW] = (torch.rand(n, device=device) - 0.5) * 2 * torch.pi
    b2[:, YAW] = (torch.rand(n, device=device) - 0.5) * 2 * torch.pi
    return b1, b2


def run_correctness_tests(fast_fn, num_random: int, device: torch.device):
    print("[Correctness] Running fixed-case checks...")
    boxes1 = torch.tensor(
        [
            [0.0, 0.0, 0.0, 2.0, 4.0, 1.5, 0.0],   # overlap
            [0.0, 0.0, 0.0, 2.0, 4.0, 1.5, 0.0],   # no overlap
            [0.0, 0.0, 0.0, 2.0, 4.0, 1.5, 0.6],   # rotated overlap
            [0.0, 0.0, 0.0, 2.0, 4.0, 1.5, 0.0],   # touching edge
        ],
        dtype=torch.float32,
        device=device,
    )
    boxes2 = torch.tensor(
        [
            [0.5, 0.2, 0.0, 2.0, 4.0, 1.5, 0.0],
            [9.0, 9.0, 0.0, 2.0, 4.0, 1.5, 0.0],
            [0.7, -0.1, 0.0, 2.2, 4.2, 1.5, -0.4],
            [2.0, 0.0, 0.0, 2.0, 4.0, 1.5, 0.0],
        ],
        dtype=torch.float32,
        device=device,
    )

    got = fast_fn(boxes1, boxes2)
    expected = reference_check_collision(boxes1, boxes2)
    if not torch.equal(got, expected):
        raise AssertionError(f"Fixed-case mismatch: got={got.tolist()} expected={expected.tolist()}")
    print("[Correctness] Fixed cases passed.")

    print(f"[Correctness] Running random comparison, N={num_random}...")
    r1, r2 = build_random_boxes(num_random, device)
    out_fast = fast_fn(r1, r2)
    out_ref = reference_check_collision(r1, r2)

    mismatches = (out_fast ^ out_ref).sum().item()
    mismatch_rate = mismatches / max(1, num_random)
    print(f"[Correctness] mismatches={mismatches}/{num_random} ({mismatch_rate:.6%})")
    if mismatches != 0:
        raise AssertionError("Random-case mismatch detected between fast and reference implementations")


def run_performance_tests(fast_fn, num_bench: int, device: torch.device):
    print(f"[Perf] Benchmarking with N={num_bench}...")
    b1, b2 = build_random_boxes(num_bench, device)

    _ = fast_fn(b1[:1024], b2[:1024])
    _ = reference_check_collision(b1[:128], b2[:128])

    t0 = time.perf_counter()
    out_fast = fast_fn(b1, b2)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_fast = time.perf_counter() - t0

    ref_n = min(5000, num_bench)
    t1 = time.perf_counter()
    out_ref = reference_check_collision(b1[:ref_n], b2[:ref_n])
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_ref = time.perf_counter() - t1

    assert out_fast.shape[0] == num_bench
    assert out_ref.shape[0] == ref_n

    ref_scaled = t_ref * (num_bench / ref_n)
    speedup = ref_scaled / max(t_fast, 1e-12)

    print(f"[Perf] fast_time={t_fast:.6f}s for N={num_bench}")
    print(f"[Perf] ref_time={t_ref:.6f}s for N={ref_n} (scaled≈{ref_scaled:.6f}s for N={num_bench})")
    print(f"[Perf] estimated_speedup≈{speedup:.2f}x")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--decoder", type=str, default="rift/ego/b2d/adzoo/sparsedrive/mmdet3d_plugin/models/motion/decoder.py")
    parser.add_argument("--num-random", type=int, default=5000)
    parser.add_argument("--num-bench", type=int, default=100000)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()

    decoder_path = Path(args.decoder)
    if not decoder_path.exists():
        raise FileNotFoundError(f"decoder not found: {decoder_path}")

    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    print(f"[Info] Using device={device}")
    print(f"[Info] Decoder path={decoder_path}")

    fast_fn = load_check_collision_from_decoder(decoder_path)

    run_correctness_tests(fast_fn, num_random=args.num_random, device=device)
    run_performance_tests(fast_fn, num_bench=args.num_bench, device=device)

    print("[Done] All correctness checks passed.")


if __name__ == "__main__":
    main()
