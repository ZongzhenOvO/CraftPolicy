import argparse
from collections import defaultdict, OrderedDict
from pathlib import Path
import torch

# -------------------- CKPT I/O & format handling --------------------

def load_state_dict(ckpt_path):
    """
    Load a checkpoint and return:
      - Ordered state_dict of tensors
      - The original wrapper object (if any)
      - The key inside wrapper that holds the state_dict (e.g., 'state_dict' or 'model'), or None
    Supports common formats: raw state_dict, {'state_dict': ...}, {'model': ...}.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if isinstance(ckpt, dict) and "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
        sd = ckpt["state_dict"]
        wrapper = ckpt
        wrapper_key = "state_dict"
    elif isinstance(ckpt, dict) and "model" in ckpt and isinstance(ckpt["model"], dict):
        sd = ckpt["model"]
        wrapper = ckpt
        wrapper_key = "model"
    elif isinstance(ckpt, dict):
        sd = ckpt
        wrapper = ckpt
        wrapper_key = None
    else:
        raise ValueError(f"Unrecognized checkpoint format: {ckpt_path}")
    return OrderedDict(sd), wrapper, wrapper_key

def strip_prefix(sd: dict, prefix: str):
    """
    If most keys start with `prefix` (e.g., 'module.' from DDP), strip it.
    Returns (possibly) modified state_dict and a boolean indicating if stripping happened.
    """
    keys = list(sd.keys())
    cnt = sum(k.startswith(prefix) for k in keys)
    if cnt >= max(1, int(0.6 * len(keys))):
        new_sd = OrderedDict()
        for k, v in sd.items():
            new_sd[k[len(prefix):] if k.startswith(prefix) else k] = v
        return new_sd, True
    return sd, False

def subdict_by_prefix(sd: dict, prefix: str):
    """
    Return a shallow sub-dict containing keys under `prefix.` but with that prefix removed.
    Example:
      sd['model.agent_predictor.lin.weight'] -> subdict['lin.weight']
    """
    p = prefix if prefix.endswith(".") else prefix + "."
    return OrderedDict((k[len(p):], v) for k, v in sd.items() if k.startswith(p))

def join_key(prefix, child):
    """Join hierarchical names with a dot."""
    if not prefix:
        return child
    return prefix + "." + child

# -------------------- Structure tree & stats --------------------

def tensor_nparams(t):
    """Number of elements if tensor, else 0."""
    if isinstance(t, torch.Tensor):
        return t.numel()
    return 0

def human_count(n):
    """Human-readable parameter counts."""
    if n < 1e3: return str(n)
    if n < 1e6: return f"{n/1e3:.1f}K"
    if n < 1e9: return f"{n/1e6:.2f}M"
    return f"{n/1e9:.2f}B"

def build_tree_from_keys(sd: OrderedDict):
    """
    Build a "module tree" from state_dict keys.
    Leaves are parameters (weight/bias/...), internal nodes are module prefixes.
    """
    root = {"__params__": [], "__children__": defaultdict(dict)}
    for k, v in sd.items():
        parts = k.split(".")
        node = root
        for i, part in enumerate(parts):
            is_leaf = (i == len(parts) - 1)
            if is_leaf:
                node.setdefault("__params__", []).append((part, v))
            else:
                node = node["__children__"].setdefault(part, {"__params__": [], "__children__": defaultdict(dict)})
    return root

def summarize_node(node):
    """Recursively count total parameters under this node."""
    total = 0
    for _, t in node.get("__params__", []):
        total += tensor_nparams(t)
    for child in node.get("__children__", {}).values():
        total += summarize_node(child)
    return total

def print_tree(node, prefix="", depth=0, max_depth=3, sample_per_level=3):
    """
    Pretty-print the module tree:
      - At each level, show total parameters under that node
      - Show a few leaf parameter examples (name/shape/dtype)
    """
    total = summarize_node(node)
    indent = "  " * depth
    node_name = prefix if prefix else "[root]"
    print(f"{indent}{node_name}  (params: {human_count(total)})")

    if depth >= max_depth:
        return

    # Show a few leaf params
    leafs = node.get("__params__", [])
    for pname, tens in leafs[:sample_per_level]:
        shape = tuple(tens.shape) if isinstance(tens, torch.Tensor) else str(type(tens))
        dtype = getattr(tens, "dtype", "n/a")
        print(f"{indent}  • {pname:<30} shape={shape} dtype={dtype}")
    if len(leafs) > sample_per_level:
        print(f"{indent}  • ... (+{len(leafs)-sample_per_level} more params)")

    # Recurse into children
    for child_name, child in node.get("__children__", {}).items():
        print_tree(child, join_key(prefix, child_name) if prefix else child_name,
                   depth+1, max_depth, sample_per_level)

def total_params(sd: OrderedDict):
    """Total number of parameters (elements) across all tensors in the state_dict."""
    return sum(tensor_nparams(v) for v in sd.values() if isinstance(v, torch.Tensor))

# -------------------- A/B comparison & block swap --------------------

def compare_blocks(sdA, sdB, block):
    """
    Compare the sub-namespace `block` in A and B:
      - keys only in A / only in B
      - shape matches / mismatches
      - parameter counts inside the block (A vs B)
    """
    blockA = subdict_by_prefix(sdA, block)
    blockB = subdict_by_prefix(sdB, block)
    keysA = set(blockA.keys())
    keysB = set(blockB.keys())
    inter = sorted(list(keysA & keysB))
    onlyA = sorted(list(keysA - keysB))
    onlyB = sorted(list(keysB - keysA))

    shape_mismatch = []
    shape_match = []
    for k in inter:
        a, b = blockA[k], blockB[k]
        if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.shape == b.shape:
            shape_match.append((k, tuple(a.shape)))
        else:
            sa = tuple(a.shape) if isinstance(a, torch.Tensor) else str(type(a))
            sb = tuple(b.shape) if isinstance(b, torch.Tensor) else str(type(b))
            shape_mismatch.append((k, sa, sb))

    return {
        "only_in_A": onlyA,
        "only_in_B": onlyB,
        "matches": shape_match,
        "mismatches": shape_mismatch,
        "nparams_A_block": total_params(subdict_by_prefix(sdA, block)),
        "nparams_B_block": total_params(subdict_by_prefix(sdB, block)),
    }

def check_block_trained(sdA, sdB, block, rtol=1e-5, atol=1e-8, ignore_bn_buffers=True, topk=20):
    """
    Check whether a block in checkpoint B has been actually trained
    (i.e., parameters changed compared to checkpoint A), or remains frozen.

    Logic:
      - Only compare tensors that exist in both A and B and have identical shapes.
      - Use torch.allclose with (rtol, atol) to decide if two tensors are "unchanged".
      - Collect per-tensor statistics (max abs diff, relative diff, L2 norm difference).
      - Optionally ignore BN statistics buffers (running_mean, running_var, num_batches_tracked).

    Args:
        sdA, sdB: OrderedDict state_dicts from two checkpoints.
        block: str, prefix of the block to check.
        rtol, atol: float, tolerances for torch.allclose.
        ignore_bn_buffers: bool, whether to skip BN buffers in the comparison.
        topk: int, number of top differing tensors to display in report.

    Returns:
        changed: bool, True if at least one tensor differs beyond tolerance.
        report: dict, detailed statistics and top changed tensors.
    """
    blockA = subdict_by_prefix(sdA, block)
    blockB = subdict_by_prefix(sdB, block)

    inter = sorted(list(set(blockA.keys()) & set(blockB.keys())))
    pairs = []
    for k in inter:
        a, b = blockA[k], blockB[k]
        if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)):
            continue
        if a.shape != b.shape:
            continue
        if ignore_bn_buffers and any(s in k for s in ["running_mean", "running_var", "num_batches_tracked"]):
            continue
        pairs.append((k, a, b))

    stats = []
    changed_cnt = 0
    total_cnt = len(pairs)
    total_l2_diff = 0.0
    total_l2_ref = 0.0

    for k, a, b in pairs:
        # Move to CPU for safe comparison
        a = a.detach().cpu()
        b = b.detach().cpu()

        equal = torch.allclose(a, b, rtol=rtol, atol=atol)
        diff = (a - b)
        abs_diff = diff.abs()
        max_abs = float(abs_diff.max().item()) if a.numel() > 0 else 0.0

        ref_norm = float(torch.norm(b).item()) if a.numel() > 0 else 0.0
        l2_diff = float(torch.norm(diff).item()) if a.numel() > 0 else 0.0
        rel = max_abs / (float(b.abs().max().item()) + 1e-12)

        total_l2_diff += l2_diff**2
        total_l2_ref  += ref_norm**2

        if not equal:
            changed_cnt += 1

        stats.append({
            "name": k,
            "equal": equal,
            "max_abs_diff": max_abs,
            "rel_max_diff": rel,
            "l2_diff": l2_diff,
            "ref_l2": ref_norm,
            "numel": a.numel(),
        })

    total_l2_diff = total_l2_diff ** 0.5
    total_l2_ref  = (total_l2_ref ** 0.5) if total_l2_ref > 0 else 0.0
    frac_changed = (changed_cnt / total_cnt) if total_cnt > 0 else 0.0

    # Sort by max absolute difference
    stats_sorted = sorted(stats, key=lambda x: x["max_abs_diff"], reverse=True)
    top_changed = [s for s in stats_sorted if not s["equal"]][:topk]

    report = {
        "block": block,
        "pairs_compared": total_cnt,
        "changed_count": changed_cnt,
        "changed_fraction": frac_changed,
        "total_l2_diff": total_l2_diff,
        "total_l2_ref": total_l2_ref,
        "relative_l2_diff": (total_l2_diff / (total_l2_ref + 1e-12)) if total_l2_ref > 0 else float("inf"),
        "top_changed": top_changed,
    }

    changed = (changed_cnt > 0)
    return changed, report


def replace_block(sd_A: OrderedDict, sd_B: OrderedDict, block_prefix: str):
    """
    Replace tensors under `block_prefix` in A with the same-named tensors from B.
    Only replaces entries with identical shapes. Others are skipped and logged.
    Returns the updated state_dict and a log dict.
    """
    blockA = subdict_by_prefix(sd_A, block_prefix)
    blockB = subdict_by_prefix(sd_B, block_prefix)
    log = {"replaced": [], "skipped_shape": [], "missing_in_B": [], "extra_in_B": []}

    setA = set(blockA.keys())
    setB = set(blockB.keys())
    log["missing_in_B"] = sorted(list(setA - setB))
    log["extra_in_B"] = sorted(list(setB - setA))

    pfx = block_prefix if block_prefix.endswith(".") else block_prefix + "."
    new_sd = OrderedDict(sd_A)
    for name in setA & setB:
        kA = pfx + name
        kB = pfx + name
        tA = sd_A[kA]
        tB = sd_B[kB]
        if isinstance(tA, torch.Tensor) and isinstance(tB, torch.Tensor) and tA.shape == tB.shape:
            new_sd[kA] = tB
            log["replaced"].append(kA)
        else:
            log["skipped_shape"].append((kA,
                                         tuple(tA.shape) if isinstance(tA, torch.Tensor) else type(tA),
                                         tuple(tB.shape) if isinstance(tB, torch.Tensor) else type(tB)))
    return new_sd, log

# -------------------- CLI entry --------------------

def main():
    ap = argparse.ArgumentParser(description="Report and optionally swap block from B into A.")
    ap.add_argument("--ckptA", type=str, default='rift/cbv/planning/model_ckpt/pluto/pluto_1M_aux_cil.ckpt', help="Path to pretrained A")
    ap.add_argument("--ckptB", type=str, default='rift/cbv/planning/model_ckpt/rift_pluto/rift_plus.ckpt', help="Path to pretrained B")
    ap.add_argument("--out", type=str, default="rift/cbv/planning/model_ckpt/pluto/pluto.ckpt", help="Output path")
    ap.add_argument("--block", type=str, default="model.agent_predictor", help="Module prefix to replace")
    ap.add_argument("--max-depth", type=int, default=3, help="Max tree depth to print")
    ap.add_argument("--sample-per-level", type=int, default=3, help="How many leaf params to show per node")
    ap.add_argument("--report-only", action="store_true", help="Only print report, do not swap/save")
    args = ap.parse_args()

    # 1) Load both checkpoints
    sdA, wrapA, keyA = load_state_dict(args.ckptA)
    sdB, wrapB, keyB = load_state_dict(args.ckptB)

    # 2) Normalize common distributed prefixes (e.g., 'module.')
    sdA, _ = strip_prefix(sdA, "module.")
    sdB, _ = strip_prefix(sdB, "module.")

    # 3) Overview
    print("="*80)
    print("CHECKPOINT OVERVIEW")
    print("-"*80)
    print(f"A: {args.ckptA}")
    print(f"  total params: {human_count(total_params(sdA))}")
    print(f"B: {args.ckptB}")
    print(f"  total params: {human_count(total_params(sdB))}")

    # 4) Structure (derived from state_dict keys)
    print("="*80)
    print("MODEL STRUCTURE (A) — parsed from state_dict keys")
    print("-"*80)
    treeA = build_tree_from_keys(sdA)
    print_tree(treeA, prefix="", depth=0, max_depth=args.max_depth, sample_per_level=args.sample_per_level)

    print("="*80)
    print("MODEL STRUCTURE (B) — parsed from state_dict keys")
    print("-"*80)
    treeB = build_tree_from_keys(sdB)
    print_tree(treeB, prefix="", depth=0, max_depth=args.max_depth, sample_per_level=args.sample_per_level)

    # 5) Block comparison
    print("="*80)
    print(f"BLOCK COMPARISON: '{args.block}'")
    print("-"*80)
    cmp_res = compare_blocks(sdA, sdB, args.block)
    print(f"Block params in A: {human_count(cmp_res['nparams_A_block'])}")
    print(f"Block params in B: {human_count(cmp_res['nparams_B_block'])}")

    print("\n• Keys only in A (missing in B):", len(cmp_res["only_in_A"]))
    for k in cmp_res["only_in_A"][:30]:
        print("  -", k)
    if len(cmp_res["only_in_A"]) > 30:
        print(f"  ... and {len(cmp_res['only_in_A']) - 30} more")

    print("\n• Keys only in B (extra vs A):", len(cmp_res["only_in_B"]))
    for k in cmp_res["only_in_B"][:30]:
        print("  -", k)
    if len(cmp_res["only_in_B"]) > 30:
        print(f"  ... and {len(cmp_res['only_in_B']) - 30} more")

    print("\n• Shape matches:", len(cmp_res["matches"]))
    for k, shp in cmp_res["matches"][:30]:
        print(f"  - {k:<50} {shp}")
    if len(cmp_res["matches"]) > 30:
        print(f"  ... and {len(cmp_res['matches']) - 30} more")

    print("\n• Shape mismatches:", len(cmp_res["mismatches"]))
    for k, sa, sb in cmp_res["mismatches"][:30]:
        print(f"  - {k:<50} A{sa} vs B{sb}")
    if len(cmp_res["mismatches"]) > 30:
        print(f"  ... and {len(cmp_res['mismatches']) - 30} more")

    print("\nPARAMETER CONSISTENCY (TRAINED vs FROZEN)")
    print("-"*80)
    changed, rep = check_block_trained(sdA, sdB, args.block, rtol=1e-5, atol=1e-8, ignore_bn_buffers=True, topk=20)
    print(f"Compared tensors (same name/shape, excluding BN buffers): {rep['pairs_compared']}")
    print(f"Changed tensors: {rep['changed_count']}  ({rep['changed_fraction']*100:.2f}%)")
    print(f"Total L2 diff: {rep['total_l2_diff']:.6g}  | Ref L2: {rep['total_l2_ref']:.6g}  | Relative L2: {rep['relative_l2_diff']:.6g}")
    if rep["top_changed"]:
        print("\nTop changed params (by max_abs_diff):")
        for s in rep["top_changed"]:
            print(f"  - {s['name']:<60} "
                  f"max_abs={s['max_abs_diff']:.6g}  rel_max={s['rel_max_diff']:.6g}  "
                  f"l2_diff={s['l2_diff']:.6g}  ref_l2={s['ref_l2']:.6g}  equal={s['equal']}")
    print(f"\n=> Verdict: block '{args.block}' WAS {'TRAINED/CHANGED' if changed else 'FROZEN/UNCHANGED'} under (rtol={1e-5}, atol={1e-8}).")


    # 6) Optional swap
    if args.report_only:
        print("\n[REPORT-ONLY] Skipping swap/save.")
        return

    new_sd, log = replace_block(sdA, sdB, args.block)

    # 7) Save back using A's original wrapper format
    if keyA is None:
        out_obj = dict(wrapA)
        out_obj.clear()
        out_obj.update(new_sd)
    else:
        out_obj = dict(wrapA)
        out_obj[keyA] = new_sd

    torch.save(out_obj, args.out)

    print("\n" + "="*80)
    print("SWAP SUMMARY")
    print("-"*80)
    print(f"Saved to: {args.out}")
    print(f"Replaced params: {len(log['replaced'])}")
    if log["skipped_shape"]:
        print("Skipped (shape mismatch):")
        for k, sA, sB in log["skipped_shape"][:30]:
            print(f"  - {k}: A{sA} vs B{sB}")
        if len(log["skipped_shape"]) > 30:
            print(f"  ... and {len(log['skipped_shape'])-30} more")
    if log["missing_in_B"]:
        print(f"Missing in B (present in A): {len(log['missing_in_B'])}")
    if log["extra_in_B"]:
        print(f"Extra in B (not in A): {len(log['extra_in_B'])}")

if __name__ == "__main__":
    main()