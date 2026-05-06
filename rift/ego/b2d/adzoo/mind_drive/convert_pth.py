import os
import torch
import argparse
from collections import OrderedDict
from pathlib import Path


def sizeof_fmt(num_bytes: int) -> str:
    """Human-readable file size."""
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if num_bytes < 1024:
            return f"{num_bytes:.2f} {unit}"
        num_bytes /= 1024.0
    return f"{num_bytes:.2f} PB"

def tensor_bytes(state_dict) -> int:
    """Raw tensor bytes in a state_dict (uncompressed, only tensor storage)."""
    total = 0
    for v in state_dict.values():
        if torch.is_tensor(v):
            total += v.numel() * v.element_size()
    return total


def strip_unwanted_keys(state_dict):
    """
    Remove:
    1) all keys that start with 'value_net'
    2) all keys that end with 'rotary_emb.inv_freq'
    """
    new_state_dict = OrderedDict()
    removed_value_net_keys = []
    removed_rotary_keys = []

    for key, value in state_dict.items():
        if key.startswith("value_net"):
            removed_value_net_keys.append(key)
            continue

        if key.endswith("rotary_emb.inv_freq"):
            removed_rotary_keys.append(key)
            continue

        new_state_dict[key] = value

    # also clean metadata if exists
    if hasattr(state_dict, "_metadata"):
        metadata = getattr(state_dict, "_metadata")
        new_metadata = OrderedDict()
        for key, value in metadata.items():
            if key.startswith("value_net"):
                continue
            if key.endswith("rotary_emb.inv_freq"):
                continue
            new_metadata[key] = value
        new_state_dict._metadata = new_metadata

    return new_state_dict, removed_value_net_keys, removed_rotary_keys



def main():
    parser = argparse.ArgumentParser(
        description="Keep only state_dict and remove all 'value_net.*' keys."
    )
    parser.add_argument("--input_ckpt", type=Path, default=Path('rift/ego/b2d/ckpt/mind_drive/minddrive_rltrain.pth'), help="Input checkpoint path")
    parser.add_argument("--output_ckpt", type=Path, default=Path('rift/ego/b2d/ckpt/mind_drive/minddrive.pth'), help="Output checkpoint path")
    parser.add_argument(
        "--save-raw-state-dict",
        action="store_true",
        help="Save raw cleaned state_dict directly instead of {'state_dict': ...}",
    )
    args = parser.parse_args()

    checkpoint = torch.load(args.input_ckpt, map_location="cpu")

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict):
        state_dict = checkpoint
    else:
        raise TypeError("Unsupported checkpoint format: expected dict-like object.")

    cleaned_state_dict, removed_value_net_keys, removed_rotary_keys = strip_unwanted_keys(state_dict)

    if args.save_raw_state_dict:
        output_obj = cleaned_state_dict
    else:
        output_obj = {"state_dict": cleaned_state_dict}

    args.output_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output_obj, args.output_ckpt)

    file_size = args.output_ckpt.stat().st_size
    print(f"Saved file size (on disk): {file_size} bytes ({sizeof_fmt(file_size)})")

    print(f"Input checkpoint: {args.input_ckpt}")
    print(f"Output checkpoint: {args.output_ckpt}")
    print(f"Original key count: {len(state_dict)}")
    print(f"Removed value_net keys: {len(removed_value_net_keys)}")
    print(f"Removed rotary_emb.inv_freq keys: {len(removed_rotary_keys)}")
    print(f"Remaining key count: {len(cleaned_state_dict)}")
    if removed_value_net_keys:
        print("Example removed value_net keys:")
        for key in removed_value_net_keys[:5]:
            print(f"  - {key}")
    if removed_rotary_keys:
        print("Example removed rotary_emb.inv_freq keys:")
        for key in removed_rotary_keys[:5]:
            print(f"  - {key}")


if __name__ == "__main__":
    main()
