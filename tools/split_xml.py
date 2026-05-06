import copy
from collections import defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET


def _town_name(route):
    return route.attrib.get('town', 'Unknown')


def _initial_split_by_town_offset(routes, num_parts):
    """Original logic: split each town group with a deterministic offset."""
    buckets = [[] for _ in range(num_parts)]
    grouped_by_town = defaultdict(list)

    for route in routes:
        grouped_by_town[_town_name(route)].append(route)

    # Keep previous behavior: iterate towns in insertion order.
    for town_name, town_routes in grouped_by_town.items():
        offset = sum(ord(ch) for ch in town_name) % num_parts
        for local_idx, route in enumerate(town_routes):
            target_bucket = (offset + local_idx) % num_parts
            buckets[target_bucket].append(route)

    return buckets


def _desired_bucket_sizes(total_routes, num_parts):
    base, extra = divmod(total_routes, num_parts)
    return [base + 1 if idx < extra else base for idx in range(num_parts)]


def _rebalance_buckets_minimal_move(buckets, desired_sizes):
    """Rebalance to near-equal sizes with minimal moves after initial split."""
    num_parts = len(buckets)
    town_counts_per_bucket = [defaultdict(int) for _ in range(num_parts)]
    for idx, bucket in enumerate(buckets):
        for route in bucket:
            town_counts_per_bucket[idx][_town_name(route)] += 1

    def _surplus_indices():
        return [i for i in range(num_parts) if len(buckets[i]) > desired_sizes[i]]

    def _deficit_indices():
        return [i for i in range(num_parts) if len(buckets[i]) < desired_sizes[i]]

    while True:
        deficit = _deficit_indices()
        surplus = _surplus_indices()
        if not deficit or not surplus:
            break

        receiver = deficit[0]
        donor = max(
            surplus,
            key=lambda i: (len(buckets[i]) - desired_sizes[i], len(buckets[i]), -i),
        )

        # Pick a route that best improves receiver town diversity.
        move_idx = min(
            range(len(buckets[donor])),
            key=lambda route_idx: (
                town_counts_per_bucket[receiver][_town_name(buckets[donor][route_idx])],
                town_counts_per_bucket[donor][_town_name(buckets[donor][route_idx])],
                route_idx,
            ),
        )
        moved_route = buckets[donor].pop(move_idx)
        moved_town = _town_name(moved_route)
        town_counts_per_bucket[donor][moved_town] -= 1
        town_counts_per_bucket[receiver][moved_town] += 1
        buckets[receiver].append(moved_route)

    return buckets


def split_routes_balanced_by_town(routes, num_parts):
    """Split routes into ``num_parts`` buckets.

    1) Keep original town-offset split behavior.
    2) Rebalance bucket sizes to be as even as possible.
    """
    if num_parts <= 0:
        raise ValueError("gpu_num must be a positive integer")

    # If there's only one route, duplicate it so every bucket gets work
    if len(routes) == 1 and num_parts > 1:
        return [[copy.deepcopy(routes[0])] for _ in range(num_parts)]

    desired_sizes = _desired_bucket_sizes(len(routes), num_parts)
    buckets = _initial_split_by_town_offset(routes, num_parts)
    buckets = _rebalance_buckets_minimal_move(buckets, desired_sizes)

    # Write independent XML elements per output file.
    return [[copy.deepcopy(route) for route in bucket] for bucket in buckets]

def main(base_route, save_path, gpu_num):
    base_route = Path(base_route)
    dataset_name = base_route.name  # bench2drive220

    tree = ET.parse(base_route.with_suffix('.xml'))
    root = tree.getroot()
    case = root.findall('route')
    results = split_routes_balanced_by_town(case, gpu_num)

    save_path = Path(save_path)
    save_path.mkdir(parents=True, exist_ok=True)
    for index, chunk in enumerate(results):
        new_root = ET.Element("routes")
        for x in chunk:
            new_root.append(x)
        new_tree = ET.ElementTree(new_root)
        save_name = save_path / f'{dataset_name}_{index}.xml'
        new_tree.write(save_name, encoding='utf-8', xml_declaration=True)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("base_route", type=str)
    parser.add_argument("save_path", type=str)
    parser.add_argument("gpu_num", type=int)
    args = parser.parse_args()
    main(args.base_route, args.save_path, args.gpu_num)
