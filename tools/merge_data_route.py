"""Merge individual route XMLs in ``rift/scenario/route/lead`` into one file.

Run this script to aggregate every ``route_*.xml`` under the lead directory into
a single XML (similar to ``bench2drive220.xml``). By default it writes to
``rift/scenario/route/lead.xml`` and keeps the original route ids.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET


def _indent(tree: ET.ElementTree, space: str = "  ", level: int = 0) -> None:
    """Pretty-print an ElementTree in place (Python < 3.9 fallback included)."""

    if hasattr(ET, "indent"):
        ET.indent(tree, space=space, level=level)
        return

    def _recursive(elem: ET.Element, depth: int) -> None:
        indent_str = "\n" + space * depth
        if len(elem):
            if not elem.text or not elem.text.strip():
                elem.text = indent_str + space
            for child in elem:
                _recursive(child, depth + 1)
            if not child.tail or not child.tail.strip():  # type: ignore[name-defined]
                child.tail = indent_str
        if depth and (not elem.tail or not elem.tail.strip()):
            elem.tail = indent_str

    _recursive(tree.getroot(), level)


def _normalize_route(route: ET.Element) -> str:
    """Normalize route id and child ordering.

    - id: drop 'route' prefix, strip leading underscores/zeros (default '0').
    - child order: waypoints -> scenarios -> weathers (others appended after).
    """

    raw_id = route.get("id", "")
    normalized_id = raw_id
    if raw_id:
        trimmed = raw_id
        if trimmed.startswith("route"):
            trimmed = trimmed[len("route") :]
        trimmed = trimmed.lstrip("_")
        trimmed = trimmed.lstrip("0") or "0"
        normalized_id = trimmed
        route.set("id", normalized_id)

    town_val = route.get("town")

    # Enforce attribute order: id, town, then others in original order.
    ordered_attrib: dict[str, str] = {}
    if route.get("id") is not None:
        ordered_attrib["id"] = route.get("id")  # type: ignore[arg-type]
    if town_val is not None:
        ordered_attrib["town"] = town_val

    for key, value in route.attrib.items():
        if key in ("id", "town"):
            continue
        ordered_attrib[key] = value

    route.attrib.clear()
    route.attrib.update(ordered_attrib)

    waypoints = None
    scenarios = None
    weathers = None
    others: list[ET.Element] = []

    for child in list(route):
        if child.tag == "waypoints":
            waypoints = child
        elif child.tag == "scenarios":
            scenarios = child
        elif child.tag == "weathers":
            weathers = child
        else:
            others.append(child)
        route.remove(child)

    for child in (waypoints, scenarios, weathers):
        if child is not None:
            route.append(child)
    for child in others:
        route.append(child)

    return normalized_id


def _count_scenarios(routes: list[ET.Element]) -> Counter[str]:
    counter: Counter[str] = Counter()
    for route in routes:
        found = False
        for scenarios in route.findall("scenarios"):
            for scenario in scenarios.findall("scenario"):
                scenario_type = scenario.get("type")
                if scenario_type:
                    counter[scenario_type] += 1
                    found = True
        if not found:
            counter["noScenarios"] += 1
    return counter


def _collect_routes(
    input_dir: Path,
    exclude_towns: set[str],
    include_towns: set[str],
) -> tuple[list[ET.Element], list[Path], Counter[str], Counter[str]]:
    xml_files = sorted(input_dir.glob("**/*.xml"))
    if not xml_files:
        raise FileNotFoundError(f"No XML files found in {input_dir}")

    routes: list[ET.Element] = []
    seen_ids: set[str] = set()
    all_routes: list[ET.Element] = []

    for xml_file in xml_files:
        tree = ET.parse(xml_file)
        root = tree.getroot()
        for idx, route in enumerate(root.findall("route")):
            normalized_id = _normalize_route(route)

            if not normalized_id or normalized_id in seen_ids:
                fallback = f"{xml_file.stem}"
                if fallback in seen_ids:
                    fallback = f"{fallback}_{idx}"
                route.set("id", fallback)
                normalized_id = _normalize_route(route)

            seen_ids.add(normalized_id)
            all_routes.append(route)

    counts_before = _count_scenarios(all_routes)

    for route in all_routes:
        town = route.get("town")

        waypoints = route.find("waypoints")
        positions = list(waypoints.findall("position")) if waypoints is not None else []
        if len(positions) <= 1:
            continue

        if include_towns:
            if not town or town not in include_towns:
                continue
        elif town and town in exclude_towns:
            continue

        routes.append(route)

    counts_after = _count_scenarios(routes)

    return routes, xml_files, counts_before, counts_after


def merge_routes(
    input_dir: Path,
    output_file: Path,
    xml_declaration: bool = False,
    exclude_towns: set[str] | None = None,
    include_towns: set[str] | None = None,
) -> None:
    exclude_towns = exclude_towns or set()
    include_towns = include_towns or set()
    routes, xml_files, counts_before, counts_after = _collect_routes(
        input_dir, exclude_towns, include_towns
    )

    merged_root = ET.Element("routes")
    for route in routes:
        merged_root.append(route)

    merged_tree = ET.ElementTree(merged_root)
    _indent(merged_tree)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    merged_tree.write(output_file, encoding="utf-8", xml_declaration=xml_declaration)

    print(
        f"Merged {len(routes)} routes from {len(xml_files)} files into {output_file}"
    )

    if include_towns:
        print(f"Included towns: {sorted(include_towns)}")
    elif exclude_towns:
        print(f"Excluded towns: {sorted(exclude_towns)}")

    if counts_before:
        print("Scenario counts (before -> after):")
        all_types = sorted(set(counts_before.keys()) | set(counts_after.keys()))
        for scenario_type in all_types:
            before = counts_before.get(scenario_type, 0)
            after = counts_after.get(scenario_type, 0)
            change = after - before
            delta = f" ({change:+d})" if change else ""
            print(f"  {scenario_type}: {before} -> {after}{delta}")

        total_after = sum(counts_after.values())
        print(f"Total scenarios after filtering: {total_after}")


def _default_paths() -> tuple[Path, Path]:
    project_root = Path(__file__).resolve().parent.parent
    base = project_root / "rift" / "scenario" / "route"
    return base / "lead", base / "lead.xml"


def _derive_output_path(
    output_file: Path,
    exclude_towns: set[str],
    include_towns: set[str],
) -> Path:
    """Adjust default output name when exclusions or inclusions are provided."""

    if not exclude_towns and not include_towns:
        return output_file

    stem = output_file.stem

    suffix = output_file.suffix

    def _shorten(names: set[str]) -> list[str]:
        short = []
        for name in sorted(names):
            if name.startswith("Town"):
                trimmed = name[len("Town") :].lstrip("0") or "0"
                short.append(trimmed)
            else:
                short.append(name)
        return short

    if include_towns:
        town_tokens = _shorten(include_towns)
        include_part = "_".join(f"T{token}" for token in town_tokens)
        return output_file.with_name(f"{stem}{include_part}{suffix}")

    town_part = "_".join(_shorten(exclude_towns))
    return output_file.with_name(f"{stem}_excl_{town_part}{suffix}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge route XML files under the lead directory into one file."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Directory containing per-scenario XMLs (overrides preset default).",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=None,
        help="Path to write merged XML (overrides preset default).",
    )
    parser.add_argument(
        "--xml-declaration",
        action="store_true",
        help="Include XML declaration at the top of the merged file.",
    )
    parser.add_argument(
        "--exclude-towns",
        type=str,
        nargs="*",
        default=[],
        help=(
            "Space-separated list of towns to exclude (e.g. --exclude-towns Town12 Town13)."
        ),
    )
    parser.add_argument(
        "--include-towns",
        type=str,
        nargs="*",
        default=[],
        help=(
            "Space-separated list of towns to include (takes priority over exclude)."
        ),
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    exclude_towns = set(args.exclude_towns)
    include_towns = set(args.include_towns)
    default_input, default_output = _default_paths()
    input_dir = args.input_dir or default_input
    user_output = args.output_file or default_output
    output_file = (
        _derive_output_path(user_output, exclude_towns, include_towns)
        if user_output == default_output
        else user_output
    )
    merge_routes(
        input_dir,
        output_file,
        xml_declaration=args.xml_declaration,
        exclude_towns=exclude_towns,
        include_towns=include_towns,
    )


if __name__ == "__main__":
    main()
