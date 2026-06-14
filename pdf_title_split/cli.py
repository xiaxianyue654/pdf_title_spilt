from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Iterable

from .bookmarks import compare_bookmarks_to_titles, flatten_bookmarks
from .config import HeadingDetectionConfig
from .detector import extract_title_tree
from .ml.export import export_candidates_for_annotation
from .models import TitleNode


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract a hierarchical title tree from a text-based PDF.")
    parser.add_argument("--input", required=True, help="Path to the input PDF file.")
    parser.add_argument("--output", required=True, help="Path to the JSON output file.")
    parser.add_argument("--print-tree", action="store_true", help="Print the extracted title tree to stdout.")
    parser.add_argument("--debug-candidates", action="store_true", help="Write heading candidate debug details to a sibling JSON file.")
    parser.add_argument("--compare-bookmarks", action="store_true", help="Compare extracted titles with embedded PDF bookmarks and write a sibling JSON report.")
    parser.add_argument("--enable-ml", action="store_true", help="Enable the optional ML title classifier.")
    parser.add_argument("--model-dir", help="Path to the trained ML model directory.")
    parser.add_argument("--ml-heading-threshold", type=float, help="Threshold for ML heading classification.")
    parser.add_argument("--ml-level-threshold", type=float, help="Threshold for ML level confidence.")
    parser.add_argument("--export-annotation-jsonl", help="Optional JSONL export path for ML candidate annotation.")
    args = parser.parse_args()

    config = HeadingDetectionConfig(
        enable_ml_classifier=args.enable_ml,
        model_dir=args.model_dir,
        ml_heading_threshold=args.ml_heading_threshold if args.ml_heading_threshold is not None else HeadingDetectionConfig().ml_heading_threshold,
        ml_level_confidence_threshold=args.ml_level_threshold if args.ml_level_threshold is not None else HeadingDetectionConfig().ml_level_confidence_threshold,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    result = extract_title_tree(args.input, config)
    output_path.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    if args.print_tree:
        print_tree(result.title_tree)
    if args.debug_candidates:
        debug_path = output_path.with_suffix(".candidates.json")
        debug_path.write_text(json.dumps([candidate.to_dict() for candidate in result.candidates], ensure_ascii=False, indent=2), encoding="utf-8")
    if args.compare_bookmarks:
        bookmark_path = output_path.with_suffix(".bookmarks_diff.json")
        bookmarks = flatten_bookmarks(args.input)
        report = compare_bookmarks_to_titles(bookmarks, list(flatten_title_nodes(result.title_tree)))
        bookmark_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.export_annotation_jsonl:
        export_candidates_for_annotation(args.input, args.export_annotation_jsonl, config)
    return 0


def print_tree(nodes: list[TitleNode]) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except OSError:
            pass
    for node in nodes:
        _print_node(node, depth=0)


def _print_node(node: TitleNode, depth: int) -> None:
    indent = "  " * depth
    label = format_node_label(node.numbering, node.title)
    print(f"{indent}- L{node.level} {label} (p{node.page_start}:{node.line_start}, score={node.score:.2f})")
    for child in node.children:
        _print_node(child, depth + 1)


def flatten_title_nodes(nodes: Iterable[TitleNode]) -> Iterable[dict[str, object]]:
    for node in nodes:
        yield {"level": node.level, "title": format_node_label(node.numbering, node.title)}
        yield from flatten_title_nodes(node.children)


def format_node_label(numbering: str | None, title: str) -> str:
    if numbering and title:
        return f"{numbering} {title}"
    return numbering or title
