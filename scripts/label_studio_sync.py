#!/usr/bin/env python3
"""CLI for syncing small-mrz datasets with Label Studio (export tasks / import labels)."""

from __future__ import annotations

import argparse
import functools
import json
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# Allow running directly via `uv run python scripts/label_studio_sync.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.label_studio import (
    build_ls_tasks,
    convert_ls_export,
    export_yolo_dataset,
    load_split_rows,
)


def cmd_export(args: argparse.Namespace) -> None:
    rows = load_split_rows(args.splits_dir)
    splits = set(args.splits) if args.splits else None
    priors = set(args.priors) if args.priors else None

    tasks = build_ls_tasks(
        rows,
        local_files_prefix=args.local_files_prefix,
        image_base_url=args.image_base_url,
        splits=splits,
        priors=priors,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(tasks, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(tasks)} Label Studio tasks to {args.output}")
    if args.image_base_url:
        print(
            "Serve canonical images with CORS enabled:\n"
            "  uv run python scripts/label_studio_sync.py serve"
        )
    else:
        print(
            "Tip: Launch Label Studio with:\n"
            f"  LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true "
            f"LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT={(PROJECT_ROOT / 'data/processed/canonical').resolve()} "
            "label-studio start"
        )


class _CORSImageHandler(SimpleHTTPRequestHandler):
    """Static file handler adding permissive CORS headers for Label Studio."""

    def end_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        super().end_headers()

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.end_headers()


def cmd_serve(args: argparse.Namespace) -> None:
    root = args.canonical_dir.resolve()
    if not root.exists():
        raise SystemExit(f"Canonical image directory not found: {root}")
    handler = functools.partial(_CORSImageHandler, directory=str(root))
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"Serving {root} with CORS at http://{args.host}:{args.port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped image server.")
    finally:
        server.server_close()


def cmd_import(args: argparse.Namespace) -> None:
    if not args.ls_export.exists():
        raise SystemExit(f"Label Studio export file not found: {args.ls_export}")

    ls_tasks = json.loads(args.ls_export.read_text(encoding="utf-8"))
    records, warnings = convert_ls_export(ls_tasks)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=True) + "\n")

    print(f"Imported {len(records)} annotated records to {args.output}")
    if warnings:
        print(f"\nFound {len(warnings)} validation warning(s):")
        for w in warnings[:25]:
            print(f"  - {w}")
        if len(warnings) > 25:
            print(f"  ... and {len(warnings) - 25} more.")

    if args.export_yolo:
        rows = load_split_rows(args.splits_dir)
        split_lookup = {r["image_id"]: r["split"] for r in rows}
        counts = export_yolo_dataset(
            records,
            split_by_image_id=split_lookup,
            canonical_dir=args.canonical_dir,
            yolo_dir=args.yolo_dir,
        )
        print(f"Exported YOLO dataset to {args.yolo_dir}: {counts}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sync small-mrz with Label Studio.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_exp = sub.add_parser("export", help="Generate Label Studio import tasks JSON.")
    p_exp.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    p_exp.add_argument(
        "--output", type=Path, default=Path("data/annotations/label_studio_tasks.json")
    )
    p_exp.add_argument(
        "--local-files-prefix",
        type=str,
        default="",
        help="Optional prefix under LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT.",
    )
    p_exp.add_argument(
        "--image-base-url",
        type=str,
        default="http://127.0.0.1:8765",
        help="Base HTTP URL for serving canonical images (pass '' to use /data/local-files/).",
    )
    p_exp.add_argument("--splits", nargs="*", choices=["train", "val", "test"])
    p_exp.add_argument("--priors", nargs="*", choices=["high", "medium", "low", "unknown"])
    p_exp.set_defaults(func=cmd_export)

    p_srv = sub.add_parser("serve", help="Serve canonical images locally with CORS for Label Studio.")
    p_srv.add_argument("--canonical-dir", type=Path, default=Path("data/processed/canonical"))
    p_srv.add_argument("--host", type=str, default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8765)
    p_srv.set_defaults(func=cmd_serve)

    p_imp = sub.add_parser("import", help="Convert Label Studio JSON export to annotations.jsonl.")
    p_imp.add_argument("ls_export", type=Path, help="Path to Label Studio JSON export.")
    p_imp.add_argument(
        "--output", type=Path, default=Path("data/annotations/annotations.jsonl")
    )
    p_imp.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    p_imp.add_argument("--canonical-dir", type=Path, default=Path("data/processed/canonical"))
    p_imp.add_argument("--yolo-dir", type=Path, default=Path("data/processed/yolo"))
    p_imp.add_argument(
        "--export-yolo",
        action="store_true",
        help="Also export YOLO detection dataset (images/labels + data.yaml).",
    )
    p_imp.set_defaults(func=cmd_import)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
