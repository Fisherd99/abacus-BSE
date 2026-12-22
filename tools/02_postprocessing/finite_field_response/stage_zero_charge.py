#!/usr/bin/env python3
"""Stage the converged zero-field charge density for finite-field response cases."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path


def input_value(path: Path, key: str, default: str = "") -> str:
    pattern = re.compile(rf"^\s*{re.escape(key)}\s+([^#\s]+)", re.MULTILINE)
    match = pattern.search(path.read_text())
    if match is None:
        return default
    return match.group(1).strip("\"'")


def resolve_read_directory(case: Path, suffix: str) -> Path:
    raw = input_value(case / "INPUT", "read_file_dir", "auto")
    if raw in ("", "auto"):
        return case / f"OUT.{suffix}"
    directory = Path(raw)
    if directory.is_absolute():
        return directory
    return case / directory


def load_workflow(root: Path) -> dict:
    path = root / "workflow.json"
    if not path.is_file():
        raise RuntimeError(f"workflow metadata is missing: {path}")
    workflow = json.loads(path.read_text())
    if "cases" not in workflow:
        raise RuntimeError(f"workflow metadata has no cases: {path}")
    return workflow


def stage_zero_charge(root: Path) -> list[tuple[str, Path]]:
    workflow = load_workflow(root)
    if not workflow.get("reuse_zero_charge", True):
        return []
    zero_records = [record for record in workflow["cases"] if record["name"] == "zero"]
    if len(zero_records) != 1:
        raise RuntimeError("workflow metadata must contain exactly one zero case")
    zero_dir = root / "zero"
    zero_suffix = input_value(zero_dir / "INPUT", "suffix", zero_records[0]["suffix"])
    source = (
        zero_dir / f"OUT.{zero_suffix}" / f"{zero_suffix}-CHARGE-DENSITY.restart"
    )
    if not source.is_file():
        raise RuntimeError(
            f"zero-field restart charge density is missing: {source}; "
            "run the zero case SCF first"
        )
    staged: list[tuple[str, Path]] = []
    for record in workflow["cases"]:
        name = record["name"]
        if name == "zero":
            continue
        case_dir = root / name
        suffix = input_value(case_dir / "INPUT", "suffix", record["suffix"])
        destination_dir = resolve_read_directory(case_dir, suffix)
        destination_dir.mkdir(parents=True, exist_ok=True)
        destination = destination_dir / f"{suffix}-CHARGE-DENSITY.restart"
        shutil.copy2(source, destination)
        staged.append((name, destination))
    return staged


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory containing workflow.json and case subdirectories")
    args = parser.parse_args()
    try:
        staged = stage_zero_charge(args.root)
    except RuntimeError as error:
        parser.error(str(error))
    if not staged:
        print("zero-field charge reuse is disabled; nothing staged")
        return 0
    for name, destination in staged:
        print(f"staged zero-field charge density for {name}: {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
