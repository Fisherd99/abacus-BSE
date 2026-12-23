#!/usr/bin/env python3
"""Prepare finite-field ABACUS cases for BEC/polarizability response."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from pathlib import Path

AXES = {"x": 1, "y": 2, "z": 3}
REQUIRED_FILES = ("INPUT", "STRU", "KPT")
SCHEMES = ("central", "forward", "backward")


def set_keyword(text: str, keyword: str, value: object) -> str:
    pattern = re.compile(rf"^(\s*{re.escape(keyword)}\s+).*$", re.MULTILINE)
    replacement = rf"\g<1>{value}"
    if pattern.search(text):
        return pattern.sub(replacement, text, count=1)
    if not text.endswith("\n"):
        text += "\n"
    return f"{text}{keyword:<27}{value}\n"


def remove_keyword(text: str, keyword: str) -> str:
    pattern = re.compile(rf"^\s*{re.escape(keyword)}\s+.*(?:\n|$)", re.MULTILINE)
    return pattern.sub("", text)


def get_keyword(text: str, keyword: str, default: str = "") -> str:
    pattern = re.compile(rf"^\s*{re.escape(keyword)}\s+([^#\s]+)", re.MULTILINE)
    match = pattern.search(text)
    return match.group(1) if match else default


def parse_properties(raw: str) -> set[str]:
    properties = {item.strip().lower() for item in raw.split(",") if item.strip()}
    allowed = {"bec", "polarizability"}
    unknown = properties - allowed
    if not properties or unknown:
        raise argparse.ArgumentTypeError(
            "properties must be bec, polarizability, or bec,polarizability"
        )
    return properties


def build_cases(
    scheme: str, field: float, properties: set[str],
    zero_force: bool, zero_stress: bool,
) -> list[tuple[str, int, float, bool, bool]]:
    if scheme not in SCHEMES:
        raise ValueError(f"unsupported scheme: {scheme}")
    nonzero_force = "bec" in properties
    cases = [("zero", 1, 0.0, zero_force, zero_stress)]
    for axis, direction in AXES.items():
        if scheme in ("central", "backward"):
            cases.append((f"{axis}_minus", direction, -field, nonzero_force, False))
        if scheme in ("central", "forward"):
            cases.append((f"{axis}_plus", direction, field, nonzero_force, False))
    return cases


def write_case(
    template: Path, destination: Path, suffix: str, direction: int, amplitude: float,
    cal_force: bool, cal_stress: bool, overwrite: bool,
    extra_settings: dict[str, object] | None = None,
) -> None:
    if destination.exists():
        if not overwrite:
            raise FileExistsError(f"refusing to replace existing case: {destination}")
        shutil.rmtree(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for name in REQUIRED_FILES:
        shutil.copy2(template / name, destination / name)
    text = (destination / "INPUT").read_text()
    settings: dict[str, object] = {
        "suffix": suffix,
        "calculation": "scf",
        "cal_force": int(cal_force),
        "cal_stress": int(cal_stress),
        "finite_field": 1,
        "finite_field_dir": direction,
        "finite_field_amp": format(amplitude, ".16g"),
    }
    if extra_settings:
        settings.update(extra_settings)
    text = remove_keyword(text, "finite_field_nberrycyc")
    for keyword, value in settings.items():
        text = set_keyword(text, keyword, value)
    (destination / "INPUT").write_text(text)


def shared_link_directory(output: Path, link_dir: Path | None) -> Path:
    if link_dir is None:
        return output / "ao-links"
    if link_dir.is_absolute():
        return link_dir
    return output / link_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template", type=Path, help="directory containing INPUT, STRU, and KPT")
    parser.add_argument("output", type=Path, help="new response-case directory")
    parser.add_argument("--field", type=float, required=True, help="positive finite_field_amp magnitude")
    parser.add_argument(
        "--properties", type=parse_properties, default=parse_properties("bec,polarizability"),
        help="comma-separated: bec,polarizability (default: both)",
    )
    parser.add_argument(
        "--scheme", choices=SCHEMES, default="central",
        help="finite-difference stencil: central (+/-E), forward (+E), or backward (-E)",
    )
    parser.add_argument(
        "--reuse-zero-charge", action=argparse.BooleanOptionalAction, default=True,
        help="read the converged zero-field charge density as the initial guess for field cases",
    )
    parser.add_argument(
        "--link-dir", type=Path,
        help="shared LCAO AO-link cache directory, relative to OUTPUT or absolute (default: OUTPUT/ao-links)",
    )
    parser.add_argument("--zero-force", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--zero-stress", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--suffix-prefix", default="finite-field-response")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.field <= 0.0:
        parser.error("--field must be positive")
    missing = [name for name in REQUIRED_FILES if not (args.template / name).is_file()]
    if missing:
        parser.error(f"template is missing: {', '.join(missing)}")
    if args.scheme != "central" and "bec" in args.properties and not args.zero_force:
        parser.error("one-sided BEC requires zero-field forces (--zero-force)")

    template_text = (args.template / "INPUT").read_text()
    is_lcao = get_keyword(template_text, "basis_type", "pw").lower() == "lcao"
    link_root = shared_link_directory(args.output, args.link_dir) if is_lcao else None
    cases = build_cases(
        args.scheme, args.field, args.properties, args.zero_force, args.zero_stress
    )
    records = []
    for name, direction, amplitude, cal_force, cal_stress in cases:
        case_dir = args.output / name
        extra_settings: dict[str, object] = {}
        if args.reuse_zero_charge:
            if name == "zero":
                extra_settings["out_chg"] = "0 3"
            else:
                extra_settings.update(
                    {"init_chg": "file", "read_file_dir": "auto", "out_chg": "-1"}
                )
        if link_root is not None:
            link_value = os.path.relpath(link_root.resolve(), case_dir.resolve())
            extra_settings["finite_field_lcao_link_dir"] = link_value
        suffix = f"{args.suffix_prefix}-{name}"
        write_case(
            args.template, case_dir, suffix, direction, amplitude,
            cal_force, cal_stress, args.overwrite, extra_settings,
        )
        records.append(
            {
                "name": name,
                "suffix": suffix,
                "direction": direction,
                "amplitude": amplitude,
                "cal_force": cal_force,
                "cal_stress": cal_stress,
            }
        )
    workflow = {
        "scheme": args.scheme,
        "field_magnitude": args.field,
        "properties": sorted(args.properties),
        "reuse_zero_charge": args.reuse_zero_charge,
        "suffix_prefix": args.suffix_prefix,
        "link_directory": str(link_root) if link_root is not None else None,
        "cases": records,
    }
    (args.output / "workflow.json").write_text(json.dumps(workflow, indent=2) + "\n")
    print(f"prepared {len(cases)} {args.scheme} cases below {args.output}")
    print(
        f"properties: {','.join(sorted(args.properties))}; "
        f"field magnitude: {args.field:.16g}; "
        f"reuse zero charge: {args.reuse_zero_charge}"
    )
    if link_root is not None:
        print(f"shared AO-link cache: {link_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
