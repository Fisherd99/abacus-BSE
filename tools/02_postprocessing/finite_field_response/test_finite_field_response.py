#!/usr/bin/env python3
"""Lightweight unit tests for the finite-field response tools."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


prepare = load_module("prepare_cases", HERE / "prepare_cases.py")
analyze = load_module("analyze_response", HERE / "analyze_response.py")
stage = load_module("stage_zero_charge", HERE / "stage_zero_charge.py")


def write_fake_log(case: Path, polarization: list[float], forces: list[list[float]]) -> None:
    out = case / "OUT.fake"
    out.mkdir(parents=True, exist_ok=True)
    lines = [
        "#SCF IS CONVERGED#",
        " Finite-field LCAO polarization_e_per_bohr2:",
        "   electronic=0 0 0",
        "   total=" + " ".join(f"{value:.16g}" for value in polarization),
        "   E_finite_field=0 Ry",
        "TOTAL-FORCE (eV/Angstrom)",
    ]
    lines.extend(
        f"C {force[0]:.16g} {force[1]:.16g} {force[2]:.16g}" for force in forces
    )
    lines.append("total 2.5 1 2.5 100.00")
    lines.append("total 128.0")
    (out / "running_scf.log").write_text("\n".join(lines) + "\n")


class FiniteFieldResponseTest(unittest.TestCase):
    def test_set_keyword_replaces_or_appends(self):
        text = "INPUT_PARAMETERS\ncal_force 0\n"
        self.assertIn("cal_force 1", prepare.set_keyword(text, "cal_force", 1))
        self.assertIn("finite_field_amp", prepare.set_keyword(text, "finite_field_amp", 0.0005))
        self.assertEqual(
            prepare.set_keyword("out_chg -1\n", "out_chg", "0 3"), "out_chg 0 3\n"
        )

    def test_write_case_strips_legacy_berry_cycles(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            template = root / "template"
            template.mkdir()
            (template / "INPUT").write_text(
                "INPUT_PARAMETERS\nfinite_field_nberrycyc 2\nfinite_field_amp 0.0\n"
            )
            (template / "STRU").write_text("")
            (template / "KPT").write_text("")
            case = root / "zero"
            prepare.write_case(template, case, "p-zero", 1, 0.0, True, False, False)
            text = (case / "INPUT").read_text()
            self.assertNotIn("finite_field_nberrycyc", text)
            self.assertEqual(prepare.get_keyword(text, "finite_field_amp"), "0")

    def test_build_cases_supports_three_schemes(self):
        central = prepare.build_cases("central", 0.5, {"bec"}, True, True)
        self.assertEqual(len(central), 7)
        forward = prepare.build_cases("forward", 0.5, {"bec"}, True, False)
        self.assertEqual([case[0] for case in forward], ["zero", "x_plus", "y_plus", "z_plus"])
        backward = prepare.build_cases("backward", 0.5, {"polarizability"}, True, False)
        self.assertEqual([case[0] for case in backward], ["zero", "x_minus", "y_minus", "z_minus"])
        self.assertFalse(backward[1][3])
        self.assertTrue(forward[1][3])

    def test_write_case_reuse_and_link_settings(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            template = root / "template"
            template.mkdir()
            (template / "INPUT").write_text(
                "INPUT_PARAMETERS\nbasis_type lcao\nsuffix old\nout_chg -1\n"
            )
            (template / "STRU").write_text("")
            (template / "KPT").write_text("")
            zero = root / "run" / "zero"
            prepare.write_case(
                template, zero, "p-zero", 1, 0.0, True, True, False,
                {"out_chg": "0 3", "finite_field_lcao_link_dir": "../ao-links"},
            )
            zero_text = (zero / "INPUT").read_text()
            self.assertIn("out_chg 0 3", zero_text)
            self.assertIn("finite_field_lcao_link_dir ../ao-links", zero_text)
            field = root / "run" / "x_plus"
            prepare.write_case(
                template, field, "p-x_plus", 1, 0.5, True, False, False,
                {"init_chg": "file", "read_file_dir": "auto", "out_chg": "-1"},
            )
            field_text = (field / "INPUT").read_text()
            self.assertEqual(prepare.get_keyword(field_text, "init_chg"), "file")
            self.assertEqual(prepare.get_keyword(field_text, "read_file_dir"), "auto")
            self.assertEqual(prepare.get_keyword(field_text, "out_chg"), "-1")

    def test_stage_zero_charge(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            workflow = {
                "scheme": "forward",
                "reuse_zero_charge": True,
                "cases": [
                    {"name": "zero", "suffix": "p-zero"},
                    {"name": "x_plus", "suffix": "p-x_plus"},
                ],
            }
            (root / "workflow.json").write_text(json.dumps(workflow))
            (root / "zero").mkdir()
            (root / "zero" / "INPUT").write_text("suffix p-zero\n")
            zero_out = root / "zero" / "OUT.p-zero"
            zero_out.mkdir()
            source = zero_out / "p-zero-CHARGE-DENSITY.restart"
            source.write_text("rho")
            (root / "x_plus").mkdir()
            (root / "x_plus" / "INPUT").write_text(
                "suffix p-x_plus\nread_file_dir auto\n"
            )
            staged = stage.stage_zero_charge(root)
            self.assertEqual(len(staged), 1)
            destination = root / "x_plus" / "OUT.p-x_plus" / "p-x_plus-CHARGE-DENSITY.restart"
            self.assertEqual(destination.read_text(), "rho")
            source.unlink()
            with self.assertRaises(RuntimeError):
                stage.stage_zero_charge(root)

    def test_infer_field_checks_scheme_signs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for axis, direction in prepare.AXES.items():
                for sign, amplitude in (("minus", -0.0005), ("plus", 0.0005)):
                    case = root / f"{axis}_{sign}"
                    case.mkdir()
                    case.joinpath("INPUT").write_text(
                        f"INPUT_PARAMETERS\nfinite_field_dir {direction}\nfinite_field_amp {amplitude}\n"
                    )
            self.assertEqual(analyze.infer_field(root, "central"), 0.0005)
            (root / "x_minus" / "INPUT").write_text(
                "INPUT_PARAMETERS\nfinite_field_dir 1\nfinite_field_amp 0.0005\n"
            )
            with self.assertRaises(RuntimeError):
                analyze.infer_field(root, "central")

    def test_resolve_scheme_and_difference_points(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            workflow = {"scheme": "backward"}
            (root / "workflow.json").write_text(json.dumps(workflow))
            self.assertEqual(analyze.resolve_scheme(root, "auto"), "backward")
            self.assertEqual(analyze.resolve_scheme(root, "forward"), "forward")
        self.assertEqual(analyze.difference_points("central", "x"), ("x_plus", "x_minus", 2.0))
        self.assertEqual(analyze.difference_points("forward", "y"), ("y_plus", "zero", 1.0))
        self.assertEqual(analyze.difference_points("backward", "z"), ("zero", "z_minus", 1.0))

    def test_analyze_forward_scheme(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            points = {
                "zero": [0.0, 0.0, 0.0],
                "x_plus": [1.0, 0.0, 0.0],
                "y_plus": [0.0, 1.0, 0.0],
                "z_plus": [0.0, 0.0, 1.0],
            }
            directions = {"x_plus": 1, "y_plus": 2, "z_plus": 3}
            for point, polarization in points.items():
                case = root / point
                case.mkdir()
                amplitude = 0.0 if point == "zero" else 0.5
                direction = directions.get(point, 1)
                (case / "INPUT").write_text(
                    f"finite_field_dir {direction}\nfinite_field_amp {amplitude}\n"
                )
                force = [0.0, 0.0, 0.0]
                if point != "zero":
                    force = [amplitude, 0.0, 0.0]
                write_fake_log(case, polarization, [force])
            output = root / "response.json"
            with mock.patch.object(
                sys, "argv",
                ["analyze_response.py", str(root), "--scheme", "forward", "--output", str(output)],
            ):
                self.assertEqual(analyze.main(), 0)
            report = json.loads(output.read_text())
            self.assertEqual(report["scheme"], "forward")
            self.assertEqual(report["included_cases"], ["zero", "x_plus", "y_plus", "z_plus"])
            expected_alpha = analyze.POLARIZABILITY_CONVERSION / 0.5
            self.assertAlmostEqual(report["polarizability_tensor"][0][0], expected_alpha)
            expected_bec = 0.5 / (0.5 * analyze.FORCE_CONVERSION)
            self.assertAlmostEqual(
                report["born_effective_charges_grouped_order"][0][0][0], expected_bec
            )
            self.assertAlmostEqual(report["total_wall_seconds"], 4 * 2.5)

    def test_atom_map(self):
        self.assertEqual(analyze.apply_atom_map(["a", "b", "c"], [2, 0, 1]), ["b", "c", "a"])
        with self.assertRaises(RuntimeError):
            analyze.apply_atom_map(["a", "b"], [0, 0])


if __name__ == "__main__":
    unittest.main()
