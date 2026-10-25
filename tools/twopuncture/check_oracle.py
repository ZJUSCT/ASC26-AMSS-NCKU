"""Exercise the independent verifier with an analytic Brill-Lindquist solution.

Usage: python check_oracle.py path/to/residual_oracle
Only evaluates initial-data residuals. No initial-data solve or evolution runs.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    executable = str(Path(sys.argv[1]).resolve())
    params = {
        "mp": -1, "mm": -1, "b": 3,
        "P_plusx": 0, "P_plusy": 0, "P_plusz": 0,
        "P_minusx": 0, "P_minusy": 0, "P_minusz": 0,
        "S_plusx": 0, "S_plusy": 0, "S_plusz": 0,
        "S_minusx": 0, "S_minusy": 0, "S_minusz": 0,
        "Mp": 0.5 + 0.25 / 12, "Mm": 0.5 + 0.25 / 12,
        "admtol": 1e-8, "Newtontol": 5e-12,
        "nA": 6, "nB": 6, "nphi": 4, "Newtonmaxit": 50,
    }
    results = []
    with tempfile.TemporaryDirectory(prefix="twopuncture_oracle_") as directory:
        folder = Path(directory)
        case = folder / "TwoPunctureinput.par"
        field = folder / "Ansorg.psid"

        def run(name, values, expected_status, current=params):
            case.write_text("\n".join(f"ABE::{k} = {v:.17g}" for k, v in current.items()) + "\n")
            field.write_text("bhmass1 = 0.5\nbhmass2 = 0.5\ndata 6 6 4\n" +
                             "\n".join(str(v) for v in values) + "\n")
            proc = subprocess.run([executable, str(case), str(field)], text=True,
                                  capture_output=True, timeout=30)
            data = json.loads(proc.stdout)
            if proc.returncode != expected_status:
                raise AssertionError((name, proc.returncode, expected_status, data, proc.stderr))
            if expected_status == 0:
                assert data["passed"] and data["finite"]
                assert data["max_abs_scaled_residual"] == 0.0
                assert data["mass_error_plus"] == 0.0 and data["mass_error_minus"] == 0.0
            else:
                assert not data["passed"]
            results.append({"case": name, "exit_code": proc.returncode, "passed": True})

        zero = [0.0] * 144
        run("analytic_zero_momentum", zero, 0)
        perturbed = zero.copy()
        perturbed[17] = 1e-4
        run("perturbed_field_rejected", perturbed, 1)
        nonfinite = zero.copy()
        nonfinite[17] = "nan"
        run("nonfinite_field_rejected", nonfinite, 2)
        run("truncated_field_rejected", zero[:-1], 2)
        wrong_target = dict(params, Mp=0.7)
        run("wrong_mass_target_rejected", zero, 1, wrong_target)
    print(json.dumps({"passed": True, "checks": results}))


if __name__ == "__main__":
    main()
