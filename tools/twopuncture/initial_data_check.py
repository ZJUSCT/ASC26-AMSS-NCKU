#!/usr/bin/env python3
"""Standard-library initial-data runner: native TwoPunctureABE only, no shell/evolution."""
import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

INPUT = "TwoPunctureinput.par"
NUMBER = r"[+-]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?|inf(?:inity)?|nan)"
NEWTON = re.compile(r"Newton:\s*it=(\d+)\s*\|F\|=\s*(" + NUMBER + r")", re.I)
ADM = re.compile(r"ADM mass error:\s*M_p_err=(" + NUMBER + r"),\s*M_m_err=(" + NUMBER + r")", re.I)
NONFINITE = re.compile(r"(?<![\w.])[+-]?(?:nan|inf(?:inity)?)(?![\w.])", re.I)
REQUIRED = set("mp mm b Mp Mm admtol Newtontol nA nB nphi Newtonmaxit".split())
REQUIRED.update(p + a for p in ("P_plus", "P_minus", "S_plus", "S_minus") for a in "xyz")
HEADER_KEYS = ["bh" + k + str(i) for i in (1, 2) for k in ("mass", "x", "y", "z", "px", "py", "pz", "sx", "sy", "sz")]
SOLVER_SETTINGS = {"TP_preconditioner": {"mini", "relax", "pardiso"},
                   "TP_backend": {"cpu", "cuda"},
                   "TP_spectral_backend": {"cpu", "cuda"}}


def number(token):
    value = float(token.replace("D", "e").replace("d", "e"))
    if not math.isfinite(value):
        raise ValueError("nonfinite number: " + token)
    return value


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def parse_case(path):
    result = {}
    for line in Path(path).read_text().splitlines():
        body = line.split("#", 1)[0].strip()
        if not body:
            continue
        m = re.fullmatch(r"ABE::(\w+)\s*=\s*(\S+)", body)
        if not m or m[1] in result:
            raise ValueError("invalid/duplicate parameter line: " + line)
        if m[1] in SOLVER_SETTINGS:
            value = m[2]
            if len(value) >= 2 and value[0] == value[-1] == '"':
                value = value[1:-1]
            if value not in SOLVER_SETTINGS[m[1]]:
                raise ValueError("invalid solver setting: " + line)
            result[m[1]] = value
        elif m[1].startswith("TP_"):
            raise ValueError("unknown solver setting: " + m[1])
        else:
            result[m[1]] = number(m[2])
    if REQUIRED - result.keys():
        raise ValueError("missing parameters: " + ", ".join(sorted(REQUIRED - result.keys())))
    for key in ("nA", "nB", "nphi", "Newtonmaxit"):
        if result[key] < 1 or result[key] != int(result[key]):
            raise ValueError(key + " must be a positive integer")
    if any(result[k] <= 0 for k in ("b", "Newtontol", "admtol")):
        raise ValueError("b and tolerances must be positive")
    return result


def parse_ansorg(path):
    header, data, shape = {}, [], None
    for line in Path(path).read_text().splitlines():
        body = line.split("#", 1)[0].strip()
        if not body:
            continue
        if shape is None:
            if body.startswith("data "):
                shape = tuple(int(v) for v in body.split()[1:])
                if len(shape) != 3 or min(shape) < 1:
                    raise ValueError("Ansorg data header needs three positive dimensions")
            else:
                fields = body.split("=", 1)
                if len(fields) != 2 or fields[0].strip() in header:
                    raise ValueError("invalid/duplicate Ansorg header")
                header[fields[0].strip()] = number(fields[1].strip())
        else:
            data.extend(number(v) for v in body.split())
    if shape is None or len(data) != math.prod(shape):
        raise ValueError("Ansorg data count does not match dimensions")
    if set(HEADER_KEYS) - header.keys():
        raise ValueError("missing Ansorg puncture metadata")
    return {"shape": shape, "header": header, "values": data}


def parse_punctures(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        body = line.split("#", 1)[0].strip()
        if body:
            rows.append([number(v) for v in body.split()])
    if len(rows) != 8 or any(len(row) != 3 for row in rows):
        raise ValueError("puncture_parameters_new.txt must contain exactly 8 rows of 3 values")
    if rows[0][2] != rows[4][2]:
        raise ValueError("the two total ADM masses disagree")
    return rows


def parse_log(path):
    contents = Path(path).read_text(errors="replace")
    if NONFINITE.search(contents):
        raise ValueError("solver log contains NaN or infinity")
    newton = [{"iteration": int(it), "residual_linf": number(v)} for it, v in NEWTON.findall(contents)]
    adm = [[number(p), number(m)] for p, m in ADM.findall(contents)]
    if not newton:
        raise ValueError("no Newton residual found")
    probes = re.findall(r"^PROBE_RESULT (.+)$", contents, re.M)
    probe = {key: number(v) for key, v in re.findall(r"(\w+)=([^\s]+)", probes[-1])} if probes else None
    # These are solver-emitted selections, not defaults inferred from the
    # executable name or environment. Legacy binaries may emit none of them.
    backends = dict(re.findall(r"\[TwoPunctures\]\s+(preconditioner|spectral_backend|relax_backend)=([^\r\n]+)", contents))
    amg = re.findall(r"^MINIAMG_BACKEND backend=(\S+)", contents, re.M)
    if amg:
        backends["amg_backend"] = amg[-1]
    option_records = re.findall(r"^TP_OPTIONS (.+)$", contents, re.M)
    resolved_solver_options = dict(re.findall(r"(\w+)=([^\s]+)", option_records[-1])) if option_records else {}
    return {"newton_records": newton, "final_residual_linf": probe["residual_inf"] if probe else newton[-1]["residual_linf"],
            "adm_mass_error_records": adm, "last_logged_adm_errors": adm[-1] if adm else None,
            "probe": probe, "observed_backends": backends, "resolved_solver_options": resolved_solver_options,
            "completion_marker": "Initial data is successfully produced" in contents}


def inspect(directory):
    directory = Path(directory).resolve()
    result = {"directory": str(directory), "passed": False, "errors": []}
    try:
        case = parse_case(directory / INPUT)
        log = parse_log(directory / "solver.log")
        ansorg = parse_ansorg(directory / "Ansorg.psid")
        punctures = parse_punctures(directory / "puncture_parameters_new.txt")
        result.update({"case_sha256": digest(directory / INPUT), "parameters": case, "log": log,
                       "ansorg": {"shape": ansorg["shape"], "count": len(ansorg["values"]), "finite": True, "sha256": digest(directory / "Ansorg.psid")},
                       "punctures": {"rows": punctures, "finite": True, "sha256": digest(directory / "puncture_parameters_new.txt")}})
        if ansorg["shape"] != tuple(int(case[k]) for k in ("nA", "nB", "nphi")):
            result["errors"].append("Ansorg dimensions differ from requested grid")
        if not log["completion_marker"]:
            result["errors"].append("solver completion marker missing")
        resolved = log["resolved_solver_options"]
        if resolved and (resolved.get("check_only") != "0"
                         or resolved.get("preconditioner") not in SOLVER_SETTINGS["TP_preconditioner"]
                         or resolved.get("backend") not in SOLVER_SETTINGS["TP_backend"]
                         or resolved.get("spectral_backend") not in SOLVER_SETTINGS["TP_spectral_backend"]):
            result["errors"].append("TP_OPTIONS does not report valid settings for an actual solve")
        if not 0 <= log["final_residual_linf"] <= case["Newtontol"]:
            result["errors"].append("final Newton residual exceeds requested tolerance")
        probe = log["probe"]
        if probe and (probe.get("finite") != 1 or probe.get("pass") != 1 or probe.get("Newton_tol") != case["Newtontol"] or probe.get("adm_tol") != case["admtol"]):
            result["errors"].append("PROBE_RESULT reports failure or differing tolerances")
        if case["mp"] < 0 or case["mm"] < 0:
            saved_masses = [punctures[0][1], punctures[4][1]]
            masses = [probe["Mp"], probe["Mm"]] if probe else saved_masses
            errors = [abs(v - case[k]) for v, k in zip(masses, ("Mp", "Mm"))]
            # Legacy Save() uses 10 significant decimal digits; 17-digit
            # diagnostic builds are checked directly without rounding slack.
            bounds = [0.0 if probe or v == 0 else 0.5 * 10 ** (math.floor(math.log10(abs(v))) - 9) for v in masses]
            if probe:
                for saved, actual in zip(saved_masses, masses):
                    rounding = 0.0 if saved == 0 else 0.5 * 10 ** (math.floor(math.log10(abs(saved))) - 9)
                    if abs(saved - actual) > rounding + 2e-16 * abs(actual):
                        result["errors"].append("saved ADM mass disagrees with high-precision diagnostic")
            result["final_adm_target_check"] = {"absolute_errors": errors, "tolerance": case["admtol"], "serialization_rounding_bounds": bounds}
            logged = log["last_logged_adm_errors"]
            if not logged or any(e < 0 or e > case["admtol"] for e in logged):
                result["errors"].append("missing or excessive final logged ADM error")
            if any(e > case["admtol"] + b for e, b in zip(errors, bounds)):
                result["errors"].append("final saved ADM mass exceeds requested target tolerance")
            if probe and any(probe.get(k, math.inf) > case["admtol"] for k in ("Mp_error", "Mm_error")):
                result["errors"].append("PROBE_RESULT final ADM error exceeds tolerance")
        oracle_path = directory / "oracle.json"
        if oracle_path.exists():
            oracle = json.loads(oracle_path.read_text())
            result["independent_oracle"] = oracle
            residual = number(str(oracle.get("max_abs_scaled_residual", "nan")))
            if not oracle.get("passed") or not oracle.get("finite") or not 0 <= residual <= case["Newtontol"]:
                result["errors"].append("independent original-operator oracle failed")
    except (OSError, ValueError, KeyError, OverflowError) as exc:
        result["errors"].append(str(exc))
    result["passed"] = not result["errors"]
    return result


def check_native(path):
    path = Path(path).resolve(strict=True)
    if not re.fullmatch(r"TwoPunctureABE(?:[._-][\w.-]+)?", path.name, re.I):
        raise ValueError("executable basename must be TwoPunctureABE or TwoPunctureABE.<variant>")
    with path.open("rb") as source:
        magic = source.read(4)
    if magic != b"\x7fELF" and magic[:2] != b"MZ":
        raise ValueError("only native ELF/PE binaries allowed; shell scripts forbidden")
    return path


def execute_native(exe, directory, environment, timeout, solver_args=None):
    start = time.perf_counter()
    timed_out = False
    with (Path(directory) / "solver.log").open("wb") as output:
        process = subprocess.Popen([str(exe), *(solver_args or [])], cwd=directory, env=environment, stdin=subprocess.DEVNULL,
                                   stdout=output, stderr=subprocess.STDOUT, shell=False, start_new_session=(os.name == "posix"))
        try:
            returncode = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            if os.name == "posix":
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                process.kill()
            returncode = process.wait()
    return {"wall_seconds": time.perf_counter() - start, "returncode": returncode,
            "timed_out": timed_out, "pid": process.pid}


def run(args):
    exe = check_native(args.exe)
    case = Path(args.case).resolve(strict=True)
    parse_case(case)
    directory = Path(args.output).resolve()
    solver_args = getattr(args, "solver_arg", []) or []
    if not isinstance(solver_args, (list, tuple)) or any(not isinstance(value, str) or not value or '\0' in value for value in solver_args):
        raise ValueError("--solver-arg requires a nonempty native argument without NUL")
    solver_args = list(solver_args)
    environment = os.environ.copy()
    clean_solver_environment = getattr(args, "clean_solver_environment", False)
    cleared_keys = sorted(key for key in environment if clean_solver_environment and key.startswith("AMSS_TP_"))
    for key in cleared_keys:
        del environment[key]
    for item in args.env:
        key, sep, value = item.partition("=")
        if not sep or not re.fullmatch(r"[A-Za-z_]\w*", key):
            raise ValueError("--env requires NAME=VALUE")
        environment[key] = value
    if args.threads:
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            environment[key] = str(args.threads)
    directory.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(case, directory / INPUT)
    result = {"kind": "initial_data_run", "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "executable": str(exe), "executable_sha256": digest(exe), "command": [str(exe), *solver_args], "solver_arguments": solver_args, "timeout_seconds": args.timeout,
              "clean_solver_environment": clean_solver_environment, "cleared_inherited_solver_keys": cleared_keys,
              "recorded_environment": {k: v for k, v in environment.items() if k.startswith(("AMSS_TP_", "TP_", "OMP_", "MKL_", "HYPRE_", "CUDA_", "CUBLAS_", "CUSPARSE_", "NVIDIA_")) or k in ("OPENBLAS_NUM_THREADS", "LD_LIBRARY_PATH")},
              "host": os.uname().nodename if hasattr(os, "uname") else os.environ.get("COMPUTERNAME"),
              "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None}
    try:
        if solver_args:
            result.update(execute_native(exe, directory, environment, args.timeout, solver_args))
        else:
            result.update(execute_native(exe, directory, environment, args.timeout))
    except OSError as exc:
        result.update({"returncode": None, "timed_out": False, "launch_error": str(exc)})
    result["validation"] = inspect(directory)
    result["observed_backends"] = result["validation"].get("log", {}).get("observed_backends", {})
    result["resolved_solver_options"] = result["validation"].get("log", {}).get("resolved_solver_options", {})
    result["passed"] = result.get("returncode") == 0 and not result["timed_out"] and result["validation"]["passed"]
    if getattr(args, "oracle_required", False):
        # Persist pending validation before the independent verifier starts.
        result["solver_passed"] = result["passed"]
        result["oracle_required"] = True
        result["oracle_status"] = "pending" if result["passed"] else "not_run"
        result["passed"] = False
    write_json(directory / "run.json", result)
    return result


def norm_metrics(reference, candidate, atol, rtol):
    if len(reference) != len(candidate) or not reference or not all(math.isfinite(v) for v in reference + candidate):
        raise ValueError("comparison requires equal nonempty finite arrays")
    delta = [abs(a - b) for a, b in zip(reference, candidate)]
    l2, ref2, linf, refinf = math.hypot(*delta), math.hypot(*reference), max(delta), max(abs(v) for v in reference)
    failed = [i for i, (a, d) in enumerate(zip(reference, delta)) if d > atol + rtol * abs(a)]
    return {"count": len(reference), "absolute_l2": l2, "absolute_rms": l2 / math.sqrt(len(reference)), "absolute_linf": linf,
            "relative_l2": l2 / ref2 if ref2 else (0.0 if l2 == 0 else None), "relative_linf": linf / refinf if refinf else (0.0 if linf == 0 else None),
            "reference_l2": ref2, "reference_linf": refinf, "worst_absolute_index": delta.index(linf),
            "failed_point_count": len(failed), "first_failed_indices": failed[:10], "atol": atol, "rtol": rtol, "passed": not failed}


def compare(args):
    reference, candidate = Path(args.reference).resolve(), Path(args.candidate).resolve()
    result = {"kind": "initial_data_comparison", "reference": str(reference), "candidate": str(candidate), "passed": False, "errors": []}
    checks = [inspect(reference), inspect(candidate)]
    result["validation"] = dict(zip(("reference", "candidate"), checks))
    if getattr(args, "require_oracle", False):
        for label, checked in zip(("reference", "candidate"), checks):
            if not checked.get("independent_oracle", {}).get("passed"):
                result["errors"].append(label + " independent oracle result is missing or failed")
        if result["errors"]:
            return result
    if not all(c["passed"] for c in checks):
        result["errors"].append("reference or candidate failed independent validation")
        return result
    if checks[0]["case_sha256"] != checks[1]["case_sha256"]:
        result["errors"].append("input SHA-256 differs: A/B comparison requires identical input")
        return result
    a, b = parse_ansorg(reference / "Ansorg.psid"), parse_ansorg(candidate / "Ansorg.psid")
    result["spectral_values"] = norm_metrics(a["values"], b["values"], args.atol, args.rtol)
    result["puncture_parameters"] = norm_metrics(sum(parse_punctures(reference / "puncture_parameters_new.txt"), []), sum(parse_punctures(candidate / "puncture_parameters_new.txt"), []), args.puncture_atol, args.puncture_rtol)
    result["ansorg_header"] = norm_metrics([a["header"][k] for k in HEADER_KEYS], [b["header"][k] for k in HEADER_KEYS], args.header_atol, args.header_rtol)
    for key in ("spectral_values", "puncture_parameters", "ansorg_header"):
        if not result[key]["passed"]:
            result["errors"].append(key + " exceeds specified pointwise tolerances")
    times = []
    for label, directory, check in zip(("reference", "candidate"), (reference, candidate), checks):
        try:
            report = directory / "run.json"
            full_report = report.exists()
            if not full_report:
                report = directory / "timing.json"
            recorded = json.loads(report.read_text())
            if (full_report and not recorded.get("passed")) or recorded.get("returncode") != 0 or recorded.get("timed_out"):
                result["errors"].append(label + " run failed or timed out")
            saved = recorded.get("validation", {})
            if full_report and (any(saved.get(k, {}).get("sha256") != check[k]["sha256"] for k in ("ansorg", "punctures")) or saved.get("case_sha256") != check["case_sha256"]):
                result["errors"].append(label + " run report hashes do not match current files")
            elapsed = recorded.get("wall_seconds", recorded.get("elapsed_seconds"))
            if not isinstance(elapsed, (float, int)) or not math.isfinite(elapsed) or elapsed <= 0:
                raise ValueError("invalid wall time")
            times.append(elapsed)
        except (OSError, ValueError) as exc:
            result["errors"].append(label + " timing report unavailable: " + str(exc))
    if len(times) == 2:
        result["timing"] = {"reference_wall_seconds": times[0], "candidate_wall_seconds": times[1], "speedup": times[0] / times[1], "time_reduction_percent": 100 * (1 - times[1] / times[0])}
    result["passed"] = not result["errors"]
    return result


def write_json(path, result):
    Path(path).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def nonnegative(token):
    value = number(token)
    if value < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return value


def positive(token):
    value = nonnegative(token)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    p = commands.add_parser("run", help="run only an explicit native TwoPunctureABE binary")
    p.add_argument("--exe", required=True)
    p.add_argument("--case", required=True)
    p.add_argument("--output", required=True, help="new directory; must not exist")
    p.add_argument("--timeout", type=positive, default=3600)
    p.add_argument("--threads", type=int)
    p.add_argument("--env", action="append", default=[], metavar="NAME=VALUE")
    p.add_argument("--solver-arg", action="append", default=[], metavar="ARG",
                   help="repeat to forward native arguments; use --solver-arg=--backend=cuda for flags")
    p = commands.add_parser("inspect", help="validate an existing initial-data run")
    p.add_argument("directory")
    p.add_argument("--json")
    p = commands.add_parser("compare", help="validate and compare runs with identical input")
    p.add_argument("reference")
    p.add_argument("candidate")
    p.add_argument("--json")
    p.add_argument("--atol", type=nonnegative, default=1e-10)
    p.add_argument("--require-oracle", action="store_true",
                   help="require successful independent original-operator validation for both runs")
    p.add_argument("--rtol", type=nonnegative, default=1e-8)
    p.add_argument("--puncture-atol", type=nonnegative, default=1e-9)
    p.add_argument("--puncture-rtol", type=nonnegative, default=1e-8)
    p.add_argument("--header-atol", type=nonnegative, default=1e-10)
    p.add_argument("--header-rtol", type=nonnegative, default=2e-6, help="legacy Ansorg headers have only six significant digits")
    args = parser.parse_args()
    try:
        if getattr(args, "threads", None) is not None and args.threads <= 0:
            raise ValueError("--threads must be positive")
        result = run(args) if args.action == "run" else inspect(args.directory) if args.action == "inspect" else compare(args)
    except (OSError, ValueError, KeyError) as exc:
        result = {"passed": False, "errors": [str(exc)]}
    if getattr(args, "json", None):
        write_json(args.json, result)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
