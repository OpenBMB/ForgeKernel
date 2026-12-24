"""Controller-owned evidence. A tool's stdout is never parsed as an evaluation."""

from __future__ import annotations

import json
import re
import statistics
import subprocess

from .manager import CONTRACT, ENVIRONMENT, load_plan
from .shared import artifact, digest, fields, number, read, require, sha, write

PROBLEM = "eval/leaderboard/problem.json"
ORDER = ["ref", "kernel", "kernel", "ref"]


def submission(op, job, commit, mode):
    """Pin identifiers before detaching the runner, including its exact git tree."""
    folder = op.parent.parent
    name = load_plan(folder)["capabilities"]["kernel_file"]
    kernel = subprocess.run(["git", "-C", str(op), "show", f"{commit}:{name}"], capture_output=True)
    return dict(
        run_id=read(folder / "run.json")["id"],
        operator=op.name,
        job_id=job,
        mode=mode,
        commit=commit,
        comparison_key=comparison_key(folder),
        kernel_sha256=sha(kernel.stdout) if kernel.returncode == 0 else None,
    )


def submission_file(op, job):
    from forgekernel.submit.jobs import job_dir

    return job_dir(op, job) / "hardware-submission.json"


def check_submission(op, job, request):
    path = submission_file(op, job)
    require(path.is_file(), "missing hardware submission")
    identity = request["identity"]
    actual = dict(
        run_id=identity["run_id"],
        operator=identity["operator"],
        job_id=identity["job_id"],
        mode=request["mode"],
        commit=request["commit"],
        comparison_key=request["comparison_key"],
        kernel_sha256=request["kernel_sha256"],
    )
    require(read(path) == actual, "job differs from submission")


def contract(tree):
    problem = read(tree / PROBLEM)
    shapes = [g["workload"] for g in problem.get("group", [])] or [problem["workload"]]
    inputs = {
        g["path"]: sha(artifact((tree / PROBLEM).parent, g["path"]).read_bytes())
        for w in shapes
        for g in w["input_groups"]
        if g["kind"] == "file"
    }
    keys = [[w["uuid"], g["name"]] for w in shapes for g in w["input_groups"]]
    require(keys and len(set(map(tuple, keys))) == len(keys), "duplicate or missing input group")
    return dict(
        keys=keys,
        outputs=list(problem["definition"]["outputs"]),
        workloads_sha256=digest([shapes, inputs]),
        precision_sha256=digest(problem["tolerance"]),
        problem_sha256=sha((tree / PROBLEM).read_bytes()),
        reference_sha256=sha((tree / "ref_bin/ref_payload.bin").read_bytes()),
    )


def harness_digest(tree):
    paths = [tree / "gpu_entry.sh", *sorted((tree / "eval").glob("*.py"))]
    if (tree / "sealref.py").exists():
        paths.append(tree / "sealref.py")
    return digest([[str(p.relative_to(tree)), sha(p.read_bytes())] for p in paths])


def freeze_contract(run, card, reference):
    data = dict(
        schema_version=1,
        snapshot=run.record()["snapshot_sha256"],
        plan_sha256=digest(load_plan(run.dir)),
        **contract(card),
        harness={tree.name: harness_digest(tree) for tree in (card, reference)},
    )
    require(contract(reference) == contract(card), "reference and candidate contracts differ")
    path = run.dir / CONTRACT
    expected = digest(data)
    recorded = run.record().get("contract_sha256")
    require(recorded is None or recorded == expected, "evaluation contract digest changed")
    if path.exists():
        require(data == read(path), "frozen evaluation contract changed")
    else:
        write(path, data)
    # A crash can leave the contract committed before the run record.
    if recorded is None:
        run.update(contract_sha256=expected)


def checked_contract(folder, tree, operator):
    value = read(folder / CONTRACT)
    require(
        digest(value) == read(folder / "run.json").get("contract_sha256")
        and value["harness"][operator] == harness_digest(tree)
        and all(value[k] == v for k, v in contract(tree).items()),
        "evaluation contract mismatch",
    )
    return value


def comparison_key(folder):
    environment = read(folder / ENVIRONMENT)["fingerprint"]
    require(
        digest(environment) == read(folder / "run.json")["environment_sha256"],
        "environment changed",
    )
    return digest(
        [
            digest(load_plan(folder)),
            environment,
            digest(read(folder / CONTRACT)) if (folder / CONTRACT).exists() else None,
        ]
    )


def paired_performance(keys, rows):
    """Reconstruct the two gates at full precision from verified mirrored windows."""
    require(isinstance(rows, list) and len(rows) == len(keys) > 0, "incomplete workload coverage")
    want = {tuple(k) for k in keys}
    groups = {}
    for row in rows:
        fields(row, "shape group passed order device_ms e2e_ms host_enqueue_ms")
        key = row["shape"], row["group"]
        require(
            key in want and row["passed"] is True and row["order"] == ORDER,
            "wrong, duplicated or unpaired workload",
        )
        want.remove(key)
        for name in ("device_ms", "e2e_ms", "host_enqueue_ms"):
            values = row[name]
            require(
                isinstance(values, list)
                and len(values) == 4
                and all(number(v, positive=name != "host_enqueue_ms") and v >= 0 for v in values),
                f"invalid {name}",
            )
        a, b, c, d = row["device_ms"]
        e = row["e2e_ms"]
        h = row["host_enqueue_ms"]
        groups.setdefault(key[0], []).append(
            dict(
                name=key[1],
                device_median_ms=(b + c) / 2,
                ref_device_ms=(a + d) / 2,
                bwd_median_ms=e[1],
                ref_median_ms=e[0],
                host_enqueue_ms=h[1],
                ref_host_enqueue_ms=h[0],
            )
        )
    require(not want, "missing workloads")

    def ratios(r):
        r["host_bound_ratio"] = r["host_enqueue_ms"] / r["device_median_ms"]
        r["ref_host_bound_ratio"] = r["ref_host_enqueue_ms"] / r["ref_device_ms"]
        r["vs_ref"] = r["ref_median_ms"] / r["bwd_median_ms"]
        r["vs_ref_device"] = r["ref_device_ms"] / r["device_median_ms"]
        require(all(number(r[k], True) for k in ("vs_ref", "vs_ref_device")), "invalid ratio")
        return r

    def aggregate(items):
        out = {
            k: statistics.geometric_mean(x[k] for x in items)
            for k in ("device_median_ms", "ref_device_ms", "bwd_median_ms", "ref_median_ms")
        }
        for key in ("host_enqueue_ms", "ref_host_enqueue_ms"):
            values = [x[key] for x in items]
            out[key] = statistics.geometric_mean(values) if min(values) > 0 else 0
        ratios(out)
        for key in ("host_bound_ratio", "ref_host_bound_ratio"):
            out[key] = max(x[key] for x in items)
        return out

    shapes = [
        dict(aggregate([ratios(r) for r in items]), name=name, workloads=items)
        for name, items in groups.items()
    ]
    workloads = shapes if len(shapes) > 1 else shapes[0]["workloads"]
    return dict(
        aggregate(shapes), workloads=workloads, n_workloads=len(workloads), in_job_ref="paired"
    )


def validate_result(request, result, contract_data):
    require(
        type(result["schema_version"]) is int
        and result["schema_version"] == 1
        and result["source"] == "forgekernel.evaluator"
        and result["request_sha256"] == digest(request)
        and type(result["simulated"]) is bool,
        "untrusted evaluation source",
    )
    for key, value in request.items():
        require(digest(result[key]) == digest(value), f"receipt mismatch: {key}")
    if request["mode"] == "calibrate":
        fields(result["calibration"], "match problems tolerance rows")
        cal = result["calibration"]
        inputs = request["calibration_inputs"]
        require(digest(inputs) == request["contract_sha256"], "calibration inputs changed")
        require(
            type(cal["match"]) is bool
            and isinstance(cal["problems"], list)
            and isinstance(cal["rows"], list),
            "invalid calibration",
        )
        if cal["match"]:
            expected = {(s, g, o) for s, g in inputs["keys"] for o in inputs["outputs"]}
            rows = [(r["shape"], r["group"], r["output"]) for r in cal["rows"]]
            require(
                not cal["problems"]
                and len(rows) == len(expected)
                and set(rows) == expected
                and set(cal["tolerance"]) == set(inputs["outputs"])
                and all(number(v) and v >= 0 for v in cal["tolerance"].values())
                and all(number(r["error"]) and r["error"] >= 0 for r in cal["rows"]),
                "incomplete or invalid calibration",
            )
    if request["mode"] in ("ref", "bench", "sealref"):
        require(
            number(result["median_ms"], True) and number(result["device_median_ms"], True),
            "invalid independent reference reading",
        )
        shapes = list(dict.fromkeys(s for s, g in contract_data["keys"]))
        expected = shapes if len(shapes) > 1 else [g for s, g in contract_data["keys"]]
        require([w["name"] for w in result["workloads"]] == expected, "reference workload mismatch")
    if request["mode"] in ("all", "perf", "correctness"):
        passed = result["correctness"]["pass"]
        require(type(passed) is bool, "invalid correctness verdict")
        if passed and request["mode"] != "correctness":
            perf = paired_performance(contract_data["keys"], result["workload_results"])
            result["performance"].update(perf)
        else:
            result["performance"] = None
    return result


def publish(directory, request, data, contract_data):
    evaluation = data.get("evaluation") or {}
    receipt = dict(
        evaluation,
        **request,
        schema_version=1,
        source="forgekernel.evaluator",
        request_sha256=digest(request),
        workload_results=data.get("workload_results", []),
    )
    validate_result(request, receipt, contract_data)
    write(directory / "evaluation.json", receipt)
    for key in ("build", "profile"):
        if data.get(key) is not None:
            write(directory / (key + ".json"), data[key])
    files = {
        p.relative_to(directory).as_posix(): sha(p.read_bytes())
        for p in directory.rglob("*")
        if p.is_file() and p != directory / "runtime.log"
    }
    manifest = dict(identity=request["identity"], files=files)
    write(directory / "manifest.json", manifest)
    return digest(manifest)


def read_receipt(op, job):
    from forgekernel.submit.jobs import STATUS_SUCCEEDED, result_path

    job = str(job)
    require(job.isascii() and job.isdigit(), "invalid job id")
    rec = read(result_path(op, job))
    require(rec.get("status") == STATUS_SUCCEEDED, "hardware job did not complete")
    folder = op.parents[1]
    identifier = rec["hardware"]
    require(re.fullmatch("[a-f0-9]{16}", identifier["attempt_id"]), "invalid attempt ID")
    directory = folder / "hardware/jobs" / op.name / job / identifier["attempt_id"]
    manifest = read(directory / "manifest.json")
    require({"request.json", "evaluation.json"} <= manifest["files"].keys(), "incomplete manifest")
    require(digest(manifest) == identifier["manifest_sha256"], "hardware manifest changed")
    for name, expected in manifest["files"].items():
        require(
            sha(artifact(directory, name).read_bytes()) == expected, "hardware artifact changed"
        )
    req = read(directory / "request.json")
    identity = dict(
        run_id=read(folder / "run.json")["id"],
        operator=op.name,
        job_id=job,
        attempt_id=identifier["attempt_id"],
    )
    require(manifest["identity"] == req["identity"] == identity, "incorrect job identity")
    check_submission(op, job, req)
    require(
        req["simulated"] is read(folder / ENVIRONMENT)["fingerprint"]["simulated"],
        "simulation mismatch",
    )
    require(
        req["plan_sha256"] == digest(load_plan(folder))
        and req["environment_sha256"] == digest(read(folder / ENVIRONMENT)["fingerprint"]),
        "hardware identity changed",
    )
    if req["mode"] != "calibrate":
        require(req["comparison_key"] == comparison_key(folder), "hardware environment changed")
    contract_data = read(folder / CONTRACT) if (folder / CONTRACT).exists() else {}
    if req["mode"] != "calibrate":
        require(
            req["contract_sha256"]
            == digest(contract_data)
            == read(folder / "run.json")["contract_sha256"],
            "contract changed",
        )
    result = validate_result(req, read(directory / "evaluation.json"), contract_data)
    if req["mode"] == "profile":
        require("profile.json" in manifest["files"], "missing profile evidence")
        result["profile"] = read(directory / "profile.json")
    return result


def render_result(receipt):
    """Render only controller-verified fields for legacy parsers."""
    if receipt["mode"].startswith("cmd:python3 .fk_monitor/run.py "):
        from forgekernel.monitor import MARKER

        return MARKER + "\n" + json.dumps(receipt["monitor"], allow_nan=False) + "\n"
    if receipt["simulated"] and receipt["mode"] not in ("profile", "calibrate"):
        # Contract tests may inspect the raw receipt. The loop never gets a score.
        return '=== JSON ===\n{"simulated":true,"performance":null}\n'
    if receipt["mode"] == "profile":
        return json.dumps(receipt["profile"], allow_nan=False)
    fields_to_copy = (
        "correctness",
        "performance",
        "calibration",
        "median_ms",
        "device_median_ms",
        "host_enqueue_ms",
        "workloads",
        "n_workloads",
        "aggregate",
        "device_window_basis",
    )
    public = {k: receipt[k] for k in fields_to_copy if k in receipt}
    return "=== JSON ===\n" + json.dumps(public, allow_nan=False) + "\n"


def archive_profile(op, evaluation_job, profile_job, commit, iteration):
    """Bind the optional profile to its verified evaluation on the same worker."""
    evaluation = read_receipt(op, evaluation_job)
    measured = read_receipt(op, profile_job)
    require(
        evaluation["mode"] == "all"
        and measured["mode"] == "profile"
        and evaluation["correctness"]["pass"] is True
        and not evaluation["simulated"]
        and not measured["simulated"]
        and all(
            evaluation[k] == measured[k] for k in ("kernel_sha256", "commit", "comparison_key")
        ),
        "profile identity mismatch",
    )
    profile = measured["profile"]
    root = op.parents[1] / "hardware"
    key = measured["kernel_sha256"]
    data = dict(
        iteration=iteration,
        commit=commit,
        submitted_commit=measured["commit"],
        kernel_sha256=key,
        comparison_key=measured["comparison_key"],
        evaluation_job_id=str(evaluation_job),
        profile_job_id=str(profile_job),
        scope=profile["scope"],
        tool=profile["tool"],
        metrics=profile["metrics"][:48],
        events=profile["events"][:16],
    )
    write(root / "profiles" / key / f"{profile_job}.json", data)
    write(root / "latest-profile.json", data)


def confirmation_sample(op, job, window, kernel_sha256):
    rec = read_receipt(op, str(job))
    require(
        rec["mode"] == "all"
        and not rec["simulated"]
        and rec["kernel_sha256"] == kernel_sha256
        and rec["correctness"]["pass"] is True,
        "invalid confirmation sample",
    )
    perf = rec["performance"]
    device = window == "device"
    return dict(
        job=str(job),
        ms=perf["device_median_ms" if device else "bwd_median_ms"],
        ref_ms=perf["ref_device_ms" if device else "ref_median_ms"],
        ratio=perf["vs_ref_device" if device else "vs_ref"],
        workloads=perf["workloads"],
    )


def monitor_passed(c, plan):
    monitor = c.get("correctness_monitor") or {}
    return (
        c.get("state") == "confirmed"
        and monitor.get("sha") == c.get("sha")
        and monitor.get("status") in ("ok", "warn")
        and monitor.get("complete") is True
        and monitor.get("profiles") == plan["monitor_profiles"]
        and bool(monitor.get("job"))
        and not monitor.get("alarms")
    )


def revoke_confirmation(op, revision):
    """Revoke only the affected revision, even if appending the alarm later fails."""
    latest = op / "best_confirmation.json"
    if latest.exists() and read(latest).get("sha") == revision:
        latest.unlink(missing_ok=True)


def _monitor_history_matches(op, summary, result):
    from forgekernel.monitor import LEDGER

    # Stop only at the bound job. A later timeout cannot clear an intervening alarm.
    lines = (op / LEDGER).read_text(encoding="utf-8").splitlines()
    for line in reversed(lines):
        row = json.loads(line)
        if row["trigger"] != "finish" or row["sha"] != summary["sha"]:
            continue
        if row["status"] not in ("ok", "warn"):
            return False
        if row["job"] == summary["job"]:
            return row["status"] == summary["status"] and digest(row["result"]) == digest(result)
    return False


def _verified_monitor(op, plan, summary, kernel_hash, expected=None):
    from forgekernel.monitor import classify, job_mode

    try:
        receipt = read_receipt(op, summary["job"])
        result = receipt["monitor"]
        profiles = plan["monitor_profiles"]
        kernel = plan["capabilities"]["kernel_file"]
        rows = result["profiles"]
        return (
            not receipt["simulated"]
            and receipt["mode"] == job_mode(profiles, kernel)
            and receipt["kernel_sha256"] == kernel_hash
            and result["kernel_file"] == kernel
            and result["complete"] is True
            and not result.get("skipped")
            and [row["profile"] for row in rows] == profiles
            and all(row["rc"] == 0 and type(row["card_pass"]) is bool for row in rows)
            and (expected is None or digest(result) == digest(expected))
            and classify(result)["status"] == summary["status"]
            and _monitor_history_matches(op, summary, result)
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def finish_confirmation(op, plan, candidate, record):
    """Publish only after the monitor has completed for this exact revision."""
    latest = op / "best_confirmation.json"
    record = record or {}
    result = record.get("result") or {}
    monitor = dict(
        sha=record.get("sha"),
        job=record.get("job"),
        status=record.get("status"),
        alarms=[f["what"] for f in record.get("findings", []) if f["severity"] == "alarm"],
        profiles=[r.get("profile") for r in result.get("profiles", [])],
        complete=result.get("complete") is True,
    )
    data = dict(candidate, state="confirmed", correctness_monitor=monitor)
    if (
        record.get("ledger_error")
        or not monitor_passed(data, plan)
        or not _verified_monitor(op, plan, monitor, candidate["kernel_sha256"], result)
    ):
        # Retain an independently confirmed revision on a failed or incomplete run.
        if monitor["sha"] == candidate["sha"] and monitor["status"] == "alarm":
            revoke_confirmation(op, candidate["sha"])
        write(op.parents[1] / "hardware/confirmation.rejected.json", dict(data, state="rejected"))
        return False
    write(latest, data)
    return True


def confirmed(run, task, c):
    """Re-validate evidence even on offline export. Never consult an archived ratio."""
    plan = task.hardware_plan
    if not c or not monitor_passed(c, plan):
        return None
    if c.get("window") != plan["gate_window"]:
        return None
    file = plan["capabilities"]["kernel_file"]
    require(re.fullmatch("[0-9a-f]{7,64}", c["sha"]), "invalid confirmation SHA")
    git = subprocess.run(
        ["git", "-C", str(run.ws), "show", f"{c['sha']}:{file}"], capture_output=True
    )
    if git.returncode:
        return None
    kernel_hash = sha(git.stdout)
    if c.get("kernel_sha256") != kernel_hash or not _verified_monitor(
        run.operators_dir / task.name, plan, c["correctness_monitor"], kernel_hash
    ):
        return None
    samples = {}
    for sample in c.get("jobs", []):
        job = str(sample["job"])
        if not job.isdigit() or job in samples:
            return None
        samples[job] = confirmation_sample(
            run.operators_dir / task.name, job, c["window"], kernel_hash
        )
    if len(samples) != plan["confirm_jobs"]:
        return None
    ratios = [p["ratio"] for p in samples.values()]
    return dict(
        c,
        jobs=list(samples.values()),
        ratios=ratios,
        median_ratio=statistics.median(ratios),
        median_ms=statistics.median(p["ms"] for p in samples.values()),
        speedup=statistics.median(ratios),
        kernel=git.stdout.decode(),
    )
