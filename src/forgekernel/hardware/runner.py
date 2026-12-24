"""Local external jobs. Keep SDK output out of the controller's verdict channel."""

from __future__ import annotations

import os
import re
import secrets
import shutil
import subprocess
import tempfile
import time
import socket
from pathlib import Path

from forgekernel.submit.jobs import (
    BEGIN_MARKER,
    STATUS_FAILED,
    STATUS_SUCCEEDED,
    TRANSPORT_ERROR_MARKER,
)

from .api import HardwareError, TransportError
from .manager import (
    BRIDGE,
    ENVIRONMENT,
    HardwareManager,
    load_plan,
    runtime_environment,
)
from .receipts import (
    PROBLEM,
    check_submission,
    checked_contract,
    contract as evaluation_contract,
    harness_digest,
    comparison_key,
    publish,
    render_result,
)
from .shared import artifact, digest, read, require, sha, write


class PhaseTimeout(Exception):
    def __init__(self, stage):
        code = {
            "build": "BUILD",
            "load": "CANDIDATE",
            "candidate": "CANDIDATE",
            "reference": "MEASUREMENT",
            "timing": "MEASUREMENT",
            "profile": "PROFILE",
            "open": "ENVIRONMENT",
        }.get(stage, "PLUGIN")
        self.diagnostic = dict(
            stage=stage, code=code, message=f"{stage} timed out", retryable=code == "MEASUREMENT"
        )


def _wait_worker(proc, phase, timeout):
    deadline = time.monotonic() + timeout
    while True:
        state = read(phase) if phase.exists() else {"stage": "open"}
        end = deadline
        if state.get("limit"):
            end = min(deadline, state["started"] + state["limit"])
        remaining = end - time.monotonic()
        if remaining <= 0:
            raise PhaseTimeout(state["stage"])
        try:
            return proc.wait(timeout=min(remaining, 0.1))
        except subprocess.TimeoutExpired:
            continue


def _start(runner, tree, mode, env, out, phase=None):
    from forgekernel.submit.direct import _entry_argv, _kill_session

    proc = runner._popen(
        _entry_argv(runner.cfg, mode),
        cwd=tree,
        env=env,
        stdout=out,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        if phase is not None:
            return _wait_worker(proc, phase, runner.cfg.timeout)
        return proc.wait(timeout=runner.deadline_s)
    except BaseException:
        _kill_session(proc)
        raise


def _stage_evaluation(tree, dest, problem, mode):
    """Stage the v1 single-file delivery, including for native builds and monitors."""
    from forgekernel import monitor, sealref, taskcard

    files = {"gpu_entry.sh", PROBLEM, sealref.PAYLOAD, "eval/bench.py"}
    files.update(f"eval/{name}" for name in taskcard.EVAL_FILES if name != "ncu_probe.py")
    if (
        mode in {"sealref", "bench", "ref", "check", "crosscheck"}
        and (tree / "sealref.py").is_file()
    ):
        files.update(("sealref.py", "sealref.json"))
    workloads = [g["workload"] for g in problem.get("group", [])] or [problem["workload"]]
    for workload in workloads:
        for group in workload["input_groups"]:
            if group["kind"] == "file":
                files.add(str(Path(PROBLEM).parent / group["path"]))
    if mode.startswith("cmd:"):
        files.update(monitor.runtime_files())
    kernel = problem["kernel_file"]
    if (tree / kernel).is_file():
        files.add(kernel)
    for name in files:
        source = artifact(tree, name)
        require(source == tree.resolve() / name, f"unexpected link in evaluation: {name}")
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)


def run(runner, tree, commit, mode, log):
    # Notes have their own guarded command path and never produce evaluation evidence.
    with tempfile.TemporaryDirectory() as tmp:
        return _run(runner, tree, commit, mode, log, Path(tmp))


def _run(runner, tree, commit, mode, log, work):
    cfg = runner.cfg
    op = Path(cfg.op_dir)
    folder = op.parents[1]
    jid = runner.job_id
    if jid is None:
        # A standalone DirectRunner has no submitting process to pin the request.
        from forgekernel.submit.jobs import prepare_submission

        jid, commit = prepare_submission(cfg, mode, commit)
    attempt = secrets.token_hex(8)
    archive = folder / "hardware/jobs" / op.name / jid / attempt
    archive.mkdir(parents=True, exist_ok=False)
    try:
        command = mode.startswith("cmd:")
        if command:
            require(
                re.fullmatch(
                    r"cmd:python3 (notes/[\w.-]+\.py|\.fk_monitor/run\.py [\w., /-]+)", mode
                )
                and ".." not in mode,
                "unsupported plugin command",
            )
        else:
            require(
                mode
                in {
                    "all",
                    "perf",
                    "correctness",
                    "calibrate",
                    "ref",
                    "bench",
                    "sealref",
                    "cardref",
                    "check",
                    "crosscheck",
                    "profile",
                },
                "unsupported plugin mode",
            )
        require(
            cfg.delivery == "local" and cfg.entry_script == "gpu_entry.sh",
            "invalid plugin delivery",
        )
        plan = load_plan(folder)
        require(plan["target"]["hardware"] == cfg.hardware, "wrong hardware")
        manager = HardwareManager(cfg.hardware)
        manager.verify(plan)
        state = read(folder / ENVIRONMENT)
        fingerprint = state["fingerprint"]
        require(
            digest(fingerprint) == read(folder / "run.json").get("environment_sha256")
            and fingerprint["host"] == socket.gethostname()
            and state["simulated"] == fingerprint["simulated"],
            "invalid environment fingerprint",
        )
        require(
            fingerprint["runtime"]["physical_id"] == cfg.exec_gpu, "device differs from preflight"
        )
        if mode == "calibrate":
            contract = dict(evaluation_contract(tree), harness=harness_digest(tree))
        else:
            contract = checked_contract(folder, tree, op.name)
        if mode == "profile":
            require(
                state["profiles"]
                and set(state["profiles"]) <= set(plan["capabilities"]["profiles"]),
                "no active profiling capability",
            )
        problem = read(tree / PROBLEM)
        require(
            problem["hardware"] == cfg.hardware
            and problem["kernel_file"] == plan["capabilities"]["kernel_file"],
            "task target mismatch",
        )
        note = mode.startswith("cmd:python3 notes/")
        if not note:
            _stage_evaluation(tree, work, problem, mode)
            tree = work
        source = tree / problem["kernel_file"]
        request = dict(
            identity=dict(
                run_id=read(folder / "run.json")["id"],
                operator=op.name,
                job_id=jid,
                attempt_id=attempt,
            ),
            mode=mode,
            simulated=state["simulated"],
            timeout_s=cfg.timeout,
            plan_sha256=digest(plan),
            environment_sha256=digest(fingerprint),
            contract_sha256=digest(contract),
            comparison_key=comparison_key(folder),
            workloads_sha256=contract.get("workloads_sha256"),
            precision_sha256=contract.get("precision_sha256"),
            commit=commit,
            kernel_sha256=sha(source.read_bytes()) if source.is_file() else None,
        )
        if mode == "calibrate":
            request["calibration_inputs"] = contract
        require(cfg.timeout > 0, "invalid job timeout")
        check_submission(op, jid, request)
        write(archive / "request.json", request)
        with (
            manager.prepare_job(plan, cfg.exec_gpu, tree) as (start, environment),
            tempfile.TemporaryDirectory() as tmp,
        ):
            src, dst = Path(tmp) / "request", Path(tmp) / "output"
            phase = Path(tmp) / "phase"
            write(
                src,
                dict(
                    start,
                    op="note" if note else "execute",
                    stage_file=str(phase),
                    mode=mode,
                    timeout=cfg.timeout,
                    identity=request["identity"],
                    request_sha256=digest(request),
                    runtime=fingerprint["runtime"],
                    profiles=state["profiles"],
                ),
            )
            env = {
                **runtime_environment(),
                **cfg.env,
                **environment,
                "TASK_TIMEOUT": str(cfg.timeout),
                "FK_HW_PYTHON": manager.python,
                "FK_HW_BRIDGE": str(BRIDGE),
                "FK_HW_REQUEST": str(src),
                "FK_HW_OUTPUT": str(dst),
            }
            for key in list(env):
                if key.startswith(("FK_MON_", "FK_LB_", "PYTHONPATH")):
                    del env[key]
            env["PATH"] = str(Path(manager.python).parent) + os.pathsep + env.get("PATH", "")
            log.write(BEGIN_MARKER + "\n")
            log.flush()
            # Notes are text-only. Monitor results use the same manifest as evaluations.
            if command and not note:
                from forgekernel.monitor import runtime_files

                for name, content in runtime_files().items():
                    require(artifact(tree, name).read_text() == content, "monitor entry changed")
                with (archive / "runtime.log").open("w") as out:
                    rc = _start(runner, tree, mode + " --hardware-worker", env, out)
                require(rc == 0 and dst.is_file(), f"monitor failed (rc={rc})")
                result = read(dst)
                require(result["kernel_file"] == problem["kernel_file"], "monitor kernel mismatch")
                data = {"evaluation": {"monitor": result}}
                manifest = publish(archive, request, data, contract)
                runner.receipt = dict(attempt_id=attempt, manifest_sha256=manifest)
                log.write(render_result(read(archive / "evaluation.json")))
                return STATUS_SUCCEEDED
            try:
                if note:
                    rc = _start(runner, tree, mode, env, log, phase)
                    if not dst.is_file():
                        return STATUS_FAILED  # e.g. refused by the sealed reference guard
                else:
                    with (archive / "runtime.log").open("w") as out:
                        rc = _start(runner, tree, mode, env, out, phase)
            except PhaseTimeout as exc:
                if note and exc.diagnostic["stage"] == "note":
                    log.write("probe timed out\n")
                    return STATUS_FAILED
                message = {"error": exc.diagnostic}
            except OSError as exc:
                raise TransportError(str(exc), stage="start", retryable=True) from exc
            else:
                require(dst.is_file(), f"worker exited without a result (rc={rc})")
                message = read(dst)
                require(
                    message.get("request_sha256") == digest(request)
                    and message.get("identity") == request["identity"],
                    "worker response mismatch",
                )
            if "error" in message:
                diag = message["error"]
                runner.diagnostic = diag
                write(archive / "diagnostics.json", diag)
                if diag.get("code") in ("BUILD", "CANDIDATE") and mode in (
                    "all",
                    "correctness",
                    "perf",
                ):
                    data = {
                        "evaluation": {
                            "correctness": {
                                "pass": False,
                                "status": diag["code"],
                                "error": str(diag["message"])[:4000],
                            },
                            "performance": None,
                        }
                    }
                else:
                    raise HardwareError(f"{diag.get('code')}: {diag.get('message')}")
            else:
                require(
                    rc == 0
                    and message["runtime"] == fingerprint["runtime"]
                    and message["python"] == fingerprint["python"]
                    and message["simulated"] == fingerprint["simulated"],
                    "worker exit or identity mismatch",
                )
                data = message["data"]
                if note:
                    return STATUS_SUCCEEDED if data is True else STATUS_FAILED
            if mode == "profile":
                for name in data["profile"]["artifacts"]:
                    dest = archive / "attachments" / name
                    file = artifact(tree, name)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(file, dest)
            manifest = publish(archive, request, data, contract)
            runner.receipt = dict(attempt_id=attempt, manifest_sha256=manifest)
            # Direct callers receive the same projection as the detached CLI.
            receipt = read(archive / "evaluation.json")
            if mode == "profile":
                receipt["profile"] = data["profile"]
            log.write(render_result(receipt))
        return STATUS_SUCCEEDED
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        subprocess.SubprocessError,
    ) as exc:
        if not getattr(runner, "diagnostic", None):
            runner.diagnostic = getattr(
                exc,
                "hardware_diagnostic",
                dict(stage="job", code="PLUGIN", message=str(exc), retryable=False),
            )
            write(archive / "diagnostics.json", runner.diagnostic)
        kind = runner.diagnostic["code"]
        marker = TRANSPORT_ERROR_MARKER if kind == "TRANSPORT" else f"[hardware] {kind}"
        log.write(f"{marker} {exc}\n")
        return STATUS_FAILED
