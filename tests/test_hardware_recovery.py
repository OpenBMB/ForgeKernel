"""Controller regression tests. All evidence and checkouts are ephemeral."""

import contextlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from forgekernel import judge, launch, runs, task, taskcard
from forgekernel.hardware import bridge, receipts, registry
from forgekernel.hardware.api import CompilationError
from forgekernel.hardware.manager import HardwareManager
from forgekernel.hardware.runner import PhaseTimeout, _wait_worker
from forgekernel.hardware.shared import digest, methods, read, sha, write
from forgekernel.loop import cli, driver, lang_mode
from forgekernel.loop.agent_policy import AgentPolicy
from forgekernel.submit import jobs
import test_hardware as fixtures

plugin = fixtures.plugin
task_dir = fixtures.task_dir

ROOT = Path(__file__).resolve().parents[1]


def test_frozen_objective_and_offline_export(tmp_path, plugin, monkeypatch):
    source = task_dir(tmp_path)
    path = source / "task.toml"
    path.write_text(path.read_text().split("[target]")[0])
    defaults = task.read_global_config([])
    defaults["target"] = dict(ratio=1.2, timing="device")
    monkeypatch.setattr(task, "read_global_config", lambda errors: defaults)
    run = runs.new_run(task.load_task(source), root=tmp_path / "runs")
    defaults["target"] = dict(ms=1.0, timing="e2e")
    current = task.load_task(run.task_dir, name=run.task_name, frozen=run.dir)
    assert current.target == task.Target(1.2, None, "device")
    plugin.unlink()
    monkeypatch.setattr(task, "read_global_config", lambda errors: pytest.fail("live config"))
    offline = task.load_task(run.task_dir, name=run.task_name, frozen=run.dir, offline=True)
    assert current.target == offline.target
    assert launch.cmd_export([str(run.dir)]) == 2  # no confirmation yet


def test_plugin_template_snapshot(tmp_path, plugin):
    from forgekernel.hardware.api import AGENT_TEMPLATES

    run = runs.new_run(task.load_task(task_dir(tmp_path)), root=tmp_path / "runs")
    plugin.unlink()
    frozen = task.load_task(run.task_dir, name=run.task_name, frozen=run.dir)
    target = lang_mode.ExecutionTarget.from_plan(frozen.hardware_plan, run.dir)
    template = Path(lang_mode.kb_root_name(target)) / "TEMPLATE.md"
    assert template.read_text() == "# Fixture technique\n"
    for path in AGENT_TEMPLATES:
        if path == "prompts/recipe.md":
            continue
        selected = lang_mode.prompt_path(ROOT / "meta", Path(path).name, target)
        assert selected == target.root / "resources" / path
        assert selected.read_text() == frozen.hardware_resources[path]

    # A modified snapshot must stop resume before the first agent call.
    student = target.root / "resources/prompts/student_prompt.md"
    student.chmod(0o644)
    student.write_text("edited")
    with pytest.raises(task.TaskError, match="hardware resources changed"):
        task.load_task(run.task_dir, name=run.task_name, frozen=run.dir)


def test_legacy_prompt_snapshot_only_supports_offline_export(tmp_path, plugin):
    from forgekernel.hardware.manager import PLAN, resource_hash

    run = runs.new_run(task.load_task(task_dir(tmp_path)), root=tmp_path / "runs")
    root = run.dir / "hardware/resources"
    for path in (root / "prompts").glob("*.md"):
        path.unlink()
    resources = {str(p.relative_to(root)): p.read_text() for p in root.rglob("*") if p.is_file()}
    plan = read(run.dir / PLAN)
    plan["resources_sha256"] = resource_hash(resources)
    write(run.dir / PLAN, plan)
    run.update(hardware_plan_sha256=digest(plan))
    with pytest.raises(task.TaskError, match="missing or empty plugin templates"):
        task.load_task(run.task_dir, name=run.task_name, frozen=run.dir)
    offline = task.load_task(run.task_dir, name=run.task_name, frozen=run.dir, offline=True)
    assert offline.hardware_resources == resources


def test_factory_identity_includes_module_and_role(tmp_path, monkeypatch):
    package = tmp_path / "example_factories"
    package.mkdir()
    (package / "__init__.py").touch()
    for name in ("fast", "slow"):
        (package / f"{name}.py").write_text("from hardware_fixture import Worker as create\n")
    monkeypatch.syspath_prepend(str(tmp_path))

    def fingerprint(name, role):
        spec = registry.factory_spec("example", {role: f"example_factories.{name}:create"}, role)
        return registry.load(spec)[1]

    assert (
        len(
            {
                fingerprint("fast", "worker"),
                fingerprint("slow", "worker"),
                fingerprint("fast", "provider"),
            }
        )
        == 3
    )


def test_diagnostics_and_build_deadline(tmp_path):
    exc = CompilationError("bad source", stage="build")
    assert bridge.diagnostic({"op": "execute", "stage": "build"}, exc)["code"] == "BUILD"
    assert bridge.diagnostic({"op": "execute", "stage": "open"}, exc)["code"] == "ENVIRONMENT"
    stage = tmp_path / "stage"
    write(stage, dict(stage="build", started=time.monotonic() - 2, limit=1))
    with pytest.raises(PhaseTimeout) as err:
        _wait_worker(None, stage, 60)
    assert err.value.diagnostic["code"] == "BUILD"

    class Broken:
        def open(self):
            pass

    with pytest.raises(ValueError, match="incompatible signature"):
        methods(Broken(), "open")


@pytest.mark.parametrize(
    "code, retryable, expected, attempts",
    [
        ("TRANSPORT", True, cli.JobTransportError, 2),
        ("TRANSPORT", False, cli.JobTransportError, 1),
        ("MEASUREMENT", True, driver.RetryableMeasurementError, 1),
        ("PLUGIN", True, driver.NoRunError, 1),
    ],
)
def test_retry_policy(tmp_path, monkeypatch, code, retryable, expected, attempts):
    op = tmp_path / "operators/task"
    op.mkdir(parents=True)
    plan = dict(
        protocol={"major": 1, "minor": 0},
        target=dict(hardware="example", language="python", arch="v1"),
    )
    write(tmp_path / "hardware-plan.json", plan)
    write(
        tmp_path / "run.json",
        dict(hardware_plan_sha256=digest(plan), hardware_protocol=plan["protocol"]),
    )
    backend = cli.RealBackend(
        "task", tmp_path, None, "test", "user@example.invalid", lost_retries=1
    )
    monkeypatch.setattr(backend, "_op_dir", lambda: op)
    monkeypatch.setattr(backend, "_record_inflight", lambda *args: None)
    monkeypatch.setattr(backend, "_job_status", lambda job: jobs.STATUS_FAILED)
    submitted = []

    def submit(*args):
        job = jobs.alloc_job_id(op)
        submitted.append(job)
        diagnostic = dict(code=code, retryable=retryable, stage="job", message="test error")
        write(jobs.result_path(op, job), dict(status=jobs.STATUS_FAILED, diagnostic=diagnostic))
        return subprocess.CompletedProcess(args, 0, stdout=f"job={job}")

    monkeypatch.setattr(cli, "_forge", submit)
    with pytest.raises(expected, match=code):
        backend.submit_gpu("branch", "all")
    assert len(submitted) == attempts


@pytest.mark.parametrize("window", ["device", "e2e"])
@pytest.mark.parametrize(
    "ms, ref_ms, repeated, expected",
    [
        (1.0, 2.0, [], False),  # Faster than the reference but over the limit.
        (0.4, 0.3, [0.4, 0.41], True),
        (0.5, 0.4, [0.49, 0.51], True),
        (0.4, 1.0, [0.51, 0.52], False),
        (0.4, 1.0, [0.40], False),
    ],
)
def test_paired_absolute_target(tmp_path, monkeypatch, window, ms, ref_ms, repeated, expected):
    ctx = SimpleNamespace(
        ref_in_job=True,
        paired_absolute_target=True,
        target_ms=0.5,
        gate_window=window,
        paired_memo={},
        backend=None,
        home_cluster="local/example",
        milestone=tmp_path / "milestone.md",
        now=time.time,
    )
    ctx.milestone.write_text(f"target_ms: 5\ntarget_window: {window}\n")
    row = SimpleNamespace(
        sha="a" * 40,
        verdict="KEEP",
        device_median_ms=None,
        bwd_median_ms=None,
        ref_device_ms=None,
        ref_median_ms=None,
        vs_ref_device=None,
        vs_ref=None,
    )
    if window == "device":
        row.device_median_ms, row.ref_device_ms = ms, ref_ms
    else:
        row.bwd_median_ms, row.ref_median_ms = ms, ref_ms

    def confirm(context, *, jobs, max_extra, ref):
        assert ref == row.sha and repeated
        # The reference may drift, only candidate times determine an absolute objective.
        return {
            "jobs": [
                dict(job=str(i), ms=v, ratio=ref_ms * (i + 1) / v) for i, v in enumerate(repeated)
            ]
        }

    monkeypatch.setattr(driver, "run_best_confirmation", confirm)
    assert driver._resolve_target(ctx) == 0.5
    assert driver._phantom_gap_reanchor(ctx, ms) is None
    assert driver._paired_parity_stop(ctx, row, 1) is expected
    if expected:
        assert ctx.paired_stop["median_ms"] <= ctx.target_ms
        assert ctx.paired_stop["sha"] == row.sha
    if not repeated:
        assert not (tmp_path / "paired_verdict.jsonl").exists()


@pytest.mark.parametrize("persistent", [True, False])
def test_calibration_measurement_retry(tmp_path, monkeypatch, persistent):
    calls = []

    def submit(self, branch, mode):
        calls.append((branch, mode))
        if persistent or len(calls) == 1:
            raise driver.RetryableMeasurementError("clock failed")
        return '=== JSON ===\n{"calibration":{"match":true}}'

    monkeypatch.setattr(cli.RealBackend, "submit_gpu", submit)
    frozen = SimpleNamespace(name="double", hardware="example")
    if persistent:
        with pytest.raises(driver.RetryableMeasurementError):
            launch.calibrate(frozen, tmp_path)
    else:
        assert launch.calibrate(frozen, tmp_path)["match"]
    assert calls == [("main", "calibrate")] * 2


def test_resume_waits_for_own_device_before_preflight(tmp_path, plugin, monkeypatch):
    with (tmp_path / "hardware.local.toml").open("a") as config:
        config.write("queue_seconds=0\n")
    machine = launch.load_machine(tmp_path, environ={})
    src = task.load_task(task_dir(tmp_path))
    run = runs.new_run(src, root=tmp_path / "runs", machine=machine)
    frozen = task.load_task(run.task_dir, name=run.task_name, frozen=run.dir)
    op = run.operators_dir / frozen.name
    op.mkdir(parents=True)
    taskcard.write_submit(op, frozen, machine, timeout=60)
    (op / "kernel.py").write_text("def run(x): return x+x")
    taskcard._git_init(op, "test")
    taskcard.clone_workspace(op, run.ws)
    write(run.dir / receipts.ENVIRONMENT, dict(fingerprint={"simulated": True}))
    run.update(status="running", environment_sha256=digest({"simulated": True}))
    manager = HardwareManager("example")
    with launch._entered(run, machine):
        backend = cli.RealBackend(frozen.name, run.ws, None, "test", "test@example.invalid")
        job, _ = jobs.prepare_submission(fixtures.load_config(frozen.name, run.dir), "all", "main")
        jobs.pid_path(op, job).write_text(str(os.getpid()))
        backend.last_cluster = backend.machine
        backend._record_inflight(job, "main", "all")
        # A stale record should neither block preflight nor be consumed here.
        original = receipts.submission_file(op, job).read_bytes()
        write(receipts.submission_file(op, job), {})
        backend.poll_timeout_s = 0
        backend.wait_for_hardware_job("board-001")
        receipts.submission_file(op, job).write_bytes(original)
    events = []

    poll = cli.poll_until_terminal

    def finish_job(status, jid, **kwargs):
        assert status() == jobs.STATUS_RUNNING and jid == job
        events.append("wait")
        lease.close()
        write(jobs.result_path(op, job), dict(status=jobs.STATUS_SUCCEEDED))
        return poll(status, jid, **kwargs)

    def preflight(self, plan, device, folder):
        assert events == ["wait"]
        with manager.prepare_job(plan, device, tmp_path):
            events.append("preflight")
        return {"simulated": False}

    def drive(*args, **kwargs):
        assert backend._adopt_inflight("main", "all") == job
        events.append("adopt")
        write(op / cli.SUMMARY_FILE, dict(stop="budget"))
        return 0

    monkeypatch.setattr(HardwareManager, "preflight", preflight)
    monkeypatch.setattr(launch, "_drive", drive)
    monkeypatch.setattr(cli, "poll_until_terminal", finish_job)
    with contextlib.ExitStack() as lease:
        lease.enter_context(manager.prepare_job(frozen.hardware_plan, "board-001", tmp_path))
        assert launch.drive(run, machine, resuming=True) == 2
    assert events == ["wait", "preflight", "adopt"]
    assert run.record()["status"] == "stopped"


def test_resume_incomplete_plugin_trees(tmp_path, plugin, monkeypatch):
    machine = launch.load_machine(tmp_path, environ={})
    run = runs.new_run(task.load_task(task_dir(tmp_path)), root=tmp_path / "runs", machine=machine)
    frozen = task.load_task(run.task_dir, name=run.task_name, frozen=run.dir)
    matrix = dict(shape=["m", "n"], dtype="float32")
    check = judge.Check(
        dict(inputs=dict(x=matrix), outputs=dict(y=matrix)),
        "def run(x): return x+x\n",
        {"small": [dict(name="seed1", seed=1)]},
    )
    monkeypatch.setattr(judge, "load_check", lambda path: check)
    monkeypatch.setattr(launch, "run_loop", lambda *a, **kw: 0)
    run.update(judge_written=True)
    card = taskcard.write_card(run, frozen, check, machine)
    reference = run.operators_dir / taskcard.ref_tree(frozen.name)
    assert not taskcard.sealed_tree_ready(card)

    def calibrate(task, op):
        assert all(map(taskcard.sealed_tree_ready, (op, reference)))
        assert receipts.contract(op) == receipts.contract(reference)
        return dict(match=True, tolerance={"y": 1e-6})

    monkeypatch.setattr(launch, "calibrate", calibrate)
    assert launch._drive(run, frozen, machine, resuming=True, harvest_only=False) == 0
    assert run.record()["tolerance_frozen"]
    contract = receipts.checked_contract(run.dir, card, frozen.name)
    # The same missing payload after freezing cannot trigger regeneration.
    (card / "ref_bin/ref_payload.bin").unlink()
    with pytest.raises(ValueError, match="frozen hardware"):
        launch._drive(run, frozen, machine, resuming=True, harvest_only=False)
    assert read(run.dir / receipts.CONTRACT) == contract
    assert not (card / "ref_bin/ref_payload.bin").exists()


def test_monitor_publication(tmp_path, monkeypatch):
    op = tmp_path / "operators/task"
    op.mkdir(parents=True)
    path = op / "best_confirmation.json"
    plan = dict(monitor_profiles=["base", "repeat"], capabilities=dict(kernel_file="kernel.src"))
    confirm = dict(sha="a" * 40, kernel_sha256="c" * 64)
    record = dict(
        sha=confirm["sha"],
        job="4",
        status="ok",
        findings=[],
        result=dict(
            kernel_file="kernel.src",
            complete=True,
            profiles=[
                dict(profile=name, card_pass=True, rc=0) for name in plan["monitor_profiles"]
            ],
        ),
    )
    evidence = dict(
        mode=cli.monitor_mod.job_mode(plan["monitor_profiles"], "kernel.src"),
        monitor=record["result"],
        simulated=False,
        kernel_sha256=confirm["kernel_sha256"],
    )
    monkeypatch.setattr(receipts, "read_receipt", lambda op, job: evidence)
    target = lang_mode.ExecutionTarget("example", "cuda", "v1", "kernel.src", "native", tmp_path)
    ctx = SimpleNamespace(language=target, branch_prefix="example")
    monkeypatch.setattr(cli.monitor_mod, "run", lambda *args, **kwargs: record)
    result = cli._run_finish_monitor(ctx, None, op, confirm, {}, ("base", "repeat"), "kernel.src")
    assert not path.exists()
    assert not receipts.finish_confirmation(op, plan, confirm, None)
    assert not path.exists()
    assert not receipts.finish_confirmation(op, plan, confirm, dict(record, job=None))
    assert not receipts.finish_confirmation(
        op,
        plan,
        confirm,
        dict(record, status="warn", result=dict(record["result"], complete=False)),
    )
    evidence["simulated"] = True
    assert not receipts.finish_confirmation(op, plan, confirm, result)
    evidence["simulated"] = False
    assert not receipts.finish_confirmation(op, plan, confirm, result)
    ledger = op / cli.monitor_mod.LEDGER
    ledger.write_text(json.dumps(dict(record, trigger="finish")) + "\n")
    assert not receipts.finish_confirmation(
        op, plan, confirm, dict(result, ledger_error="disk full")
    )
    assert receipts.finish_confirmation(op, plan, confirm, result)
    previous = path.read_bytes()
    assert receipts.monitor_passed(read(path), plan)
    assert not receipts.finish_confirmation(op, plan, dict(confirm, sha="b" * 40), None)
    assert path.read_bytes() == previous
    record.update(status="alarm")
    cli._run_finish_monitor(ctx, None, op, confirm, {}, ("base", "repeat"), "kernel.src")
    with monkeypatch.context() as m:
        m.setattr(receipts, "write", lambda *args: (_ for _ in ()).throw(OSError("disk full")))
        with pytest.raises(OSError):
            receipts.finish_confirmation(op, plan, confirm, record)
    assert not path.exists()


def test_external_loop_and_confirmation(tmp_path, plugin, monkeypatch):
    """Exercise the real driver, Git, manifests and export with fixed test readings."""
    run = runs.new_run(task.load_task(task_dir(tmp_path)), root=tmp_path / "runs")
    frozen = task.load_task(run.task_dir, name=run.task_name, frozen=run.dir)
    plan = frozen.hardware_plan
    op = run.operators_dir / run.task_name
    (op / "student").mkdir(parents=True)
    run.ws.mkdir()
    (run.ws / "kernel.py").write_text("def run(x): pass\n")
    taskcard._git_init(run.ws, "stub")
    (run.ws / "milestone.md").write_text("D1.1 implement double")
    key = [["small", "seed1"]]
    contract = dict(keys=key)
    environment = dict(simulated=False, host="fixture")
    write(run.dir / receipts.ENVIRONMENT, dict(fingerprint=environment))
    write(run.dir / receipts.CONTRACT, contract)
    run.update(contract_sha256=digest(contract), environment_sha256=digest(environment))
    target = lang_mode.ExecutionTarget.from_plan(plan, run.dir)
    policy = AgentPolicy("source", ROOT, language=target)
    assert "Implement the candidate" not in policy.notice("teacher")
    backend = cli.RealBackend(run.task_name, run.ws, None, "test", "test@example.invalid")
    modes = []
    attempts = iter(["x", "x+x"])
    monitors = iter(["ok", "alarm", "timeout", "ok"])

    def agent(prompt):
        assert prompt.count("Fixture student edits kernel.py in python.") == 1
        assert prompt.count("target note") == 1 and "{KERNEL_FILE}" not in prompt
        assert "CuTe" not in prompt and "NCU" not in prompt
        (run.ws / "kernel.py").write_text(f"def run(x): return {next(attempts)}\n")
        return "decision_id: D1.1\nchange: implement double\nfiles_touched: kernel.py"

    def submit(branch, mode):
        modes.append(mode)
        if len(modes) == 2:
            raise driver.RetryableMeasurementError("temporary event failure")
        job = backend.last_job_id = jobs.alloc_job_id(op)
        attempt = "a" * 16
        folder = run.dir / "hardware/jobs" / op.name / job / attempt
        identity = dict(run_id=run.id, operator=op.name, job_id=job, attempt_id=attempt)
        code = (run.ws / "kernel.py").read_bytes()
        request = dict(
            identity=identity,
            mode=mode,
            simulated=False,
            kernel_sha256=sha(code),
            plan_sha256=digest(plan),
            environment_sha256=digest(environment),
            contract_sha256=digest(contract),
            comparison_key=receipts.comparison_key(run.dir),
            commit=backend.head(),
        )
        write(
            receipts.submission_file(op, job),
            dict(
                run_id=run.id,
                operator=op.name,
                job_id=job,
                mode=mode,
                commit=backend.head(),
                kernel_sha256=sha(code),
                comparison_key=receipts.comparison_key(run.dir),
            ),
        )
        write(folder / "request.json", request)
        if mode.startswith("cmd:"):
            rows = [dict(profile=name, rc=0, card_pass=True) for name in plan["monitor_profiles"]]
            outcome = next(monitors)
            if outcome == "alarm":
                rows[0]["card_pass"] = False
            elif outcome == "timeout":
                rows[-1].update(rc=124, card_pass=None, timed_out=True)
            data = dict(
                evaluation=dict(monitor=dict(kernel_file="kernel.py", complete=True, profiles=rows))
            )
        elif mode == "profile":
            data = dict(
                profile=dict(
                    scope={"workload": "small/seed1"}, tool={"name": "test"}, metrics=[], events=[]
                )
            )
        else:
            ok = b"x+x" in code
            data = dict(
                evaluation=dict(correctness={"pass": ok}, performance={}),
                workload_results=[
                    dict(
                        shape="small",
                        group="seed1",
                        passed=ok,
                        order=receipts.ORDER,
                        device_ms=[2, 1, 1, 2],
                        e2e_ms=[3, 2, 2, 3],
                        host_enqueue_ms=[0] * 4,
                    )
                ],
            )
        manifest = receipts.publish(folder, request, data, contract)
        write(
            jobs.result_path(op, job),
            dict(
                status=jobs.STATUS_SUCCEEDED,
                hardware=dict(attempt_id=attempt, manifest_sha256=manifest),
            ),
        )
        return jobs.job_log(op, job)

    monkeypatch.setattr(backend, "run_agent", agent)
    monkeypatch.setattr(backend, "push_branch", lambda branch: None)
    monkeypatch.setattr(backend, "push_ref", lambda ref, branch: None)
    monkeypatch.setattr(backend, "submit_gpu", submit)
    ctx = driver.LoopContext(
        op=op.name,
        workspace=run.ws,
        milestone=run.ws / "milestone.md",
        kb_dir=Path(lang_mode.kb_root_name(target)),
        kb_arch="v1",
        status_path=op / "student/status.jsonl",
        meta_dir=ROOT / "meta",
        kernel_file="kernel.py",
        branch_prefix="test",
        target_ms=1.5,
        deadline_epoch=time.time() + 60,
        backend=backend,
        now=time.time,
        language=target,
        ncu_available=False,
        ref_in_job=True,
        gate_window="device",
        hardware_profiles=("counters",),
        hardware_prompts={
            k.removeprefix("prompts/"): v
            for k, v in frozen.hardware_resources.items()
            if k.startswith("prompts/")
        },
    )
    ctx.status_path.touch()
    assert driver.run_inner_iteration(ctx, 1, metric_before=None).verdict == "REVERT"
    good = driver.run_inner_iteration(ctx, 2, metric_before=None)
    assert good.verdict == "KEEP"
    latest = read(target.root / "latest-profile.json")
    assert latest["commit"] == good.sha
    assert latest["evaluation_job_id"] != latest["profile_job_id"]
    assert modes == ["all", "all", "all", "profile"]
    confirmation = driver.run_best_confirmation(ctx)
    assert len(confirmation["jobs"]) == 3

    def finish():
        return cli._run_finish_monitor(
            ctx, backend, op, confirmation, {}, plan["monitor_profiles"], "kernel.py"
        )

    record = finish()
    assert receipts.finish_confirmation(op, plan, confirmation, record)
    plugin.unlink()
    monkeypatch.setattr(task, "read_global_config", lambda errors: pytest.fail("live config"))
    output = tmp_path / "candidate.py"
    assert launch.confirmed_at_target(run, frozen)
    assert launch.cmd_export([str(run.dir), "--out", str(output)]) == 0
    assert output.read_bytes() == b"def run(x): return x+x\n"
    with monkeypatch.context() as m:
        m.setattr(HardwareManager, "preflight", lambda *a, **kw: {"simulated": False})
        m.setattr(launch, "load_task", lambda *a, **kw: frozen)
        m.setattr(launch, "_drive", lambda *a, **kw: 0)
        for reason in ("error", "backend_error", "agent_failed", "unknown", None):
            write(op / cli.SUMMARY_FILE, dict(stop=reason, confirmation="confirmed"))
            assert launch.drive(run, launch.load_machine(tmp_path, environ={}), resuming=True) == 2
            rec = run.record()
            assert rec["status"] == "failed" and not rec["target_met"]
            assert rec["confirmation"] == "unconfirmed"
            assert launch.best_of(run, frozen)["sha"] == good.sha
    ledger = op / cli.monitor_mod.LEDGER
    history = ledger.read_bytes()
    ledger.unlink()
    assert launch.best_of(run, frozen) is None
    for content in (b"", b"{", history.replace(record["job"].encode(), b"0")):
        ledger.write_bytes(content)
        assert launch.best_of(run, frozen) is None
    ledger.write_bytes(history)
    latest = op / "best_confirmation.json"
    previous = latest.read_bytes()
    assert finish()["status"] == "alarm"
    assert not latest.exists()
    # Even a stale copy surviving an interrupted revocation fails offline verification.
    latest.write_bytes(previous)
    assert launch.best_of(run, frozen) is None
    timeout = finish()
    assert timeout["status"] == "warn"
    assert not receipts.finish_confirmation(op, plan, confirmation, timeout)
    assert launch.cmd_export([str(run.dir), "--out", str(tmp_path / "rejected.py")]) == 2
    assert not (tmp_path / "rejected.py").exists()
    record = finish()
    assert receipts.finish_confirmation(op, plan, confirmation, record)
    assert launch.confirmed_at_target(run, frozen)
    monitor_result = jobs.result_path(op, record["job"])
    evidence = monitor_result.read_bytes()
    monitor_result.unlink()
    assert launch.best_of(run, frozen) is None
    monitor_result.write_bytes(evidence)
    jobs.result_path(op, confirmation["jobs"][0]["job"]).unlink()
    assert launch.best_of(run, frozen) is None


def test_installed_wheel_entry_points(tmp_path):
    """Exercise the standard installed-package path under two isolated interpreters."""
    import venv
    import shutil

    pytest.importorskip("pip")
    pytest.importorskip("setuptools.command.bdist_wheel")
    source = tmp_path / "package"
    source.mkdir()
    shutil.copy(Path(__file__).with_name("hardware_fixture.py"), source / "example_hw.py")
    (source / "pyproject.toml").write_text("""
[build-system]
requires = ["setuptools"]
build-backend = "setuptools.build_meta"
[project]
name = "example-hw"
version = "1.0"
[project.entry-points."forgekernel.hardware.v1"]
example = "example_hw:Provider"
[project.entry-points."forgekernel.hardware.worker.v1"]
example = "example_hw:Worker"
[tool.setuptools]
py-modules = ["example_hw"]
""")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-index",
            "--no-build-isolation",
            "--no-deps",
            ".",
        ],
        cwd=source,
        check=True,
    )
    wheel = next(source.glob("*.whl"))
    for role in ("provider", "worker"):
        env = tmp_path / role
        venv.EnvBuilder(with_pip=False).create(env)
        python = env / "bin/python"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "--python",
                str(python),
                "install",
                "--no-index",
                "--no-deps",
                str(wheel),
            ],
            cwd=tmp_path,
            check=True,
        )
        write(
            tmp_path / "request",
            dict(op="describe", spec=registry.factory_spec("example", {}, role)),
        )
        subprocess.run(
            [str(python), "-I", str(Path(bridge.__file__)), "request", "response"],
            cwd=tmp_path,
            check=True,
        )
        assert read(tmp_path / "response")["descriptor"]["name"] == "example"
