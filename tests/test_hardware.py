"""Integration tests use a separate provider/worker module, no hardware or API keys."""

import json
import signal
import subprocess
import sys
import tomllib
import time
import shutil
from pathlib import Path

import pytest

from forgekernel import judge, launch, runs, taskcard
from forgekernel.hardware.manager import HardwareManager, select_device
from forgekernel.hardware.receipts import read_receipt
from forgekernel.localenv import load_machine
from forgekernel.submit import jobs, load_config
from forgekernel.task import load_task


@pytest.fixture
def plugin(tmp_path, monkeypatch):
    source = tmp_path / "example.py"
    source.write_bytes(Path(__file__).with_name("hardware_fixture.py").read_bytes())
    monkeypatch.setattr("forgekernel.paths.global_config_dir", lambda: tmp_path)
    monkeypatch.setenv("FORGEKERNEL_LOCK_DIR", str(tmp_path / "locks"))
    (tmp_path / "hardware.local.toml").write_text(f"""
[hardware.example]
provider="plugin:{source}:Provider"
worker="plugin:{source}:Worker"
worker_python="{sys.executable}"
device="board-001"
""")
    return source


def task_dir(tmp_path, language="python"):
    d = tmp_path / "double"
    (d / "reference").mkdir(parents=True)
    (d / "description.md").write_text("Double a tensor.")
    (d / "shapes.json").write_text('[{"name":"small","axes":{"m":4,"n":8}}]')
    (d / "reference/run.py").write_text("def run(x): return x+x\n")
    (d / "task.toml").write_text(f"""
[task]
hardware="example"
language="{language}"
arch="v1"
[reference]
run="reference/run.py:run"
source="reference"
[target]
timing="device"
ratio=1.2
""")
    return d


@pytest.mark.parametrize("language", ["python", "native"])
def test_local_card(tmp_path, plugin, language, monkeypatch, capsys):
    pytest.importorskip("torch")
    machine = load_machine(tmp_path, environ={})
    source = task_dir(tmp_path, language)
    if language == "native":
        config = source / "task.toml"
        config.write_text(config.read_text().replace("ratio=1.2", "ms=0.5"))
    task = load_task(source)
    run = runs.new_run(task, root=tmp_path / "runs", machine=machine)
    task = load_task(run.task_dir, name=run.task_name, frozen=run.dir)
    state = HardwareManager("example").preflight(
        task.hardware_plan, select_device("example", machine), run.dir
    )
    assert state["profiles"] == ["counters"]
    if language == "native":
        from forgekernel.hardware.testing import validate_plugin

        result = validate_plugin(
            "example", "device", device="board-001", arch="v1", language=language
        )
        assert result[0]["checks"]["build"] == result[0]["checks"]["profile"] == "passed"
    matrix = dict(shape=["m", "n"], dtype="float32")
    check = judge.Check(
        dict(inputs=dict(x=matrix), outputs=dict(y=matrix)),
        """import torch
def run(x):
    return x+x

def make_inputs(axes, group, seed, device):
    return dict(x=torch.randn(axes["m"], axes["n"], generator=torch.Generator().manual_seed(seed)).to(device))
""",
        {"small": [dict(name=f"seed{s}", seed=s) for s in range(1, 4)]},
    )
    card = taskcard.write_card(run, task, check, machine)
    taskcard.seal_reference(run, task, card)
    loop = tomllib.loads(taskcard.write_loop_toml(run, task, card, deny=[]).read_text())["loop"]
    assert loop["hardware"] == "example" and not loop["ncu_available"]
    (card / taskcard.kernel_file(task)).write_text(task.reference.run_file.read_text())
    taskcard._commit(card, "test candidate")

    def submit(op, mode, *, fail_clock=False, failed_probe=False):
        cfg = load_config(op, run.dir)
        if fail_clock:
            cfg.env["TEST_CLOCK_FAILURE"] = "1"
        tree = Path(cfg.op_dir)
        jid, commit = jobs.prepare_submission(cfg, mode, "main")
        old = signal.getsignal(signal.SIGTERM)
        try:
            rc = jobs.runner_main(cfg, jid, mode, commit)
        finally:
            signal.signal(signal.SIGTERM, old)
        path = run.dir / "hardware/jobs" / op / jid
        log = jobs.job_log(tree, jid)
        if failed_probe:
            assert rc == 1
            status = jobs.job_status(tree, jid)
            assert status["command"] and "diagnostic" not in status and "hardware" not in status
            return jid, log
        if fail_clock:
            assert rc == 1
            diag = jobs.job_status(tree, jid)["diagnostic"]
            assert diag == dict(
                code="MEASUREMENT", stage="timing", retryable=True, message="clock unavailable"
            )
            return jid, log
        assert rc == 0, (
            log + "\n" + "\n".join(f.read_text()[-2000:] for f in path.glob("*/runtime.log"))
        )
        return jid, log

    if language == "python":
        submit(task.name, "calibrate", fail_clock=True)
    _, output = submit(task.name, "calibrate")
    cal = launch.parse_calibration(output)
    assert cal["match"] and len(cal["rows"]) == 3
    taskcard.set_tolerance(card, cal["tolerance"], "calibrated")
    ref = taskcard.ref_tree(task.name)
    ref_job, _ = submit(ref, "sealref")
    assert read_receipt(run.operators_dir / ref, ref_job)["device_median_ms"] > 0
    if language == "python":
        submit(task.name, "all", fail_clock=True)
        (card / "notes").mkdir(exist_ok=True)
        (card / "notes/probe.py").write_text(
            "import os, sys\n"
            "print(sys.executable, os.getenv('TEST_DEVICE'), os.getenv('TEST_WORKER_OPEN'))\n"
            "assert not os.getenv('FK_HW_OUTPUT')\n"
        )
        taskcard._commit(card, "test worker probe")
        note_id, note = submit(task.name, "cmd:python3 notes/probe.py")
        assert f"{sys.executable} board-001 yes" in note and "probe closed" in note
        assert "hardware" not in jobs.job_status(card, note_id)
        (card / "notes/probe.py").write_text("raise RuntimeError('bad probe')\n")
        taskcard._commit(card, "broken agent probe")
        _, note = submit(task.name, "cmd:python3 notes/probe.py", failed_probe=True)
        assert "RuntimeError: bad probe" in note and "probe closed" in note
        # A detached runner resolves global_config relative to its own installation.
        # Give it an isolated checkout and leave the developer's bindings untouched.
        root = tmp_path / "checkout"
        shutil.copytree(
            Path(__file__).resolve().parents[1] / "src/forgekernel",
            root / "src/forgekernel",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        (root / "global_config").mkdir()
        shutil.copy(tmp_path / "hardware.local.toml", root / "global_config")
        with monkeypatch.context() as child:
            child.setenv("PYTHONPATH", str(root / "src"))
            jid = jobs.spawn_runner(load_config(task.name, run.dir), "all", "main")
        deadline = time.monotonic() + 90
        while not jobs.result_path(card, jid).exists() and time.monotonic() < deadline:
            time.sleep(0.1)
        assert jobs.job_status(card, jid)["status"] == jobs.STATUS_SUCCEEDED, jobs.job_log(
            card, jid
        )
        assert (jobs.job_dir(card, jid) / "hardware-submission.json").is_file()
    else:
        (card / "helper.py").write_text("raise AssertionError()")
        taskcard._commit(card, "unrelated file must not reach the native build")
        jid, _ = submit(task.name, "all")
    receipt = read_receipt(card, jid)
    assert receipt["performance"]["vs_ref_device"] == pytest.approx(1)
    assert len(receipt["workload_results"]) == 3
    assert receipt["simulated"]
    submission = jobs.job_dir(card, jid) / "hardware-submission.json"
    original = json.loads(submission.read_text())
    for invalid in ({}, dict(original, commit="b" * 40), dict(original, mode="perf")):
        submission.write_text(json.dumps(invalid))
        with pytest.raises(ValueError, match="differs from submission"):
            read_receipt(card, jid)
    submission.unlink()
    with pytest.raises(ValueError, match="missing hardware submission"):
        read_receipt(card, jid)
    submission.write_text(json.dumps(original))
    from forgekernel.loop.parse import parse_eval

    assert parse_eval(jobs.job_log(card, jid)).device_median_ms is None
    jobs.log_path(card, jid).write_text('{"performance":{"probe_duration_ms":42}}')
    assert "probe_duration_ms" not in jobs.job_log(card, jid)
    assert "calls" in submit(task.name, "profile")[1]
    from forgekernel import monitor

    for name, content in monitor.runtime_files().items():
        dest = card / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content)
    taskcard._commit(card, "install monitoring files")
    mode = monitor.job_mode(["base", "repeat", "seed1"], taskcard.kernel_file(task))
    monitor_id, monitor_log = submit(task.name, mode)
    result = monitor.parse_log(monitor_log)
    jobs.log_path(card, monitor_id).write_text(monitor.MARKER + "\n{}")
    assert monitor.parse_log(jobs.job_log(card, monitor_id)) == result
    assert [p["profile"] for p in result["profiles"]] == ["base", "repeat", "seed1"]
    assert all(p["card_pass"] and p["hook"]["calls"] for p in result["profiles"]), monitor_log[
        -2000:
    ]
    assert monitor.classify(result)["status"] != "alarm"
    taskcard.clone_workspace(card, run.ws)
    from forgekernel.loop import cli

    monkeypatch.setenv("FORGEKERNEL_OPERATORS_DIR", str(run.operators_dir))
    assert cli.main([task.name, "--workspace", str(run.ws), "--dry-run"]) == 0
    dry_run = capsys.readouterr().out
    assert "required for confirmation" in dry_run
    if language == "native":
        assert "paired candidate median <= 0.5 ms" in dry_run
    else:
        assert "equivalence 1.2" in dry_run
        # Exercise CLI termination without submitting or publishing any simulated reading.
        from forgekernel.baseline import RefBaseline
        from forgekernel.hardware import shared

        real_read = shared.read

        def read_for_loop(path):
            value = real_read(path)
            if path == run.dir / "hardware/environment.json":
                value["fingerprint"]["simulated"] = False
            return value

        with monkeypatch.context() as m:
            baseline = RefBaseline(op=task.name, ms=1, ms_device=1, job="1")
            m.setattr(cli, "_ensure_arch_baseline", lambda *a, **kw: baseline)
            m.setattr(cli, "_ensure_ref_baseline", lambda *a, **kw: baseline)
            m.setattr(shared, "read", read_for_loop)
            m.setattr(cli, "run_two_layer", lambda *a, **kw: {"stop": "error"})
            m.setattr(cli, "run_best_confirmation", lambda *a, **kw: pytest.fail("confirmation"))
            assert (
                cli.main(
                    [
                        task.name,
                        "--workspace",
                        str(run.ws),
                        "--agent-cmd",
                        "unused",
                        "--allow-preexisting-artifacts",
                    ]
                )
                == 2
            )
            summary = real_read(card / cli.SUMMARY_FILE)
            assert summary["stop"] == "error" and summary["confirmation"] == "unconfirmed"
    sha = subprocess.check_output(
        ["git", "-C", str(run.ws), "rev-parse", "HEAD"], text=True
    ).strip()
    (card / "best_confirmation.json").write_text(
        json.dumps(
            dict(sha=sha, window="device", median_ratio=10, median_ms=1, jobs=[dict(job=jid)] * 3)
        )
    )
    assert not launch.confirmed_at_target(run, task)
    (card / taskcard.kernel_file(task)).write_text("def run(x): return x\n")
    if language == "python":
        taskcard._commit(card, "deliberately wrong")
        broken, _ = submit(task.name, "all")
        assert read_receipt(card, broken)["correctness"]["pass"] is False
        (card / "kernel.py").write_text("""calls = 0
def run(x):
    global calls
    calls += 1
    if calls > 3:
        raise RuntimeError("failed during timing")
    return x+x
""")
        taskcard._commit(card, "fail only after all three correctness checks")
        broken, _ = submit(task.name, "all")
        failure = read_receipt(card, broken)
        assert failure["performance"] is None
        assert failure["correctness"]["status"] == "CANDIDATE"
        assert "failed during timing" in failure["correctness"]["error"]
        (card / "helper.py").write_text("def double(x): return x+x\n")
        for code, reason in [
            ("from helper import double as run\n", "No module named 'helper'"),
            ("run = None\n", "not callable"),
            (None, "cannot read kernel.py"),
        ]:
            kernel = card / "kernel.py"
            if code is None:
                kernel.unlink()
            else:
                kernel.write_text(code)
            taskcard._commit(card, "invalid single-file candidate")
            bad, _ = submit(task.name, "all")
            result = read_receipt(card, bad)
            assert result["performance"] is None
            assert result["correctness"]["status"] == "CANDIDATE"
            assert reason in result["correctness"]["error"]
    for path in (run.dir / "hardware/jobs" / task.name / jid).glob("*/evaluation.json"):
        path.write_text("{}")
    assert jobs.TRANSPORT_ERROR_MARKER in jobs.job_log(card, jid)
    if language == "python":
        from dataclasses import replace

        cfg = replace(load_config(task.name, run.dir), timeout=6)
        (card / "kernel.py").write_text("import time\ndef run(x): time.sleep(30); return x+x\n")
        taskcard._commit(card, "slow candidate")
        slow, commit = jobs.prepare_submission(cfg, "all", "main")
        old = signal.getsignal(signal.SIGTERM)
        try:
            assert jobs.runner_main(cfg, slow, "all", commit) == 0
        finally:
            signal.signal(signal.SIGTERM, old)
        verdict = read_receipt(card, slow)["correctness"]
        assert verdict["status"] == "CANDIDATE" and "timed out" in verdict["error"]

    from forgekernel.hardware import receipts

    data = run.record()
    data.pop("contract_sha256")
    (run.dir / "run.json").write_text(json.dumps(data))
    receipts.freeze_contract(run, card, run.operators_dir / ref)
    assert receipts.checked_contract(run.dir, card, task.name)
    plugin.unlink()
    assert load_task(run.task_dir, name=task.name, frozen=run.dir).hardware == "example"


def test_cli_and_registration(plugin, tmp_path, capsys):
    from forgekernel import __main__

    cfg = tmp_path / "hardware.local.toml"
    with cfg.open("a") as f:
        f.write("[hardware.disabled]\nenabled=false\n")
    assert __main__.main(["--list-hardware"]) == 0
    assert "disabled" in capsys.readouterr().out
    assert __main__.main(["--test-hardware", "disabled"]) == 2
    assert __main__.main(["--check-hardware", "example"]) == 0
    check = json.loads(capsys.readouterr().out)
    assert check["devices"][0]["id"] == "board-001"
    assert {t["target"]["language"] for t in check["targets"]} == {"python", "native"}
    assert __main__.main(["--test-hardware", "example", "--level", "device"]) == 2
    assert __main__.main(["--test-hardware", "example", "--arch", "unknown"]) == 2


def test_lazy_validation(plugin, tmp_path):
    from forgekernel.task import TaskError

    d = task_dir(tmp_path)
    plugin.write_text("raise RuntimeError('not imported during parse')")
    assert load_task(d, resolve=False).hardware == "example"
    with pytest.raises(TaskError, match="not imported"):
        load_task(d)
    with (d / "task.toml").open("a") as f:
        f.write('\n[hardware.example]\nprovider="untrusted:create"')
    with pytest.raises(TaskError, match="hardware"):
        load_task(d, resolve=False)


def test_no_agent_on_drift(plugin, tmp_path, monkeypatch):
    task = load_task(task_dir(tmp_path))
    machine = load_machine(tmp_path, environ={})
    run = runs.new_run(task, root=tmp_path / "runs", machine=machine)
    monkeypatch.setattr(
        launch, "write_judge", lambda *a, **kw: pytest.fail("called model before preflight")
    )
    plugin.write_text(plugin.read_text() + "\n# same release, different implementation")
    assert launch.drive(run, machine) == 2
    assert "hardware plan changed" in run.record()["error"]
    assert run.record()["status"] == runs.STATUS_FAILED
    (run.dir / "hardware-plan.json").write_text("{}")
    with pytest.raises(ValueError, match="modified"):
        load_task(run.task_dir, name=task.name, frozen=run.dir)


def test_device_priority_and_occupancy(tmp_path, plugin, monkeypatch):
    from forgekernel.hardware.api import DeviceUnavailableError
    from forgekernel.hardware.manager import check_environment, check_inventory

    (tmp_path / "local.env").write_text("FK_GPU=4\n")
    assert select_device("example", load_machine(tmp_path, environ={})) == "board-001"
    assert select_device("example", load_machine(tmp_path, environ={"FK_DEVICE": "A"})) == "A"
    with pytest.raises(ValueError, match="conflicting"):
        select_device("example", load_machine(tmp_path, environ={"FK_DEVICE": "A", "FK_GPU": "3"}))
    row = dict(id=3, available=True, busy_pids=[])
    assert "3" in check_inventory([row])
    for rows in (
        [row, dict(row, id="3")],
        [dict(row, id=True)],
        [dict(row, busy_pids=[1])],
        [dict(row, available=1)],
        [dict(row, busy_pids=[False])],
    ):
        with pytest.raises(ValueError):
            check_inventory(rows)
    for key in ("FK_REF_KEY", "PYTHONPATH", "PATH", "TASK_TIMEOUT", "BAD=NAME", "LD_PRELOAD"):
        with pytest.raises(ValueError):
            check_environment({key: "x"})
    manager = HardwareManager("example")
    manager.cfg["queue_seconds"] = 0
    plan, _ = manager.resolve("python", "v1", freeze=True)
    busy = check_inventory([dict(row, available=False)])
    monkeypatch.setattr(manager, "inventory", lambda *a: busy)
    with pytest.raises(DeviceUnavailableError):
        with manager.prepare_job(plan, "3", tmp_path):
            pytest.fail("occupied device")
    changed = iter([busy, check_inventory([dict(row, resource_id="other")])])
    monkeypatch.setattr(manager, "inventory", lambda *a: next(changed))
    with pytest.raises(ValueError, match="identity changed"):
        with manager.prepare_job(plan, "3", tmp_path):
            pytest.fail("rebound device")


def test_paired_windows_and_coverage():
    from forgekernel.hardware.receipts import ORDER, paired_performance

    keys = [["small", "a"], ["large", "a"], ["large", "b"]]
    rows = [
        dict(
            shape=s,
            group=g,
            order=ORDER,
            passed=True,
            device_ms=[1, v, v, 3],
            e2e_ms=[3, 1, 2, 8],
            host_enqueue_ms=[0] * 4,
        )
        for (s, g), v in zip(keys, (1, 4, 4))
    ]
    perf = paired_performance(keys, rows)
    assert perf["vs_ref_device"] == pytest.approx(1)
    assert perf["vs_ref"] == pytest.approx(3)
    for invalid in (
        rows[:-1],
        rows + [rows[0]],
        rows[:2] + [rows[0]],
        [dict(rows[0], order=ORDER[::-1][1:])] + rows[1:],
        [dict(rows[0], device_ms=[1, True, 1, 1])] + rows[1:],
        [dict(rows[0], e2e_ms=[1, 2, float("inf"), 1])] + rows[1:],
    ):
        with pytest.raises(ValueError):
            paired_performance(keys, invalid)


def test_version_and_paths(plugin, tmp_path):
    from forgekernel.hardware.shared import artifact, descriptor, read

    schema_dir = Path(__file__).resolve().parents[1] / "src/forgekernel/hardware/schemas/v1"
    good = read(schema_dir / "valid.json")
    descriptor(good, "example")
    for invalid in (
        dict(good, api_major=True),
        dict(good, min_core_minor=1),
        dict(good, targets=good["targets"] * 2),
        read(schema_dir / "invalid.json"),
    ):
        with pytest.raises(ValueError):
            descriptor(invalid, "example")
    directory = tmp_path / "artifacts"
    directory.mkdir()
    (directory / "link").symlink_to(plugin)
    with pytest.raises(ValueError):
        artifact(directory, "link")
    manager = HardwareManager("example")
    plugin.write_text(plugin.read_text().replace("{{INPUT_NAMES}}", "{{UNKNOWN}}"))
    with pytest.raises(ValueError, match="placeholder"):
        manager.resolve("native", "v1")


@pytest.mark.parametrize(
    "old, new, error",
    [
        ("prompts/recipe.md", "kb/recipe.md", "missing or empty.*prompts/recipe.md"),
        ("Fixture diagnosis for {TARGET_MS}.", "  ", "missing or empty.*diagnose_prompt.md"),
        ("prompts/student.md", "prompts/stray.md", "unsupported prompt resource"),
        ("{KERNEL_FILE}", "{ORACLE}", "student_prompt.md cannot reference"),
    ],
)
def test_provider_template_validation(plugin, old, new, error):
    plugin.write_text(plugin.read_text().replace(old, new))
    with pytest.raises(ValueError, match=error):
        HardwareManager("example").resolve("python", "v1")


def test_clock_context_is_scoped():
    from test_template_timing import FakeGpu, _fake_torch, load_timing

    cuda, other = FakeGpu(0.1), FakeGpu(0.4)
    timing = load_timing(cuda)
    with timing.use_runtime(_fake_torch(other).cuda):
        assert timing.measure_windows(other.call)["device_median_ms"] == pytest.approx(0.4)
    assert timing.measure_windows(cuda.call)["device_median_ms"] == pytest.approx(0.1)


def test_offline_export_uses_confirmed_bytes(tmp_path, plugin, monkeypatch):
    """Exercise decision logic with in-memory receipt doubles. Never publish test scores."""
    from forgekernel.hardware import receipts
    from forgekernel.hardware.shared import sha

    run = runs.new_run(load_task(task_dir(tmp_path)), root=tmp_path / "runs")
    op = run.operators_dir / run.task_name
    op.mkdir(parents=True)
    run.ws.mkdir()
    code = b"def run(x): return x+x\r\n"
    (run.ws / "kernel.py").write_bytes(code)
    taskcard._git_init(run.ws, "source")
    commit = subprocess.check_output(
        ["git", "-C", str(run.ws), "rev-parse", "HEAD"], text=True
    ).strip()
    plugin.unlink()
    task = load_task(run.task_dir, name=run.task_name, frozen=run.dir)
    # The uncommitted workspace, archived ratio, and old reference never determine the result.
    (run.ws / "kernel.py").write_text("raise AssertionError()")
    (op / "arch_baseline.json").write_text('{"ms_device":900}')
    path = op / "best_confirmation.json"
    confirmation = dict(
        sha=commit,
        kernel_sha256=sha(code),
        state="confirmed",
        correctness_monitor=dict(
            sha=commit,
            status="ok",
            job="4",
            complete=True,
            profiles=task.hardware_plan["monitor_profiles"],
        ),
        window="device",
        median_ratio=900,
        median_ms=1,
        jobs=[dict(job=str(n)) for n in range(3)],
    )
    path.write_text(json.dumps(confirmation))

    def receipt(tree, job):
        assert tree == op
        if job == "4":
            from forgekernel import monitor

            profiles = task.hardware_plan["monitor_profiles"]
            return dict(
                mode=monitor.job_mode(profiles, "kernel.py"),
                kernel_sha256=sha(code),
                simulated=False,
                monitor=dict(
                    kernel_file="kernel.py",
                    complete=True,
                    profiles=[dict(profile=p, rc=0, card_pass=True) for p in profiles],
                ),
            )
        return dict(
            mode="all",
            simulated=False,
            kernel_sha256=sha(code),
            correctness={"pass": True},
            performance=dict(
                device_median_ms=1,
                ref_device_ms=1,
                workloads=[],
                vs_ref_device=[1, 1.1, 2][int(job)],
            ),
        )

    monkeypatch.setattr(receipts, "read_receipt", receipt)
    from forgekernel import monitor

    (op / monitor.LEDGER).write_text(
        json.dumps(
            dict(
                sha=commit,
                trigger="finish",
                job="4",
                status="ok",
                result=receipt(op, "4")["monitor"],
            )
        )
        + "\n"
    )
    assert not launch.confirmed_at_target(run, task)
    assert launch.best_of(run, task)["speedup"] == 1.1
    out = tmp_path / "out.py"
    assert launch.cmd_export([str(run.dir), "--out", str(out)]) == 0
    assert out.read_bytes() == code
    path.write_text(json.dumps(dict(confirmation, correctness_monitor={"status": "alarm"})))
    assert launch.best_of(run, task) is None
    path.write_text(json.dumps(dict(confirmation, jobs=[dict(job="1")] * 3)))
    assert launch.best_of(run, task) is None
    path.write_text(json.dumps(confirmation))
    for change in (
        dict(simulated=True),
        dict(mode="profile"),
        dict(kernel_sha256="bad"),
        dict(correctness={"pass": False}),
    ):
        monkeypatch.setattr(receipts, "read_receipt", lambda op, j: dict(receipt(op, j), **change))
        assert launch.best_of(run, task) is None


def test_entry_point_conflict_does_not_import_plugins(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from forgekernel.hardware import registry

    monkeypatch.setattr("forgekernel.paths.global_config_dir", lambda: tmp_path)
    points = [
        SimpleNamespace(
            name="example",
            dist=SimpleNamespace(name=name, version="1"),
            value="unimportable:factory",
        )
        for name in ("dist_a", "dist_b")
    ]
    monkeypatch.setattr(registry.metadata, "entry_points", lambda **kwargs: points)
    assert registry.discover()["example"] == ["dist_a 1", "dist_b 1"]
    with pytest.raises(ValueError, match="dist_a 1, dist_b 1"):
        registry.load(registry.factory_spec("example", {}, "provider"))
    with pytest.raises(ValueError, match="reserved"):
        registry.config("nvidia")


def test_optional_knowledge_and_profile_channels(tmp_path):
    from types import SimpleNamespace

    from forgekernel.loop import driver, lang_mode
    from forgekernel.loop.harvest import plugin_changes

    target = dict(hardware="example", language="cuda", arch="v1")
    language = lang_mode.ExecutionTarget.from_plan(
        dict(target=target, capabilities={"kernel_file": "kernel.src", "build": "native"}), tmp_path
    )
    assert not lang_mode.is_cuda(language)
    assert not lang_mode.language_problem(language, "kernel.src")
    assert lang_mode.language_problem(language, "kernel.py")
    ctx = SimpleNamespace(language=language, ncu_available=False)
    assert driver._ncu_profiler(ctx, "main", correctness=True) == {}
    path = Path(lang_mode.kb_root_name(language)) / "v1/recipe.md"
    path.parent.mkdir(parents=True)
    path.write_text("recipe")
    root, changes = plugin_changes(language.root, "v1")
    assert root / changes[0].path == path
