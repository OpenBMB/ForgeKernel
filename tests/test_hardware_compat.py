"""Compatibility of the hardware extension with pre-plugin runs and jobs."""

import inspect
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

import test_direct_delivery as delivery
import test_hardware as fixtures
import test_launch as legacy
from forgekernel import launch, monitor, runs, task, taskcard
from forgekernel.loop import cli, driver
from forgekernel.monitor.runtime import run as monitor_runtime
from forgekernel.submit import direct, jobs, load_config

plugin = fixtures.plugin
repo = legacy.repo


def global_settings(tmp_path, monkeypatch):
    settings = tmp_path / "settings"
    settings.mkdir()
    for name in task.GLOBAL_FILES:
        shutil.copy(task.global_config_dir() / name, settings)
    monkeypatch.setattr(task, "global_config_dir", lambda: settings)
    return settings / "loop.toml"


@pytest.mark.parametrize(
    "language,arch", [("cuda", "sm100"), ("cutedsl", "sm90"), ("cutedsl", "sm100")]
)
@pytest.mark.parametrize("mode", ["source", "blackbox", "generate"])
def test_legacy_run_round_trip(repo, monkeypatch, language, arch, mode):
    """A legacy snapshot, card and confirmation have no platform or plan fields."""
    spec = legacy.TASK_TOML if mode == "generate" else legacy.REF_TOML
    if mode == "blackbox":
        spec += "blackbox = true\n"
    spec = spec.replace("cutedsl", language).replace("sm100", arch)
    run, original, check = legacy._run_with_check(repo, toml=spec)
    assert original.mode == mode
    machine = legacy.load_machine(repo, environ={})
    card = taskcard.write_card(run, original, check, machine)
    if original.reference:
        taskcard.seal_reference(run, original, card)
    taskcard.set_tolerance(card, {"y": 2e-6}, "test")
    taskcard.write_loop_toml(run, original, card, deny=[])
    taskcard.clone_workspace(card, run.ws)
    run.update(status="done", judge_written=True, tolerance_frozen=True, target_met=True)
    assert "hardware_protocol" not in run.record()
    assert "hardware_plan_sha256" not in run.record()
    assert "hardware" not in (card / "submit.toml").read_text()
    kernel = run.ws / taskcard.kernel_file(original)
    source = kernel.read_bytes()
    commit = legacy._git(run.ws, "rev-parse", "HEAD").strip()
    (card / "best_confirmation.json").write_text(
        json.dumps(dict(sha=commit, window="device", median_ms=0.1, median_ratio=1.3))
    )
    # Neither a stray plan nor global defaults can reclassify a legacy task.
    (run.dir / "hardware-plan.json").write_text("not a plan")
    with global_settings(repo, monkeypatch).open("a") as config:
        config.write('\n[task]\nhardware = "example"\n')
    assert task.load_task(run.task_dir, name=run.task_name).hardware == "nvidia"
    assert load_config(original.name, run.dir).cluster == "local"
    seen = []
    monkeypatch.setattr(cli, "main", legacy._loop_ends(seen.append))
    monkeypatch.setattr(launch, "write_judge", lambda *a, **kw: pytest.fail("unexpected judge"))
    monkeypatch.setattr(launch, "calibrate", lambda *a, **kw: pytest.fail("unexpected calibration"))
    assert launch.cmd_status([str(run.dir)]) == 0
    assert launch.cmd_run([str(run.dir)]) == 0
    assert "--allow-preexisting-artifacts" in seen[-1]
    assert run.record()["target_met"] is True
    output = repo / "export"
    assert launch.cmd_export([str(run.dir), "--out", str(output)]) == 0
    assert output.read_bytes() == source


@pytest.mark.parametrize("command", [launch.cmd_run, launch.cmd_harvest])
def test_config_error_preserves_confirmation(repo, monkeypatch, command):
    run, _, _ = legacy._run_with_check(repo)
    before = run.update(status="done", stop="target", target_met=True, loop_rc=0)
    global_settings(repo, monkeypatch).write_text("[target\n")
    assert command([str(run.dir)]) == 2
    assert run.record() == before


@pytest.mark.parametrize("rc", [0, 2])
def test_harvest_does_not_rejudge_run(repo, monkeypatch, rc):
    run, _, _ = legacy._run_with_check(repo)
    before = run.update(status="done", stop="target", target_met=True, loop_rc=0)
    seen = []
    monkeypatch.setattr(cli, "main", lambda args: seen.append(args) or rc)
    monkeypatch.setattr(launch, "probe_ncu", lambda *a: pytest.fail("unexpected hardware probe"))
    assert launch.cmd_harvest([str(run.dir)]) == rc
    assert "--harvest-only" in seen[0]
    assert run.record() == before


def test_legacy_monitor_ignores_worker_output(tmp_path, monkeypatch, capsys):
    path = tmp_path / "unrelated.json"
    path.write_text("preserve this file")
    monkeypatch.setenv("FK_HW_OUTPUT", str(path))
    monkeypatch.setattr(monitor_runtime, "ROOT", str(tmp_path))
    (tmp_path / "gpu_entry.sh").write_text(
        """echo '=== JSON ==='
echo '{"correctness":{"pass":true}}'
"""
    )
    assert monitor_runtime.main(["--profiles", "base", "--budget-s", "120"]) == 0
    assert monitor.classify(monitor.parse_log(capsys.readouterr().out))["status"] == "ok"
    assert path.read_text() == "preserve this file"


@pytest.mark.parametrize("channel", ["local", "ssh"])
def test_legacy_job_environment_and_logs(tmp_path, monkeypatch, channel):
    monkeypatch.setenv(direct.LOCK_DIR_ENV, str(tmp_path / "locks"))
    for key in direct._WORKER_ENV:
        monkeypatch.setenv(key, "inherited")
    env = "".join(f'{key}="configured"\n' for key in direct._WORKER_ENV)
    setup = tmp_path / "remote.env"
    setup.write_text("export FK_HW_OUTPUT=remote\n")
    card = delivery._op(
        tmp_path,
        delivery=channel,
        env=env,
        entry='env | grep "^FK_HW_" && exit 1\necho "gpu=$CUDA_VISIBLE_DEVICES"\n',
        exec_table=f'gpu="2"\nhost="test"\nworkdir="{tmp_path}"\nenv_file="{setup}"\n',
    )
    (tmp_path / "hardware-plan.json").write_text("{}")
    cfg = load_config("op", base_dir=tmp_path)
    if channel == "ssh":
        # Run the generated shell command locally, with the same environment file.
        tree = Path(direct.remote_tree(cfg))
        tree.mkdir(parents=True, exist_ok=True)
        shutil.copy(card / "gpu_entry.sh", tree)
        cmd = direct.DirectRunner(cfg)._exec_cmd("perf")
        text = subprocess.check_output(["bash", "-c", cmd], text=True)
    else:
        with (tmp_path / "job").open("w") as log:
            assert direct.DirectRunner(cfg).run_mode("main", "perf", log) == jobs.STATUS_SUCCEEDED
        text = (tmp_path / "job").read_text()
    assert "gpu=2" in text and "FK_HW_" not in text
    assert os.environ["FK_HW_OUTPUT"] == "inherited"
    job = jobs.alloc_job_id(card)
    jobs.log_path(card, job).write_text(text)
    jobs.result_path(card, job).write_text(json.dumps({"status": jobs.STATUS_SUCCEEDED}))
    assert jobs.job_log(card, job) == text


def test_loop_context_preserves_positional_arguments():
    sig = inspect.signature(driver.LoopContext)
    params = list(sig.parameters.values())
    assert params[42].name == "ncu_retries"
    for name in ("ncu_available", "hardware_profiles", "hardware_prompts", "paired_absolute_target"):
        assert sig.parameters[name].kind == inspect.Parameter.KEYWORD_ONLY


def test_external_run_requires_consistent_declarations(tmp_path, plugin):
    run = runs.new_run(task.load_task(fixtures.task_dir(tmp_path)), root=tmp_path / "runs")
    with pytest.raises(ValueError, match="does not match"):
        runs.hardware_plan(run.dir, declared="nvidia")
    protocol = run.record()["hardware_protocol"]
    run.update(hardware_protocol={"major": 99, "minor": 0})
    with pytest.raises(task.TaskError, match="protocol"):
        task.load_task(run.task_dir, name=run.task_name, frozen=run.dir)
    run.update(hardware_protocol=protocol)
    (run.dir / "hardware-plan.json").unlink()
    with pytest.raises(task.TaskError, match="missing"):
        task.load_task(run.task_dir, name=run.task_name, frozen=run.dir)
    assert launch.cmd_status([str(run.dir)]) == 2


def test_external_preflight_failure_keeps_previous_result(tmp_path, plugin, monkeypatch):
    machine = legacy.load_machine(tmp_path, environ={})
    src = task.load_task(fixtures.task_dir(tmp_path))
    run = runs.new_run(src, root=tmp_path / "runs", machine=machine)
    before = run.update(status="done", target_met=True, confirmation="confirmed", loop_rc=0)
    plugin.write_text(plugin.read_text() + "\n# incompatible change\n")
    monkeypatch.setattr(launch, "_drive", lambda *a, **kw: pytest.fail("preflight bypassed"))
    assert launch.drive(run, machine, resuming=True) == 2
    assert run.record() == before
    assert "hardware plan changed" in run.log.read_text()
