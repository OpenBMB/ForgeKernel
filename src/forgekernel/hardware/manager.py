"""Resolve trusted factories, freeze a target and allocate one physical device."""

from __future__ import annotations

import contextlib
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import registry
from .api import AGENT_TEMPLATES, DeviceUnavailableError, RuntimeInitError, from_diagnostic
from .shared import (
    digest,
    fields,
    read,
    require,
    sha,
    string,
    target_capabilities,
    write,
)

BRIDGE = Path(__file__).with_name("bridge.py")
PLAN = "hardware-plan.json"
ENVIRONMENT = "hardware/environment.json"
CONTRACT = "evaluation-contract.json"


def _device(layer):
    values = {layer.get(k) for k in ("FK_DEVICE", "FK_GPU") if layer.get(k)}
    require(len(values) <= 1, "conflicting FK_DEVICE and FK_GPU")
    return next(iter(values), None)


def select_device(name, machine):
    cfg = registry.config(name)
    return _device(machine.device_overrides) or cfg.get("device") or _device(machine.env) or "0"


def check_inventory(rows):
    require(isinstance(rows, list), "expected a list of devices")
    devices = {}
    for row in rows:
        fields(row, "id available busy_pids")
        key = row["id"]
        if type(key) is int and key >= 0:
            key = str(key)
        require(string(key) and key not in devices, "invalid or duplicate device ID")
        pids = row["busy_pids"]
        require(
            type(row["available"]) is bool
            and isinstance(pids, list)
            and all(type(pid) is int and pid > 0 for pid in pids)
            and not (row["available"] and pids),
            "invalid occupancy",
        )
        for k in ("arch", "name"):
            if k in row:
                require(string(row[k]), "invalid device " + k)
        for k in ("memory_total_bytes", "memory_used_bytes"):
            if k in row:
                require(type(row[k]) is int and row[k] >= 0, "invalid " + k)
        rid = row.get("resource_id", key)
        require(string(rid), "invalid physical resource ID")
        devices[key] = dict(row, id=key, resource_id=rid)
    return devices


def runtime_environment():
    """Start workers without the controller's model credentials or Python hooks."""
    allowed = {
        "HOME",
        "LANG",
        "LC_ALL",
        "TMPDIR",
        "PATH",
        "USER",
        "SHELL",
        "VIRTUAL_ENV",
        "LD_LIBRARY_PATH",
        "XDG_CACHE_HOME",
        "OMP_NUM_THREADS",
    }
    return {k: v for k, v in os.environ.items() if k in allowed}


def check_environment(env):
    require(isinstance(env, dict), "expected device environment")
    for k, v in env.items():
        require(
            isinstance(k, str)
            and re.fullmatch("[A-Za-z_][A-Za-z0-9_]*", k)
            and not k.startswith(("FK_", "FORGEKERNEL_", "PYTHON", "LD_", "BASH", "LB_"))
            and not k.endswith("_REF_KEY")
            and k not in {"TASK_TIMEOUT", "PATH", "ENV", "SHELLOPTS"}
            and isinstance(v, str)
            and "\0" not in v,
            "invalid device environment",
        )
    return env


def resource_hash(resources):
    return digest(sorted([k, sha(v.encode())] for k, v in resources.items()))


def load_plan(folder, *, record=None):
    if record is None:
        record = read(folder / "run.json")
    plan = read(folder / PLAN)
    require(
        isinstance(plan, dict) and record.get("hardware_plan_sha256") == digest(plan),
        "missing or modified hardware plan",
    )
    require(
        record.get("hardware_protocol") == plan.get("protocol") == {"major": 1, "minor": 0},
        "inconsistent or unsupported hardware protocol",
    )
    target = fields(plan["target"], "hardware language arch")
    require(
        all(string(target[key]) for key in ("hardware", "arch", "language"))
        and target["hardware"] != "nvidia",
        "invalid plugin target",
    )
    return plan


def check_templates(resources):
    missing = [path for path in AGENT_TEMPLATES if not resources.get(path, "").strip()]
    require(not missing, "missing or empty plugin templates: " + ", ".join(missing))
    require(
        "{ORACLE}" not in resources["prompts/student_prompt.md"],
        "prompts/student_prompt.md cannot reference {ORACLE}",
    )


def resources_for(folder, plan, *, offline=False):
    root = folder / "hardware/resources"
    resources = {
        p.relative_to(root).as_posix(): p.read_bytes().decode()
        for p in root.rglob("*")
        if p.is_file()
    }
    require(resource_hash(resources) == plan["resources_sha256"], "hardware resources changed")
    # Export verifies the original snapshot without rendering any agent prompts.
    if not offline:
        check_templates(resources)
    return resources


class HardwareManager:
    discover = staticmethod(registry.discover)

    def __init__(self, name):
        self.name = name
        self.cfg = registry.config(name)
        self.python = self.cfg.get("worker_python") or shutil.which("python3")
        self.provider = registry.factory_spec(name, self.cfg, "provider")
        self.worker = registry.factory_spec(name, self.cfg, "worker")

    def _rpc(self, op, *, worker=False, env=None, **params):
        python = self.python if worker else sys.executable
        require(python and Path(python).is_absolute(), "expected absolute Python interpreter")
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "in", Path(tmp) / "out"
            write(src, dict(spec=self.worker if worker else self.provider, op=op, **params))
            cwd = params["binding"]["job_dir"] if op == "preflight" else tmp
            try:
                proc = subprocess.Popen(
                    [python, "-I", str(BRIDGE), str(src), str(dst)],
                    cwd=cwd,
                    env=runtime_environment() if env is None else env,
                    start_new_session=True,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                try:
                    proc.wait(timeout=60 if op == "preflight" else 20)
                except BaseException:
                    from forgekernel.submit.direct import _kill_session

                    _kill_session(proc)
                    raise
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise RuntimeInitError(f"{self.name} {op}: {exc}") from exc
            require(dst.is_file(), f"{self.name} {op}: bridge failed (rc {proc.returncode})")
            result = read(dst)
            if "error" in result:
                diag = result["error"]
                raise from_diagnostic(dict(diag, message=f"{self.name} {op}: {diag['message']}"))
            require(proc.returncode == 0, "hardware probe failed")
            return result

    def inventory(self, expected=None):
        return check_inventory(self._rpc("inventory", expected=expected)["data"])

    def resolve(
        self, language, arch, *, freeze=False, timing="device", confirm_jobs=3, objective=None
    ):
        from .shared import NAME

        require(
            all(isinstance(v, str) and NAME.fullmatch(v) for v in (language, arch)),
            "invalid hardware target",
        )
        target = dict(hardware=self.name, language=language, arch=arch)
        info = self._rpc("resolve", target=target)
        desc = info["descriptor"]
        cap = target_capabilities(desc, target)
        resources = info["data"]["resources"]
        instructions = info["data"]["instructions"]
        require(
            isinstance(instructions, str) and len(instructions) <= 32768, "invalid instructions"
        )
        for path in resources:
            require(
                re.fullmatch(r"stub\.txt|prompts/[\w.-]+\.md|kb/(?:[\w-]+/)*[\w.-]+\.md", path)
                and ".." not in path,
                "invalid resource path",
            )
            if path.startswith("prompts/"):
                require(
                    path in AGENT_TEMPLATES
                    or path in {"prompts/judge.md", "prompts/student.md", "prompts/teacher.md"},
                    f"unsupported prompt resource: {path}",
                )
        require(resources.get("kb/index.md", "").strip(), "missing kb/index.md")
        require(
            cap["build"] != "native" or resources.get("stub.txt", "").strip(),
            "missing native stub.txt",
        )
        check_templates(resources)
        stub = resources.get("stub.txt", "")
        for token in re.findall(r"{{(.*?)}}", stub, flags=re.DOTALL):
            require(
                token in {"TASK_NAME", "INPUT_NAMES", "SIGNATURE_JSON"}, "unknown stub placeholder"
            )
        require(timing in ("device", "e2e"), "unsupported timing window")
        resources["instructions.txt"] = instructions
        require(type(confirm_jobs) is int and confirm_jobs > 0, "confirm_jobs must be positive")
        from forgekernel.monitor import DEFAULT_PROFILES

        plan = dict(
            schema_version=1,
            protocol=dict(major=1, minor=0),
            target=target,
            capabilities=cap,
            mode="source",
            simulation=self.cfg.get("simulation", False),
            gate_window=timing,
            objective=objective,
            monitor_policy="best",
            monitor_profiles=list(DEFAULT_PROFILES),
            max_extra_jobs=2,
            comparison_policy="paired_required",
            confirm_jobs=confirm_jobs,
            release=desc["release"],
            provider_sha256=info["fingerprint"],
            resources_sha256=resource_hash(resources),
            build_options_sha256=digest([self.provider["options"], self.worker["options"]]),
        )
        if freeze:
            info = self._rpc("describe", worker=True)
            worker = info["descriptor"]
            other = target_capabilities(worker, target)
            require(worker["release"] == desc["release"], "worker and provider releases differ")
            for key in ("kernel_file", "build", "artifact_type", "tensor_abi"):
                require(other[key] == cap[key], f"worker mismatch: {key}")
            cap["profiles"] = sorted(set(cap["profiles"]) & set(other["profiles"]))
            plan.update(
                worker_sha256=info["fingerprint"],
                worker_descriptor=worker,
                dependencies=info["dependencies"],
            )
        return plan, resources

    def verify(self, plan):
        t = plan["target"]
        current, _ = self.resolve(
            t["language"],
            t["arch"],
            freeze=True,
            timing=plan["gate_window"],
            confirm_jobs=plan["confirm_jobs"],
            objective=plan["objective"],
        )
        if "task_defaults" in plan:
            current["task_defaults"] = plan["task_defaults"]
        require(
            digest(current) == digest(plan),
            "hardware plan changed, restore the plugin or create a new run",
        )

    @contextlib.contextmanager
    def prepare_job(self, plan, device, directory):
        from forgekernel.submit.direct import gpu_lock

        expected = plan["provider_sha256"]
        before = self.inventory(expected).get(device)
        if not before:
            raise DeviceUnavailableError(f"missing device {device}")
        rid = before["resource_id"]
        domain = self.cfg.get("resource_domain", self.name)
        lock = "-" + digest([domain, rid])
        if domain == "nvidia":
            lock = self.cfg.get("nvidia_indices", {}).get(device)
            require(
                isinstance(lock, str) and lock.isascii() and lock.isdigit(),
                "shared NVIDIA lock requires a mapped index",
            )
        timeout = self.cfg.get("queue_seconds", 30)
        require(type(timeout) is int and timeout >= 0, "invalid queue_seconds")
        deadline = time.monotonic() + timeout
        while True:
            with gpu_lock(lock, poll_s=0.2, deadline=deadline):
                row = self.inventory(expected).get(device)
                require(row and row["resource_id"] == rid, "device identity changed under lock")
                require(
                    row.get("arch", plan["target"]["arch"]) == plan["target"]["arch"],
                    "selected device does not match target arch",
                )
                if row["available"]:
                    env = self._rpc("environment", id=device, expected=expected)["data"]
                    binding = dict(
                        target=plan["target"],
                        physical_id=device,
                        resource_id=rid,
                        job_dir=str(directory.resolve()),
                        protocol=plan["protocol"],
                        capabilities=plan["capabilities"],
                    )
                    yield (
                        dict(
                            spec=self.worker,
                            binding=binding,
                            expected=plan["worker_sha256"],
                            descriptor=plan["worker_descriptor"],
                            dependencies=plan["dependencies"],
                            simulation=plan["simulation"],
                        ),
                        check_environment(env),
                    )
                    return
            if time.monotonic() >= deadline:
                raise DeviceUnavailableError(f"{device} is busy", retryable=True)
            time.sleep(0.25)

    def preflight(self, plan, device, folder=None, *, test=False):
        self.verify(plan)
        identity = dict(
            operator="@preflight", job_id=str(time.time_ns()), attempt_id=secrets.token_hex(8)
        )
        archive = None
        if folder:
            identity["run_id"] = read(folder / "run.json")["id"]
            archive = (
                folder / "hardware/jobs/@preflight" / identity["job_id"] / identity["attempt_id"]
            )
            payload = digest([sha(p.read_bytes()) for p in sorted(BRIDGE.parent.glob("*.py"))])
            request = dict(
                identity=identity,
                mode="preflight",
                plan_sha256=digest(plan),
                payload_sha256=payload,
                physical_id=device,
                timeout_s=60,
            )
            write(archive / "request.json", request)
        try:
            with tempfile.TemporaryDirectory() as work:
                with self.prepare_job(plan, device, Path(work)) as (req, env):
                    req.pop("spec")
                    result = self._rpc(
                        "preflight",
                        worker=True,
                        test=test,
                        env={**runtime_environment(), **env},
                        **req,
                    )
            fingerprint = {
                "host": socket.gethostname(),
                "runtime": result["runtime"],
                "python": result["python"],
                "simulated": result["simulated"],
            }
            state = dict(
                fingerprint=fingerprint, profiles=result["data"], simulated=result["simulated"]
            )
            if test:
                state["checks"] = result["checks"]
            if folder:
                path = folder / ENVIRONMENT
                frozen = read(folder / "run.json").get("environment_sha256")
                if frozen:
                    require(
                        path.exists() and frozen == digest(fingerprint),
                        "hardware environment changed",
                    )
                if path.exists():
                    require(
                        read(path)["fingerprint"] == fingerprint, "hardware environment changed"
                    )
                write(archive / "preflight.json", dict(state, request_sha256=digest(request)))
                write(
                    archive / "manifest.json",
                    dict(
                        identity=identity,
                        files={p.name: sha(p.read_bytes()) for p in archive.iterdir()},
                    ),
                )
                write(path, state)
                from forgekernel.runs import open_run

                open_run(folder).update(environment_sha256=digest(fingerprint))
            return state
        except Exception as exc:
            if archive:
                write(
                    archive / "diagnostics.json",
                    getattr(
                        exc,
                        "hardware_diagnostic",
                        dict(
                            stage="preflight", code="ENVIRONMENT", message=str(exc), retryable=False
                        ),
                    ),
                )
            raise
