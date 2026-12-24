"""Runs: one directory per run of a task (``.artifacts/<task>_<id>/``, as in ForgeTrain).

::

    .artifacts/<task>_<id>/
      run.json      what was launched: the task, its snapshot digest, the harness commit,
                    the machine, the run's status
      task/         the task as it was at launch (every later step reads this copy)
      operators/    the trees the loop works on: the student's, the reference's
      ws/           the student's workspace
      run.log       the run's output

A new run never inherits anything from an earlier one; resuming a run reads its own
directory only. The directory is not under version control.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
import subprocess
import time
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from forgekernel.paths import repo_root

RUNS_ENV = "FORGEKERNEL_RUNS_DIR"
RUNS_DIR = ".artifacts"
RUN_FILE = "run.json"
SNAPSHOT_DIR = "task"
_SNAPSHOT_IGNORE = shutil.ignore_patterns(".git", "__pycache__", "*.pyc", ".DS_Store")

STATUS_CREATED = "created"
STATUS_RUNNING = "running"
STATUS_STOPPED = "stopped"
STATUS_DONE = "done"
STATUS_FAILED = "failed"


class RunError(ValueError):
    pass


def hardware_plan(folder: Path, *, declared: str | None = None) -> dict:
    """Resolve a run's frozen target. Standalone cards and legacy runs default to NVIDIA.

    Only a run record can designate a plugin run. A stray plan file is inert, while
    a partial declaration or a conflicting task/card must fail before dispatch.
    """
    try:
        record = json.loads((folder / RUN_FILE).read_text(encoding="utf-8"))
    except FileNotFoundError:
        record = {}
    if not isinstance(record, dict):
        raise RunError("invalid run record")
    if "hardware_protocol" not in record and "hardware_plan_sha256" not in record:
        if declared not in (None, "nvidia"):
            raise RunError("missing frozen hardware plan")
        return {}

    from forgekernel.hardware.manager import load_plan
    try:
        plan = load_plan(folder, record=record)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise RunError(f"missing or modified hardware plan: {exc}") from exc
    if declared is not None and plan["target"]["hardware"] != declared:
        raise RunError("hardware does not match the frozen plan")
    return plan


def runs_root() -> Path:
    env = os.environ.get(RUNS_ENV, "").strip()
    return Path(env).expanduser().resolve() if env else repo_root() / RUNS_DIR


@dataclass(frozen=True)
class Run:
    dir: Path
    task_name: str
    id: str

    @property
    def name(self) -> str:
        return self.dir.name

    @property
    def task_dir(self) -> Path:
        return self.dir / SNAPSHOT_DIR

    @property
    def operators_dir(self) -> Path:
        return self.dir / "operators"

    @property
    def ws(self) -> Path:
        return self.dir / "ws"

    @property
    def log(self) -> Path:
        return self.dir / "run.log"

    def record(self) -> dict:
        return json.loads((self.dir / RUN_FILE).read_text(encoding="utf-8"))

    def update(self, **fields) -> dict:
        rec = self.record()
        rec.update(fields)
        rec["updated"] = _now()
        _write_json(self.dir / RUN_FILE, rec)
        return rec


def snapshot_digest(d: Path) -> str:
    """sha256 over the snapshot's relative paths and bytes, in path order."""
    h = hashlib.sha256()
    for p in sorted(x for x in Path(d).rglob("*") if x.is_file()):
        h.update(str(p.relative_to(d)).encode())
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def new_run(task, *, root: Path | None = None, machine=None, now=time.time) -> Run:
    """Create ``<root>/<task>_<id>/`` with the task snapshotted into it."""
    root = Path(root) if root is not None else runs_root()
    root.mkdir(parents=True, exist_ok=True)
    external = getattr(task, "hardware", "nvidia") != "nvidia"
    if external:
        from forgekernel.hardware.manager import HardwareManager
        if machine and machine.delivery != "local":
            raise RunError("hardware plugins require local delivery")
        plan, resources = HardwareManager(task.hardware).resolve(
            task.language, task.arch, freeze=True, timing=task.target.timing,
            objective=asdict(task.target))
        # Export can reconstruct a task even if the model configuration has been removed.
        plan["task_defaults"] = dict(budget=asdict(task.budget),
                                     teacher=asdict(task.teacher), student=asdict(task.student))
        with tempfile.TemporaryDirectory(dir=root, prefix=".staging-") as stage:
            run = _create_run(task, Path(stage), machine, now, plan, resources)
            final = root / run.name
            run.dir.rename(final)
            return Run(dir=final, task_name=task.name, id=run.id)
    return _create_run(task, root, machine, now)


def _create_run(task, root, machine, now, plan=None, resources=None):
    stamp = time.strftime("%y%m%d-%H%M%S", time.localtime(now()))
    for _ in range(8):
        rid = f"{stamp}-{secrets.token_hex(2)}"
        d = root / f"{task.name}_{rid}"
        try:
            d.mkdir()
            break
        except FileExistsError:
            continue
    else:
        raise RunError(f"could not allocate a run directory under {root}")
    shutil.copytree(task.dir, d / SNAPSHOT_DIR, ignore=_SNAPSHOT_IGNORE)
    rec = {
        "task": task.name,
        "task_source": str(task.dir),
        "id": rid,
        "created": _now(),
        "updated": _now(),
        "snapshot_sha256": snapshot_digest(d / SNAPSHOT_DIR),
        "forgekernel_commit": _harness_commit(),
        "machine": ({"delivery": machine.delivery, "gpu": machine.gpu,
                     "host": machine.remote_host or None} if machine is not None else None),
        "status": STATUS_CREATED,
    }
    if plan:
        from forgekernel.hardware.manager import PLAN, select_device
        from forgekernel.hardware.shared import digest, write
        rec["hardware_protocol"] = plan["protocol"]
        rec["hardware_plan_sha256"] = digest(plan)
        if machine:
            rec["machine"]["gpu"] = select_device(task.hardware, machine)
        write(d / PLAN, plan)
        for name, content in resources.items():
            path = d / "hardware/resources" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content.encode())
            path.chmod(0o444)
        knowledge = d / "hardware/knowledge"
        shutil.copytree(d / "hardware/resources/kb", knowledge / "hw_kb" / task.arch)
        shutil.copyfile(d / "hardware/resources/prompts/recipe.md", knowledge / "hw_kb/TEMPLATE.md")
        for p in (knowledge / "hw_kb").rglob("*.md"):
            p.chmod(0o644)
    _write_json(d / RUN_FILE, rec)
    return Run(dir=d, task_name=task.name, id=rid)


def open_run(path: str | Path) -> Run:
    """An existing run directory; RunError when ``path`` is not one, or its snapshot no
    longer matches what was launched (a resumed run must solve the same problem)."""
    d = Path(path).expanduser().resolve()
    f = d / RUN_FILE
    if not f.is_file():
        raise RunError(f"{d} is not a run directory (no {RUN_FILE})")
    try:
        rec = json.loads(f.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise RunError(f"{f} does not parse: {e}") from None
    for key in ("task", "id", "snapshot_sha256"):
        if not rec.get(key):
            raise RunError(f"{f} has no {key!r}")
    if not (d / SNAPSHOT_DIR).is_dir():
        raise RunError(f"{d} has lost its task snapshot ({SNAPSHOT_DIR}/)")
    if snapshot_digest(d / SNAPSHOT_DIR) != rec["snapshot_sha256"]:
        raise RunError(f"{d / SNAPSHOT_DIR} was edited after launch; a run cannot change its "
                       f"task -- start a new run instead")
    return Run(dir=d, task_name=rec["task"], id=rec["id"])


def list_runs(root: Path | None = None) -> list[Run]:
    root = Path(root) if root is not None else runs_root()
    out = []
    if root.is_dir():
        for d in sorted(root.iterdir()):
            if (d / RUN_FILE).is_file():
                try:
                    rec = json.loads((d / RUN_FILE).read_text(encoding="utf-8"))
                    out.append(Run(dir=d, task_name=rec["task"], id=rec["id"]))
                except (OSError, ValueError, KeyError):
                    continue
    return out


def _harness_commit() -> str | None:
    try:
        p = subprocess.run(["git", "-C", str(repo_root()), "rev-parse", "HEAD"],
                           capture_output=True, text=True, timeout=10)
        if p.returncode != 0:
            return None
        return p.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
