"""Only the operator's machine config and installed distributions nominate code."""

from __future__ import annotations

import importlib
import importlib.metadata as metadata
import importlib.util
import sys
from pathlib import Path

if __package__:
    from .shared import NAME, digest, methods, require, sha
else:
    from shared import NAME, digest, methods, require, sha

GROUPS = {"provider": "forgekernel.hardware.v1", "worker": "forgekernel.hardware.worker.v1"}


def bindings():
    import tomllib

    from forgekernel.paths import global_config_dir

    path = global_config_dir() / "hardware.local.toml"
    if not path.exists():
        return {}
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    require(
        set(data) <= {"hardware"} and isinstance(data.get("hardware", {}), dict),
        f"{path}: expected [hardware.<name>]",
    )
    return data.get("hardware", {})


def discover():
    seen = {"nvidia": ["built-in"]}
    for ep in metadata.entry_points(group=GROUPS["provider"]):
        if ep.name != "nvidia":
            seen.setdefault(ep.name, []).append(f"{ep.dist.name} {ep.dist.version}")
    for name, cfg in bindings().items():
        if name == "nvidia":
            continue
        if not isinstance(cfg, dict) or not NAME.fullmatch(name):
            seen[name] = ["invalid"]
        elif not cfg.get("enabled", True):
            seen[name] = ["disabled"]
        elif "provider" in cfg:
            seen[name] = ["machine binding"]
        else:
            seen.setdefault(name, ["missing entry point"])
    return seen


def config(name):
    require(
        isinstance(name, str) and NAME.fullmatch(name) and name != "nvidia",
        "invalid or reserved hardware name",
    )
    tables = bindings()
    cfg = tables.get(name, {})
    require(
        isinstance(cfg, dict) and cfg.get("enabled", True) is True,
        f"{name}: disabled or invalid registration",
    )
    require(
        set(cfg)
        <= {
            "provider",
            "worker",
            "worker_python",
            "device",
            "resource_domain",
            "options",
            "worker_options",
            "enabled",
            "queue_seconds",
            "simulation",
            "nvidia_indices",
        },
        "unknown hardware option",
    )
    require(type(cfg.get("simulation", False)) is bool, "simulation must be boolean")
    require(("provider" in cfg) == ("worker" in cfg), "bind both provider and worker")
    for key in ("provider", "worker", "worker_python", "resource_domain", "device"):
        if key in cfg:
            require(isinstance(cfg[key], str) and cfg[key].strip(), f"invalid {key}")
    for key in ("options", "worker_options"):
        require(isinstance(cfg.get(key, {}), dict), f"invalid {key}")
    if "worker_python" in cfg:
        require(Path(cfg["worker_python"]).is_absolute(), "worker_python must be absolute")
    require(isinstance(cfg.get("nvidia_indices", {}), dict), "invalid nvidia_indices")
    return cfg


def factory_spec(name, cfg, role):
    return {
        "name": name,
        "role": role,
        "ref": cfg.get(role),
        "options": cfg.get("options" if role == "provider" else "worker_options", {}),
    }


def _module_digest(module):
    top = sys.modules[module.__name__.split(".")[0]]
    if not getattr(top, "__path__", None):
        return sha(Path(module.__file__).read_bytes())
    # Include imported helpers and package data, including editable installs.
    rows = []
    for folder in top.__path__:
        root = Path(folder)
        for p in sorted(root.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
                rows.append([p.relative_to(root).as_posix(), sha(p.read_bytes())])
    return digest(rows)


def load(spec):
    name, role, ref = spec["name"], spec["role"], spec["ref"]
    version = None
    if ref is None:
        points = list(metadata.entry_points(group=GROUPS[role], name=name))
        candidates = ", ".join(f"{p.dist.name} {p.dist.version}" for p in points)
        require(
            len(points) == 1,
            f"{name}: expected one {role} entry point, found {len(points)} ({candidates})",
        )
        ref = points[0].value
        version = [points[0].dist.name, points[0].dist.version]
    source, _, attr = ref.rpartition(":")
    require(
        source and attr.isidentifier(),
        "expected module:factory or plugin:/absolute/file.py:factory",
    )
    if source.startswith("plugin:"):
        path = Path(source[7:])
        require(path.is_absolute() and path.suffix == ".py", "plugin file must be absolute")
        code = path.read_bytes()
        identity = sha(code)
        modname = "_forge_plugin_" + identity
        module = importlib.util.module_from_spec(
            importlib.util.spec_from_file_location(modname, path)
        )
        sys.modules[modname] = module
        exec(compile(code, str(path), "exec"), module.__dict__)
    else:
        require(all(k.isidentifier() for k in source.split(".")), "invalid factory module")
        module = importlib.import_module(source)
        identity = [source, _module_digest(module)]
    factory = getattr(module, attr)
    obj = factory(dict(name=name, api_major=1, options=spec["options"]))
    methods(obj, "describe host instructions resources" if role == "provider" else "describe open")
    return obj, digest([role, identity, attr, version])
