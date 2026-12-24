"""The controller and isolated worker share only standard-library wire types."""

import hashlib
import inspect
import json
import math
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

if __package__:
    from .api import HardwareError
else:
    from api import HardwareError

NAME = re.compile(r"[a-z][a-z0-9_-]{0,63}")
PROFILE_TYPES = {"timeline", "counters"}


def require(condition, message):
    if not condition:
        raise HardwareError(message)


def fields(obj, keys):
    require(isinstance(obj, dict), "expected an object")
    for key in keys.split():
        require(key in obj, f"missing {key}")
    return obj


# Positional arguments used at each call site. Extensions may expose additional
# optional arguments. Some native bindings do not expose a Python signature.
_ARITY = {
    "instructions": 1,
    "resources": 1,
    "open": 1,
    "record": 1,
    "elapsed_ms": 2,
    "build": 1,
    "load": 1,
    "collect": 2,
    "test_source": 1,
    "environment": 1,
}


def methods(obj, names):
    for name in names.split():
        method = getattr(obj, name, None)
        require(callable(method), f"missing method {name}")
        try:
            signature = inspect.signature(method)
        except (TypeError, ValueError):
            continue
        kwargs = {"managed": False} if name == "environment" else {}
        try:
            signature.bind(*([None] * _ARITY.get(name, 0)), **kwargs)
        except TypeError as exc:
            raise HardwareError(f"incompatible signature for {name}: {exc}") from exc
    return obj


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    def check_keys(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                require(isinstance(k, str), "expected JSON string key")
                check_keys(v)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                check_keys(item)

    check_keys(value)
    return json.dumps(
        value, sort_keys=True, allow_nan=False, ensure_ascii=False, separators=(",", ":")
    ).encode()


def digest(value):
    return sha(encode(value))


def _unique(items):
    obj = dict(items)
    require(len(items) == len(obj), "duplicate JSON key")
    return obj


def read(path):
    obj = json.loads(Path(path).read_bytes(), object_pairs_hook=_unique)
    encode(obj)  # reject non-finite numbers, including overflows
    return obj


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = encode(value)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        file.write(data)
    os.replace(file.name, path)


def artifact(root, name):
    require(
        isinstance(name, str) and not Path(name).is_absolute() and ".." not in Path(name).parts,
        "invalid artifact path",
    )
    path = (root / name).resolve()
    require(
        path.is_relative_to(root.resolve()) and path.is_file(),
        "artifact missing or outside job directory",
    )
    return path


def string(value):
    return isinstance(value, str) and bool(value.strip()) and value.isprintable()


def number(x, positive=False):
    return type(x) in (int, float) and math.isfinite(x) and (not positive or x > 0)


def descriptor(obj, name):
    fields(obj, "name release api_major api_minor min_core_minor targets")
    require(
        NAME.fullmatch(name) and obj["name"] == name and string(obj["release"]),
        "invalid hardware name or release",
    )
    require(
        all(
            type(obj[k]) is int and obj[k] >= 0
            for k in ("api_major", "api_minor", "min_core_minor")
        )
        and obj["api_major"] == 1
        and obj["min_core_minor"] == 0,
        f"{name}: incompatible hardware API (core supports 1.0)",
    )
    require(isinstance(obj["targets"], list) and obj["targets"], "no hardware targets")
    seen = set()
    for t in obj["targets"]:
        fields(
            t,
            "arch language kernel_file build artifact_type tensor_abi timings modes delivery profiles",
        )
        pair = t["arch"], t["language"]
        require(
            all(string(v) and NAME.fullmatch(v) for v in pair) and pair not in seen,
            "invalid or duplicate target",
        )
        seen.add(pair)
        for key in ("timings", "modes", "delivery", "profiles"):
            values = t[key]
            require(
                isinstance(values, list)
                and all(string(v) for v in values)
                and len(set(values)) == len(values),
                f"invalid {key}",
            )
        require(t["tensor_abi"] == "torch", "unsupported tensor ABI")
        filename = t["kernel_file"]
        require(
            string(filename) and re.fullmatch(r"kernel\.[A-Za-z0-9_]+", filename),
            "invalid kernel_file",
        )
        if t["build"] == "python":
            require(
                filename == "kernel.py" and t["artifact_type"] == "python_source",
                "python requires kernel.py and python_source",
            )
        else:
            require(
                t["build"] == "native"
                and t["artifact_type"] in ("shared_library", "device_binary"),
                "unsupported build or artifact_type",
            )
    return obj


def target_capabilities(desc, target):
    for t in desc["targets"]:
        if all(t[k] == target[k] for k in ("arch", "language")):
            require(
                t["tensor_abi"] == "torch"
                and "source" in t["modes"]
                and "local" in t["delivery"]
                and {"device", "e2e"} <= set(t["timings"]),
                "requires torch ABI, local source mode and device/e2e timing",
            )
            return dict(t, profiles=sorted(PROFILE_TYPES.intersection(t["profiles"])))
    choices = ", ".join(f"{t['arch']}/{t['language']}" for t in desc["targets"])
    raise HardwareError(f"unsupported target {target!r}, available arch/language: {choices}")
