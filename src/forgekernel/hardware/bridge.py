"""Worker bootstrap. Run by absolute path under the configured Python with -I.

Only the trusted directory containing this script is added before plugin resolution.
No dependency on the controller, its import path or any installed ForgeKernel.
"""

from __future__ import annotations

import os
import runpy
import sys
import traceback
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from registry import load
    from shared import (
        descriptor,
        fields,
        methods,
        read,
        require,
        string,
        target_capabilities,
        write,
    )
    from worker import device_test, evaluate, probe, validate_runtime
else:
    from .registry import load
    from .shared import (
        descriptor,
        fields,
        methods,
        read,
        require,
        string,
        target_capabilities,
        write,
    )
    from .worker import device_test, evaluate, probe, validate_runtime


def provider_call(obj, op, req):
    if op == "inventory":
        return obj.host().inventory()
    if op == "environment":
        return obj.host().environment([req["id"]], managed=False)
    target = req["target"]
    resources = obj.resources(target)
    require(
        isinstance(resources, dict) and all(isinstance(v, bytes) for v in resources.values()),
        "resources must be a mapping to bytes",
    )
    require(sum(map(len, resources.values())) <= 8 * 1024**2, "plugin resources exceed 8 MiB")
    return dict(
        instructions=obj.instructions(target),
        resources={k: v.decode("utf-8") for k, v in resources.items()},
    )


def _run_note(req, argv):
    require(argv == [req["mode"].removeprefix("cmd:python3 ")], "probe mismatch")
    script = Path(argv[0])
    require(
        script.parent == Path("notes")
        and script.suffix == ".py"
        and script.resolve() == Path.cwd() / script,
        "invalid probe path",
    )
    req["stage"] = "note"
    if path := req.get("stage_file"):
        write(path, dict(stage="note"))
    sys.path.insert(0, str(script.resolve().parent))
    try:
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as exc:
        if exc.code not in (None, 0):
            print(f"probe exited with {exc.code}", file=sys.stderr)
            return False
    except Exception:
        # A broken agent script is feedback for its author, not a failed worker.
        traceback.print_exc()
        return False
    return True


def execute(req, argv):
    op, spec = req["op"], req["spec"]
    obj, fingerprint = load(spec)
    if req.get("expected"):
        require(fingerprint == req["expected"], "hardware implementation changed")
    if spec["role"] == "provider":
        desc = descriptor(obj.describe(), spec["name"])
        if op == "resolve":
            target_capabilities(desc, req["target"])
        methods(obj.host(), "inventory environment")
        data = provider_call(obj, op, req) if op != "describe" else None
        return dict(descriptor=desc, fingerprint=fingerprint, data=data)
    info = fields(obj.describe(), "descriptor dependencies")
    desc = descriptor(info["descriptor"], spec["name"])
    require(isinstance(info["dependencies"], list), "invalid dependencies")
    for item in info["dependencies"]:
        fields(item, "name status")
        require(
            string(item["name"]) and item["status"] in ("ready", "deferred"),
            f"unavailable dependency {item['name']}",
        )
        if "version" in item:
            require(string(item["version"]), "invalid dependency version")
    dependencies = sorted(info["dependencies"], key=lambda item: item["name"])
    if op == "describe":
        return dict(descriptor=desc, fingerprint=fingerprint, dependencies=dependencies)
    require(req["dependencies"] == dependencies, "worker dependencies changed")
    require(desc == req["descriptor"], "worker capabilities changed")
    binding = req["binding"]
    checks = {}
    req["stage"] = "open"
    runtime = obj.open(binding)
    try:
        actual, clock = validate_runtime(runtime, binding)
        req["device"] = actual["device"]
        req["stage"] = "preflight" if op == "preflight" else "execute"
        if op == "preflight":
            data = probe(runtime, clock, binding, actual)
            if req.get("test"):
                checks = device_test(obj, runtime, clock, req, data)
        else:
            require(actual == req["runtime"], "worker environment changed")
            data = _run_note(req, argv) if op == "note" else evaluate(runtime, clock, req, argv)
        return dict(
            runtime=actual,
            data=data,
            checks=checks,
            python=sys.version.split()[0],
            simulated=req["simulation"] or actual["simulated"],
        )
    finally:
        failed = sys.exception()
        if failed is None:
            req["stage"] = "close"
        try:
            try:
                if path := req.get("stage_file"):
                    write(path, dict(stage="close"))
            finally:
                runtime.close()
        except Exception as cleanup:
            if failed is None:
                raise
            req["cleanup_error"] = str(cleanup)[:500]


def diagnostic(req, exc):
    stage = req.get("stage", req["op"])
    diag = getattr(exc, "hardware_diagnostic", None)
    restricted = {
        "BUILD": ("build", "load"),
        "CANDIDATE": ("candidate", "load"),
        "MEASUREMENT": ("timing", "reference", "candidate", "judge"),
        "PROFILE": ("profile",),
    }
    if (
        isinstance(diag, dict)
        and string(diag.get("stage"))
        and diag.get("code")
        in ("CONFIG", "PLUGIN", "RESOURCE", "ENVIRONMENT", "TRANSPORT", *restricted)
        and isinstance(diag.get("message"), str)
        and type(diag.get("retryable")) is bool
        and stage in restricted.get(diag["code"], (stage,))
        and diag["stage"] in (stage, "plugin", "timing" if diag["code"] == "MEASUREMENT" else stage)
    ):
        result = dict(
            code=diag["code"],
            stage=stage,
            message=diag["message"][:4000],
            retryable=diag["retryable"],
        )
    else:
        code = {"profile": "PROFILE", "reference": "MEASUREMENT", "open": "ENVIRONMENT"}.get(
            stage, "PLUGIN"
        )
        result = dict(
            stage=stage, code=code, message=f"{type(exc).__name__}: {exc}"[:4000], retryable=False
        )
    if "cleanup_error" in req:
        result["cleanup_error"] = req["cleanup_error"]
    return result


def main():
    request, output = sys.argv[1:3]
    req = read(request)
    # The candidate and compiler must not inherit the bootstrap config or control paths.
    for key in ("FK_HW_REQUEST", "FK_HW_OUTPUT", "FK_HW_BRIDGE", "FK_HW_PYTHON"):
        os.environ.pop(key, None)
    argv = sys.argv[3:]
    sys.argv = ["forge-worker"]
    context = {k: req[k] for k in ("request_sha256", "identity") if k in req}
    try:
        result = execute(req, argv)
    except Exception as exc:
        diag = diagnostic(req, exc)
        write(output, dict(context, error=diag))
        return 1
    write(output, dict(result, **context))
    return 0


if __name__ == "__main__":
    sys.exit(main())
