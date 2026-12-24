"""Device side of the v1 protocol. Imported only after isolated factory selection."""

from __future__ import annotations

import os
import sys
import time
import tempfile
from pathlib import Path

if __package__:
    from .api import CandidateError, CompilationError, MeasurementError
    from .shared import artifact, fields, methods, number, require, sha, string, write
else:
    from api import CandidateError, CompilationError, MeasurementError
    from shared import artifact, fields, methods, number, require, sha, string, write


class Event:
    """Adapt opaque plugin events to the existing timing harness."""

    def __init__(self, clock):
        self.clock = clock
        self.handle = clock.event()

    def record(self):
        self.clock.record(self.handle)

    def elapsed_time(self, end):
        ms = self.clock.elapsed_ms(self.handle, end.handle)
        if not number(ms, positive=True):
            raise MeasurementError("invalid device event duration", stage="timing")
        return ms


class Timer:
    def __init__(self, clock):
        self.clock = methods(clock, "synchronize event record elapsed_ms")

    def synchronize(self):
        self.clock.synchronize()

    def Event(self, *, enable_timing):
        return Event(self.clock)


def validate_runtime(runtime, binding):
    methods(runtime, "binding_info device clock compiler profiler close")
    info = fields(
        runtime.binding_info(),
        "physical_id resource_id logical_id arch model driver runtime clock visible_count",
    )
    require(
        type(info["visible_count"]) is int and info["visible_count"] == 1,
        "expected exactly one visible device",
    )
    require(
        all(string(info[k]) for k in ("model", "logical_id", "driver", "runtime", "clock")),
        "invalid runtime identity",
    )
    require(
        all(info[k] == binding[k] for k in ("physical_id", "resource_id"))
        and info["arch"] == binding["target"]["arch"],
        "device binding mismatch",
    )
    import torch

    device = torch.device(runtime.device())
    require(type(info.get("simulated", False)) is bool, "invalid simulation flag")
    if device.index is not None:
        require(str(device.index) == info["logical_id"], "logical device mismatch")
    info = dict(
        info, device=str(device), simulated=device.type == "cpu" or info.get("simulated", False)
    )
    if binding["capabilities"]["build"] == "native":
        require(
            string(info.get("toolchain"))
            and (string(info.get("toolchain_version")) or " " in info["toolchain"].strip()),
            "native worker must identify its toolchain and version",
        )
        methods(runtime.compiler(), "build load")
    return info, Timer(runtime.clock())


def probe(runtime, timer, binding, info):
    import torch

    device = torch.device(info["device"])
    x = torch.ones(8, device=device)
    if x.device.index is not None:
        require(str(x.device.index) == info["logical_id"], "wrong tensor device")
    timer.synchronize()
    start, end = Event(timer.clock), Event(timer.clock)
    start.record()
    y = x + x
    end.record()
    timer.synchronize()
    start.elapsed_time(end)
    require(y.device.type == device.type and y.sum().item() == 16, "device smoke test failed")
    profiles = binding["capabilities"]["profiles"]
    if profiles:
        try:
            obj = methods(runtime.profiler(), "probe collect")
            result = fields(obj.probe(), "status capabilities reason")
            if result["status"] == "ok" and isinstance(result["capabilities"], list):
                return sorted(set(profiles).intersection(result["capabilities"]))
        except Exception:
            # A missing profiler must never prevent a timing run.
            pass
    return []


class Evaluation:
    def __init__(self, runtime, timer, req):
        self.runtime, self.timer, self.req = runtime, timer, req
        self.binding = req["binding"]
        self.device = req["device"]
        self.result = None
        self.readings = []
        self.entry = None
        self.build = None
        self.timer.stage = self.stage

    def stage(self, name, limit=None):
        # Only at phase boundaries, never in an event window or per timed call.
        if name == "candidate" and self.entry is None:
            name = "reference"
        self.req["stage"] = name
        if path := self.req.get("stage_file"):
            write(path, dict(stage=name, started=time.monotonic(), limit=limit))

    def synchronize(self):
        """Attribute synchronization outside timed windows to the device clock."""
        previous = self.req["stage"]
        self.stage("timing")
        try:
            self.timer.synchronize()
        except Exception as exc:
            if getattr(exc, "hardware_diagnostic", None):
                raise
            raise MeasurementError(str(exc), stage="timing") from exc
        self.stage(previous)

    def candidate_source(self, path):
        self.stage("load")
        try:
            source = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise CandidateError(f"cannot read {path.name}: {exc}", stage="load") from exc
        self.stage("judge")
        return source

    def candidate(self, problem, path, loader):
        if self.binding["capabilities"]["build"] == "python":
            self.stage("load")
            try:
                run = loader(path, "run")
            except Exception as exc:
                raise CandidateError(f"{type(exc).__name__}: {exc}", stage="load") from exc
            if not callable(run):
                raise CandidateError("kernel entry is not callable", stage="load")
        else:
            work = [g["workload"] for g in problem.get("group", [])] or [problem["workload"]]
            signature = {
                k: [dict(spec, name=name) for name, spec in problem["definition"][k].items()]
                for k in ("inputs", "outputs")
            }
            # Monitor profiles run in separate processes in the same checkout.
            Path(".build").mkdir(exist_ok=True)
            directory = Path(tempfile.mkdtemp(prefix="candidate-", dir=Path.cwd() / ".build"))
            directory = directory.relative_to(Path.cwd())
            request = dict(
                source=path.name,
                build_dir=str(directory),
                target=self.binding["target"],
                signature=signature,
                entry="run",
                timeout_s=min(120, self.req["timeout"]),
                shapes=[dict(name=w["uuid"], axes=w["axes"]) for w in work],
            )
            compiler = self.runtime.compiler()
            self.stage("build", request["timeout_s"])
            started = time.monotonic()
            result = fields(
                compiler.build(request), "path entry artifact_type toolchain diagnostics"
            )
            binary = artifact(Path.cwd(), result["path"])
            require(
                binary.is_relative_to(directory.resolve()),
                "compiler artifact outside build directory",
            )
            require(
                result["artifact_type"] == self.binding["capabilities"]["artifact_type"]
                and result["entry"] == "run",
                "compiler artifact type or entry mismatch",
            )
            fields(result["toolchain"], "name version")
            require(
                all(string(result["toolchain"][k]) for k in ("name", "version")),
                "invalid toolchain",
            )
            require(
                isinstance(result["diagnostics"], list)
                and all(isinstance(m, str) for m in result["diagnostics"]),
                "invalid compiler diagnostics",
            )
            info = self.req.get("runtime") or self.runtime.binding_info()
            tool = result["toolchain"]
            require(
                (info["toolchain"], info["toolchain_version"]) == (tool["name"], tool["version"])
                if "toolchain_version" in info
                else info["toolchain"] == f"{tool['name']} {tool['version']}",
                "compiler differs from runtime toolchain",
            )
            compiled = time.monotonic()
            if compiled - started > request["timeout_s"]:
                raise CompilationError("compiler exceeded time limit", stage="build")
            self.stage("load", request["timeout_s"])
            run = compiler.load(result)
            require(callable(run), "compiler.load must return a callable")
            self.build = dict(
                result,
                sha256=sha(binary.read_bytes()),
                build_s=compiled - started,
                load_s=time.monotonic() - compiled,
            )
        self.stage("judge")
        if os.environ.get("FK_MON_PROFILE"):
            import fk_monitor_hook

            if not getattr(run, "__fk_monitor__", False):
                run = fk_monitor_hook._wrap(run, "run")
        self.entry = run
        return run

    def timed_candidate(self, inputs, outputs):
        """Catch failures of the callable only. Clock operations run outside it."""
        run = self.entry

        def call():
            try:
                return run(*inputs, *outputs)
            except Exception as exc:
                if getattr(exc, "hardware_diagnostic", None):
                    raise
                raise CandidateError(f"{type(exc).__name__}: {exc}", stage="candidate") from exc

        return call

    def record(self, shape, result):
        for group in result["workloads"]:
            if not group.get("ref"):
                raise MeasurementError("missing reference pair", stage="timing")
            row = dict(shape=shape, group=group["name"], passed=True, order=group["order"])
            for key in ("device_ms", "e2e_ms", "host_enqueue_ms"):
                source = "host_enqueue_ms_pair" if key == "host_enqueue_ms" else key
                ref, kernel = group["ref"][source], group["kernel"][source]
                row[key] = [ref[0], kernel[0], kernel[1], ref[1]]
            self.readings.append(row)

    def profile(self, lb):
        problem = lb.load_problem()
        require(not lb.kernel_fence(problem), "kernel fence refused profile")
        run, _ = lb._impl(problem, "kernel")
        view = lb._task_shapes(problem)[0]
        group = lb.task_groups(view)[0]
        verdict, sets = lb.task_correctness(view, run, False, self.device)
        require(verdict["pass"], "profile requires a passing candidate")
        return self.collect(run, sets[0], view["_wl_name"] + "/" + group["name"])

    def collect(self, run, inputs, workload):
        out = Path("profiles")
        out.mkdir()
        request = dict(
            side="candidate",
            workload=workload,
            calls=8,
            capabilities=self.req["profiles"],
            output_dir=str(out),
        )
        count = 0

        def invoke():
            nonlocal count
            count += 1
            require(count <= 8, "excess profile calls")
            return run(*inputs)

        self.timer.synchronize()
        self.stage("profile")
        result = fields(
            self.runtime.profiler().collect(dict(request), invoke),
            "schema_version status tool scope metrics events artifacts",
        )
        self.timer.synchronize()
        require(
            all(isinstance(result[k], list) for k in ("metrics", "events", "artifacts")),
            "invalid profile arrays",
        )
        require(
            result["status"] == "ok"
            and type(result["schema_version"]) is int
            and result["schema_version"] == 1
            and count == 8
            and result["scope"] == {k: request[k] for k in ("side", "workload", "calls")},
            "profile scope or status mismatch",
        )
        fields(result["tool"], "name version")
        require(result["metrics"] or result["events"], "profile produced no observations")
        require(not result["events"] or "timeline" in self.req["profiles"], "unsupported timeline")
        require(not result["metrics"] or "counters" in self.req["profiles"], "unsupported counters")
        for metric in result["metrics"]:
            fields(metric, "name unit aggregation value")
            require(
                number(metric["value"])
                and all(string(metric[k]) for k in ("name", "aggregation", "unit")),
                "invalid counter",
            )
        for event in result["events"]:
            fields(event, "name queue start_ns duration_ns")
            require(
                all(type(event[k]) is int and event[k] >= 0 for k in ("start_ns", "duration_ns")),
                "invalid timeline",
            )
        for name in result["artifacts"]:
            file = artifact(Path.cwd(), name)
            require(
                file.is_relative_to(out.resolve()) and file.stat().st_size <= 16 * 1024**2,
                "invalid profile attachment",
            )
        return result


def device_test(worker, runtime, timer, req, profiles):
    """Run a single x + x canary with no reference, agent, or publishable score."""
    import torch

    req = dict(req, profiles=profiles, timeout=60)
    current = Evaluation(runtime, timer, req)
    cap = current.binding["capabilities"]
    matrix = dict(shape=["n"], dtype="float32")
    problem = dict(
        definition=dict(inputs=dict(x=matrix), outputs=dict(y=matrix)),
        workload=dict(uuid="test", axes=dict(n=8)),
    )
    if cap["build"] == "native":
        methods(worker, "test_source")
        source = worker.test_source(current.binding["target"])
        require(isinstance(source, str) and source.strip(), "missing native test source")
        path = Path(cap["kernel_file"])
        path.write_text(source, encoding="utf-8")
        run = current.candidate(problem, path, None)
    else:

        def run(x):
            return x + x

    x = torch.arange(8, dtype=torch.float32).to(current.device)
    y = run(x)
    timer.synchronize()
    require(
        isinstance(y, torch.Tensor)
        and y.dtype == x.dtype
        and y.device == x.device
        and torch.equal(y.cpu(), torch.arange(8, dtype=torch.float32) * 2),
        "test operator failed",
    )
    checks = dict(
        binding="passed",
        clock="passed",
        operator="passed",
        build="passed" if current.build else "not_applicable",
        profile="unavailable",
    )
    if profiles:
        try:
            current.collect(run, [x], "test/small")
            checks["profile"] = "passed"
        except Exception as exc:
            checks.update(profile="failed", reason=str(exc)[:400])
    return checks


def evaluate(runtime, timer, req, argv):
    # Installed SDK and plugin imports precede anything in the operator tree.
    current = Evaluation(runtime, timer, req)
    here = Path.cwd()
    sys.path.insert(0, str(here / "eval"))
    if os.environ.get("FK_MON_PROFILE"):
        sys.path.insert(0, str(here / ".fk_monitor/hook"))
        import fk_monitor_hook

        fk_monitor_hook.install()
    import leaderboard as lb

    lb.HARDWARE = current
    current.stage("judge")
    if req["mode"] == "profile":
        return {"profile": current.profile(lb)}
    if argv[0] == "sealref.py":
        sys.path.insert(0, str(here))
        import sealref

        rc = {"check": sealref.check, "bench": sealref.bench, "crosscheck": sealref.crosscheck}[
            argv[1]
        ]()
    else:
        require(argv[0] == "eval/bench.py", "unknown evaluator")
        rc = lb.run_leaderboard_bench(argv[1:])
    require(rc == 0, "evaluator failed")
    return dict(evaluation=current.result, workload_results=current.readings, build=current.build)
