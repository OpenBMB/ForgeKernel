"""Standalone structural plugin for isolated worker tests, using CPU tensors."""

import os
from pathlib import Path


class Provider:
    def __init__(self, config):
        self.config = config

    def describe(self):
        target = dict(
            arch="v1",
            language="python",
            kernel_file="kernel.py",
            build="python",
            artifact_type="python_source",
            tensor_abi="torch",
            timings=["device", "e2e"],
            modes=["source"],
            delivery=["local"],
            profiles=["counters"],
        )
        native = dict(
            target,
            language="native",
            kernel_file="kernel.src",
            build="native",
            artifact_type="device_binary",
        )
        return dict(
            api_major=1,
            api_minor=0,
            min_core_minor=0,
            name=self.config["name"],
            release="1.0",
            targets=[target, native],
        )

    def host(self):
        return self

    def instructions(self, target):
        return "Use the test tensor interface."

    def resources(self, target):
        return {
            "kb/index.md": b"# Test\n",
            "stub.txt": b"def run({{INPUT_NAMES}}): pass\n",
            "prompts/student_prompt.md": b"Fixture student edits {KERNEL_FILE} in {LANGUAGE}.",
            "prompts/distill_prompt.md": b"Fixture plan for {ORACLE} at {MILESTONE_PATH}.",
            "prompts/diagnose_prompt.md": b"Fixture diagnosis for {TARGET_MS}.",
            "prompts/m0_audit_prompt.md": b"Fixture audit of {MILESTONE_PATH}.",
            "prompts/patch_prompt.md": b"Fixture patch for {DIAGNOSIS_PATH}.",
            "prompts/kb_recipe_prompt.md": b"Fixture probe in {KB_READ_DIR}.",
            "prompts/kb_harvest_prompt.md": b"Fixture harvest in {KB_READ_DIR}.",
            "prompts/recipe.md": b"# Fixture technique\n",
            "prompts/student.md": b"target note",
        }

    def inventory(self):
        return [dict(id="board-001", resource_id="physical-a", available=True, busy_pids=[])]

    def environment(self, ids, managed=False):
        return {"TEST_DEVICE": ids[0]}


class Worker(Provider):
    def describe(self):
        return dict(descriptor=super().describe(), dependencies=[])

    def test_source(self, target):
        return "def run(x): return x+x"

    def open(self, binding):
        os.environ["TEST_WORKER_OPEN"] = "yes"
        return self

    def binding_info(self):
        return dict(
            physical_id=os.environ["TEST_DEVICE"],
            resource_id="physical-a",
            logical_id="0",
            model="test",
            arch="v1",
            runtime="test",
            clock="test",
            driver="test",
            visible_count=1,
            toolchain="test",
            toolchain_version="1",
            simulated=True,
        )

    def device(self):
        return "cpu"

    def clock(self):
        return self

    def synchronize(self):
        if os.getenv("TEST_CLOCK_FAILURE"):
            from api import MeasurementError

            raise MeasurementError("clock unavailable", stage="timing", retryable=True)

    def event(self):
        return []

    def record(self, event):
        event.append(True)

    def elapsed_ms(self, start, end):
        assert start and end
        return 1.0

    def compiler(self):
        return self

    def build(self, request):
        assert not Path("helper.py").exists()
        dest = Path(request["build_dir"]) / "compiled"
        dest.write_bytes(Path(request["source"]).read_bytes())
        return dict(
            path=str(dest),
            entry="run",
            artifact_type="device_binary",
            toolchain=dict(name="test", version="1"),
            diagnostics=[],
        )

    def load(self, artifact):
        assert Path(artifact["path"]).read_text().startswith("def run")
        return lambda x: x + x

    def profiler(self):
        return self

    def probe(self):
        return dict(status="ok", capabilities=["counters"], reason="")

    def collect(self, request, invoke):
        for _ in range(request["calls"]):
            invoke()
        return dict(
            schema_version=1,
            status="ok",
            tool=dict(name="test", version="1"),
            scope={k: request[k] for k in ("side", "workload", "calls")},
            metrics=[dict(name="calls", unit="count", aggregation="sum", value=8)],
            events=[],
            artifacts=[],
        )

    def close(self):
        if Path("notes/probe.py").is_file():
            print("probe closed")
