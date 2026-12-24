"""Public hardware plugin API v1. Plugins may implement it structurally."""

from __future__ import annotations

from typing import Any, Callable, Literal, Protocol, TypedDict

# Required UTF-8 resources returned by Provider.resources for each target.
AGENT_TEMPLATES = (
    "prompts/student_prompt.md",
    "prompts/distill_prompt.md",
    "prompts/diagnose_prompt.md",
    "prompts/m0_audit_prompt.md",
    "prompts/patch_prompt.md",
    "prompts/kb_recipe_prompt.md",
    "prompts/kb_harvest_prompt.md",
    "prompts/recipe.md",
)


class HardwareTarget(TypedDict):
    hardware: str
    arch: str
    language: str


class HardwareCapabilities(TypedDict):
    arch: str
    language: str
    kernel_file: str
    build: Literal["python", "native"]
    artifact_type: Literal["python_source", "shared_library", "device_binary"]
    tensor_abi: Literal["torch"]
    timings: list[str]
    modes: list[str]
    delivery: list[str]
    profiles: list[str]


class HardwareDescriptor(TypedDict):
    api_major: int
    api_minor: int
    min_core_minor: int
    name: str
    release: str
    targets: list[HardwareCapabilities]


class RequiredDeviceFields(TypedDict):
    id: str
    available: bool
    busy_pids: list[int]


class DeviceInfo(RequiredDeviceFields, total=False):
    resource_id: str
    arch: str
    name: str
    memory_total_bytes: int
    memory_used_bytes: int


class FactoryConfig(TypedDict):
    name: str
    api_major: int
    options: dict[str, Any]


class Host(Protocol):
    def inventory(self) -> list[DeviceInfo]: ...
    def environment(self, ids: list[str], managed: bool = False) -> dict[str, str]: ...


class Provider(Protocol):
    def describe(self) -> HardwareDescriptor: ...
    def host(self) -> Host: ...
    def instructions(self, target: HardwareTarget) -> str: ...
    def resources(self, target: HardwareTarget) -> dict[str, bytes]: ...


class WorkerInfo(TypedDict):
    descriptor: HardwareDescriptor
    dependencies: list[dict]


class DeviceBinding(TypedDict):
    target: HardwareTarget
    physical_id: str
    resource_id: str
    job_dir: str
    capabilities: HardwareCapabilities
    protocol: dict[str, int]


class RequiredRuntimeFields(TypedDict):
    physical_id: str
    resource_id: str
    logical_id: str
    arch: str
    model: str
    driver: str
    runtime: str
    clock: str
    visible_count: int


class RuntimeInfo(RequiredRuntimeFields, total=False):
    simulated: bool
    toolchain: str
    toolchain_version: str


class BuildRequest(TypedDict):
    source: str
    build_dir: str
    entry: str
    target: HardwareTarget
    signature: dict
    shapes: list[dict]
    timeout_s: int


class BuildArtifact(TypedDict):
    path: str
    entry: str
    artifact_type: str
    toolchain: dict[str, str]
    diagnostics: list[str]


class ProfileProbe(TypedDict):
    status: str
    capabilities: list[str]
    reason: str | None


class ProfileRequest(TypedDict):
    side: str
    workload: str
    calls: int
    capabilities: list[str]
    output_dir: str


class ProfileResult(TypedDict):
    schema_version: int
    status: str
    tool: dict[str, str]
    scope: dict
    metrics: list[dict]
    events: list[dict]
    artifacts: list[str]


class HardwareDiagnostic(TypedDict):
    stage: str
    code: str
    message: str
    retryable: bool


class Clock(Protocol):
    def synchronize(self) -> None: ...
    def event(self) -> Any: ...
    def record(self, event: Any) -> None: ...
    def elapsed_ms(self, start: Any, end: Any) -> float: ...


class Compiler(Protocol):
    def build(self, request: BuildRequest) -> BuildArtifact: ...
    def load(self, artifact: BuildArtifact) -> Callable[..., Any]: ...


class Profiler(Protocol):
    def probe(self) -> ProfileProbe: ...
    def collect(self, request: ProfileRequest, invoke: Callable[[], Any]) -> ProfileResult: ...


class Runtime(Protocol):
    def binding_info(self) -> RuntimeInfo: ...
    def device(self) -> Any: ...
    def clock(self) -> Clock: ...
    def compiler(self) -> Compiler | None: ...
    def profiler(self) -> Profiler | None: ...
    def close(self) -> None: ...


class Worker(Protocol):
    def describe(self) -> WorkerInfo: ...
    def open(self, binding: DeviceBinding) -> Runtime: ...


class NativeTestWorker(Worker, Protocol):
    """Optional conformance hook for --test-hardware --level device."""

    def test_source(self, target: HardwareTarget) -> str: ...


class HardwareError(ValueError):
    code = "PLUGIN"

    def __init__(self, message: str, *, stage="plugin", retryable=False):
        super().__init__(message)
        self.hardware_diagnostic = HardwareDiagnostic(
            stage=stage, code=self.code, message=message, retryable=retryable
        )


class HardwareConfigError(HardwareError):
    code = "CONFIG"


class DeviceUnavailableError(HardwareError):
    code = "RESOURCE"


class RuntimeInitError(HardwareError):
    code = "ENVIRONMENT"


class CompilationError(HardwareError):
    code = "BUILD"


class CandidateError(HardwareError):
    code = "CANDIDATE"


class MeasurementError(HardwareError):
    code = "MEASUREMENT"


class ProfilingError(HardwareError):
    code = "PROFILE"


class TransportError(HardwareError):
    code = "TRANSPORT"


ERROR_CLASSES = {
    cls.code: cls
    for cls in (
        HardwareError,
        HardwareConfigError,
        DeviceUnavailableError,
        RuntimeInitError,
        CompilationError,
        CandidateError,
        MeasurementError,
        ProfilingError,
        TransportError,
    )
}


def from_diagnostic(diag):
    cls = ERROR_CLASSES.get(diag["code"], HardwareError)
    return cls(diag["message"], stage=diag["stage"], retryable=diag["retryable"])
