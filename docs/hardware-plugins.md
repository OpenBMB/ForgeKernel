# External hardware plugins

[中文指南](hardware-plugins.zh.md) · [Python protocol](../src/forgekernel/hardware/api.py) · [Design](design/hardware-plugins.zh.md)

Existing CUDA and CuTe DSL tasks use the built-in NVIDIA path by default. API v1 supports a single local device, a Python source reference, PyTorch tensors and one Python or native candidate file. SSH delivery, leaderboard tasks, black-box references and generated references remain outside the external plugin path.

Only the `[task]` table in `task.toml` selects hardware for a new task. Omitting `hardware` or setting it to `"nvidia"` uses the built-in path. Installing a plugin, changing global defaults or placing a stray plan file in a run directory cannot switch a legacy task to a plugin.

## Register a plugin

Publish your device adapter, SDK dependencies and resources in a separate package. Add the two factories to its pyproject.toml.

```toml
[project.entry-points."forgekernel.hardware.v1"]
example = "example_hw.provider:create"

[project.entry-points."forgekernel.hardware.worker.v1"]
example = "example_hw.worker:create"
```

Install each role in its own interpreter or install both in one environment. For development, bind both factories in the Git-ignored `global_config/hardware.local.toml` instead. Omit the two factory lines to use installed entry points.

```toml
[hardware.example]
provider = "plugin:/opt/example/provider.py:create"
worker = "plugin:/opt/example/worker.py:create"
worker_python = "/opt/example/venv/bin/python3"
device = "board-001"
```

Use trusted packages only. Plugins execute with the current user's permissions. Isolated Python imports exclude the candidate directory and PYTHONPATH. Each factory receives a dictionary containing `name`, `api_major` and `options`. Worker options come only from `worker_options`. Keep credentials out of these settings, returned metadata and logs.

The process environment overrides the machine binding, then local.env, then device ID `"0"`. Use `FK_DEVICE` for opaque IDs. Set `resource_domain` and report a stable `resource_id` when several adapters share hardware. All users of a device must share the same lock directory.

## Implement and test

Use [the protocol](../src/forgekernel/hardware/api.py), [descriptor example](../src/forgekernel/hardware/schemas/v1/valid.json) and [CPU test fixture](../tests/hardware_fixture.py). No inheritance is required.

- The provider declares exact architecture and language pairs, instructions and UTF-8 resources. Include `kb/index.md` and a `stub.txt` for native targets. Its host reports inventory and a per-job device environment.
- The worker reports dependencies and opens the assigned device. Its runtime verifies physical identity and provides a torch device, event clock in milliseconds and idempotent cleanup. Native targets also build and load a callable `run(*inputs)`. Optional profiling collects counters or a timeline in a separate job.
- For native builds, return `toolchain="example-cc"` and `toolchain_version="2.1"` from `binding_info()`, or use the single string `toolchain="example-cc 2.1"`. The artifact must report the matching `toolchain={"name": "example-cc", "version": "2.1"}`. Each build gets its own directory.
- CPU devices are always simulated. For other simulators, return `simulated=True` from `binding_info()` or set `simulation = true` in the machine binding. Either flag permits self-tests and blocks optimization and scoring.
- Append role guidance in `prompts/judge.md`, `prompts/student.md` or `prompts/teacher.md`. To address one step, use a matching `*_prompt.md` filename from [meta/common](../meta/common/), such as `prompts/diagnose_prompt.md`. The core retains its instructions and output format.
- The controller owns correctness, workload coverage and paired timing. Verify event units and stream coverage with independent hardware tools before using measurements.

```bash
forge --list-hardware
forge --check-hardware example
forge --test-hardware example --level static
forge --test-hardware example --level worker
forge --test-hardware example --level device --arch v1 --language native --device board-001
```

Discovery reports `discovered`. Static validation checks the provider, target and resources (`resolvable`). Worker validation also checks the worker factory, release and dependencies (`worker_ready`). The check command adds the device inventory. A successful device test reports `device_ready`. Check the separate `simulated` flag before interpreting this result.

Only the last command executes an operator. Run it on an authorized device. Native workers supply `test_source(target) -> str` for this check, implementing `run(x) = x + x` for a float32 vector of length eight.

## Run a task

Set `hardware = "example"`, `arch = "v1"` and `language = "native"` in the task's `[task]` table. Provide the usual description, shapes and `[reference]` with both `run` and `source`. Use the existing `forge new`, `forge run`, `forge status` and `forge export` commands.

Keep the candidate in one source file. Evaluation, native builds, profiling and monitoring run in a fresh directory with the declared file and the required harness files. Install runtime dependencies in the worker environment. Sibling modules and headers from the submission are unavailable. Agent probes in `notes/<name>.py` run after the sealed reference guard and worker initialization. They return text feedback only.

Creation freezes the objective, timing window, monitor policy, plugin identity, dependencies and resources. Startup verifies the device before calling a model. Resume reuses completed calibration and permits model and budget changes. Start a new run to change the objective, device, plugin or toolchain. Early experimental external plans without `objective` or `task_defaults` also require a new run.

Resume checks the hardware protocol and plan digest in `run.json`. Missing plans and conflicting declarations stop external runs. Configuration errors and failed resume checks preserve prior results. See `run.log` for diagnostics. The `forge harvest` command works from existing records and leaves the benchmark verdict intact.

If setup stops before the reference is sealed in both trees, resume rebuilds the incomplete pair. Once calibration freezes the evaluation contract, resume checks both trees and stops if required files are missing.

Resume waits for a matching job still using the device before preflight. It can reuse the result only after preflight succeeds. A retryable measurement failure during calibration repeats the same judge once. A second failure preserves the trees and diagnostics for recovery.

Both target types require paired jobs. With `target.ms`, the loop rechecks the candidate's median latency against the fixed time limit. With `target.ratio`, it checks the median of the per-job speedups. By default, final confirmation requires three distinct paired jobs for the same source, with at most two extra attempts.

Publication requires a normal loop stop and the full set of monitor profiles. An interrupted run can still export an independently confirmed revision. An alarm invalidates earlier confirmation of the same revision. A later timeout cannot restore it. Offline export verifies the committed source, submission records, monitor history and archived receipts without loading the plugin or current machine settings. Keep the complete run directory, including Git history, `operators/<operator>/.jobs/<job-id>/hardware-submission.json` and `operators/<operator>/correctness_monitor.jsonl`. Export stops if the bound monitor record cannot be verified.

Review run-local KB changes in `hardware/knowledge/` and job evidence in `hardware/jobs/`. Separate profile summaries in `hardware/profiles/<source-sha256>/<job>.json` identify the iteration, evaluation job and measured workload. The current sampler covers only the first group of the first shape.
