# External hardware plugins

Plugins are opt-in. Tasks that omit `hardware` or set it to `"nvidia"` keep the built-in CUDA and CuTe DSL workflow. API v1 supports one local device, a Python source reference, PyTorch tensors and one Python or native candidate file.

## Implement the adapter

Keep the adapter and SDK in a separate package. See the [Python protocol](../src/forgekernel/hardware/api.py), [example descriptor](../src/forgekernel/hardware/schemas/v1/valid.json) and [CPU test fixture](../tests/hardware_fixture.py).

- The **provider** declares supported architecture and language pairs, lists devices and sets the job environment. Supply target instructions and UTF-8 resources including `kb/index.md` and, for native builds, `stub.txt`.
- The **worker** reports dependencies, opens the assigned device and verifies its identity. Provide a PyTorch device, an event clock in milliseconds and idempotent cleanup. Verify that events cover all queues used by the reference and candidate. Profiling is optional.
- For native builds, compile in the assigned build directory and load a callable `run(*inputs)`. The artifact's toolchain name and version must match `binding_info()`.

## Supply the agent templates

In `Provider.resources(target)`, map each path in [`AGENT_TEMPLATES`](../src/forgekernel/hardware/api.py) to nonempty UTF-8 bytes. The plugin can generate the templates or load them from its own package. ForgeKernel snapshots them at run creation and checks their hashes on resume.

| Files under `prompts/` | Contract |
| --- | --- |
| `student_prompt.md` | Use `{KERNEL_FILE}` and `{LANGUAGE}`. Request `decision_id`, `change`, `files_touched`, or a `PROBE_REQUEST` or `EXHAUSTED` marker. Keep `{ORACLE}` private to the teacher. |
| `distill_prompt.md` | Write the [milestone](milestones-template.md) to `{MILESTONE_PATH}`. |
| `diagnose_prompt.md`, `m0_audit_prompt.md` | Report `cause_class`, `evidence`, `deficient_locus` and `patch_direction`. |
| `patch_prompt.md` | Revise the milestone and report `patch_class` and `changed_entries`. |
| `kb_recipe_prompt.md`, `kb_harvest_prompt.md` | Verify techniques under `{KB_READ_DIR}`. Report `RECIPE_CERTIFIED` for a passing probe and `RECIPE_RECORDED` for each harvested entry. |
| `recipe.md` | Seed the run's `{KB_DIR}/TEMPLATE.md` for new knowledge base entries. |

The [driver](../src/forgekernel/loop/driver.py) supplies placeholders and parses responses. Optional `prompts/student.md`, `prompts/teacher.md` and `prompts/judge.md` add role notes. Use a new run for template changes.

## Register the factories

Install only trusted plugins. They run with your permissions. Each factory receives a dictionary with `name`, `api_major` and `options`. Register both in the plugin's `pyproject.toml` and install each role in its Python environment with matching plugin releases.

```toml
[project.entry-points."forgekernel.hardware.v1"]
example = "example_hw.provider:create"

[project.entry-points."forgekernel.hardware.worker.v1"]
example = "example_hw.worker:create"
```

For local development, bind both factories by absolute path in the Git-ignored `global_config/hardware.local.toml`. Omit `provider` and `worker` to use installed entry points.

```toml
[hardware.example]
provider = "plugin:/opt/example/provider.py:create"
worker = "plugin:/opt/example/worker.py:create"
worker_python = "/opt/example/venv/bin/python3"
device = "board-001"
```

Use `FK_DEVICE` to override the device. Adapters sharing a physical device must agree on `resource_domain`, `resource_id` and the lock directory.

## Verify and run

```bash
forge --list-hardware
forge --check-hardware example
forge --test-hardware example --level static
forge --test-hardware example --level worker
forge --test-hardware example --level device --arch v1 --language native --device board-001
```

Only the device test runs an operator. Native workers must provide `test_source(target)` implementing `run(x) = x + x` for eight float32 values. CPUs are automatically simulated. Mark other simulators with `simulated=True` in `binding_info()`. Simulators support self-tests only.

In `task.toml`, add `hardware = "example"`, `arch = "v1"` and `language = "native"` under `[task]`. Supply both `run` and `source` under `[reference]`. Use the usual `forge new`, `forge run` and `forge export` commands.

ForgeKernel checks correctness and measures the reference and candidate in pairs. Keep the full run directory and Git history for export. Start a new run when changing the objective, device, plugin or toolchain.
