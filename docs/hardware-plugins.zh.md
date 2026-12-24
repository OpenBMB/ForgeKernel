# 外部硬件插件接入指南

[English](hardware-plugins.md) · [接口定义](../src/forgekernel/hardware/api.py) · [协议与设计](design/hardware-plugins.zh.md)

ForgeKernel 默认使用内置 NVIDIA 路径。首次接入其他平台时，先在独立仓库实现插件，再在执行机器上注册。社区仓库不需要新增设备 SDK、编译器、任务或平台知识库。

v1 支持本机单设备、源码可见的 Python 参照、PyTorch 张量、单文件 Python 或原生候选。外部任务目前不支持 SSH、排行榜、黑盒参照或自动生成参照。已有 CUDA 和 CuTe DSL 任务可以继续省略 `hardware`。

新任务只从 `task.toml` 的 `[task]` 表选择硬件。省略 `hardware` 或指定 `"nvidia"` 都会使用内置路径。安装插件、修改全局默认值或在运行目录放入同名计划文件，都不会切换原有任务的平台。

## 1. 注册可信代码

插件会以运行用户的权限执行。只安装经过审核的包。控制端和作业端都用 Python 隔离模式加载插件，必须安装在相应解释器环境或显式指定绝对文件路径。隔离模式限制导入搜索路径，无法提供操作系统级沙箱。

在第三方包的 `pyproject.toml` 注册两个入口点。工厂接收包含 `name`、`api_major`、`options` 的字典。两端可以分别安装，逻辑版本 `release` 必须相同。

```toml
[project.entry-points."forgekernel.hardware.v1"]
example = "example_hw.provider:create"

[project.entry-points."forgekernel.hardware.worker.v1"]
example = "example_hw.worker:create"
```

开发期间也可以在 ForgeKernel 根目录的 `global_config/hardware.local.toml` 绑定两个工厂。该文件已被 Git 忽略。使用安装包的入口点时，去掉下例中的 `provider` 和 `worker` 两行。

```toml
[hardware.example]
provider = "plugin:/opt/example/provider.py:create"
worker = "plugin:/opt/example/worker.py:create"
worker_python = "/opt/example/venv/bin/python3"
device = "board-001"
queue_seconds = 30
```

- `enabled = false` 禁用同名平台。显式绑定优先于自动发现。同名入口点冲突时需指定绑定。`nvidia` 保留给内置路径。
- `worker_python` 默认使用 PATH 上的 python3。控制端配置放在 `options`，仅将可公开的作业参数放入 `worker_options`。请勿在插件文本、日志、描述器或运行时信息中返回凭据。
- 选卡优先级为进程环境、平台配置、`local.env`、默认 ID `"0"`。使用 `FK_DEVICE` 指定不透明 ID，`FK_GPU` 只接受数字。同一层同时指定时必须一致。
- 同一物理设备的不同插件要设置相同的 `resource_domain` 和 `resource_id`，共用 `FORGEKERNEL_LOCK_DIR`。与内置路径共享设备时，用 `resource_domain = "nvidia"` 和 `nvidia_indices = { "board-001" = "0" }` 显式映射到内置锁。

## 2. 实现两个角色

完整签名见 [api.py](../src/forgekernel/hardware/api.py)。使用普通对象和字典即可，无需继承。可对照[有效描述器](../src/forgekernel/hardware/schemas/v1/valid.json)、[JSON Schema](../src/forgekernel/hardware/schemas/v1/protocol.json) 和[仅用于测试的插件](../tests/hardware_fixture.py)。

| 角色 | 插件负责的内容 |
|---|---|
| Provider | 声明精确的架构与语言组合，提供目标说明及 UTF-8 字节资源。至少提供 `kb/index.md`，原生目标还需 `stub.txt`。可提供 `prompts/*.md` |
| Host | 枚举物理 ID、可用状态、占用进程和稳定资源 ID，返回单设备可见性环境变量。核心在加锁后复查 |
| Worker | 静态报告描述器和依赖，收到绑定后才初始化运行时。返回真实的设备身份、版本和逻辑设备，并实现幂等关闭 |
| Clock | 提供设备同步、事件创建、记录和毫秒读数。事件必须覆盖候选和参照所用的队列。预热、批量除数、配对顺序和聚合由核心控制 |
| Compiler | 原生候选实现 build 和 load。产物必须在指定构建目录内，加载后返回可调用的 `run(*inputs)`。Python 候选由核心加载 |
| Profiler | 可选。通过 probe 声明可用的 counters 或 timeline。collect 在指定范围调用回调，返回指标、事件或受限附件。当前循环单独采集首个形状的首个输入组 |

### 运行时与资源约定

- 候选源码必须能作为单文件交付。评测、原生构建、分析和最终监控使用独立目录，只提供声明的候选文件和核心评测所需文件。第三方库应安装在 Worker 环境中。不要依赖同一提交里的辅助模块或头文件。
- Agent 的 `notes/<name>.py` 探针通过参照保护检查后，使用绑定的 Python 和已初始化的 Worker 运行。探针只提供文本反馈，脚本异常会反馈给 Agent，不生成性能回执。
- 原生目标的 `binding_info()` 应返回 `toolchain="example-cc"` 和 `toolchain_version="2.1"`，也可以只返回 `toolchain="example-cc 2.1"`。构建产物中的 `toolchain={"name": "example-cc", "version": "2.1"}` 必须与之匹配。每次构建使用独立目录。
- CPU 自动视为模拟设备。使用其他设备的模拟器时，插件须在 `binding_info()` 中返回 `simulated=True`，或在相应的 `[hardware.example]` 表中声明 `simulation = true`。任一标记生效就会禁止正式优化与计分，仍可运行设备自测。
- 核心保留角色、评判规则和输出格式。用 `prompts/judge.md`、`prompts/student.md`、`prompts/teacher.md` 追加角色说明。若只想补充某个步骤，可使用 [meta/common](../meta/common/) 中对应的 `*_prompt.md` 文件名，例如 `prompts/diagnose_prompt.md`。其他文件名会在解析时被拒绝。

## 3. 验证并运行

```bash
forge --list-hardware
forge --check-hardware example
forge --test-hardware example --level static
forge --test-hardware example --level worker
forge --test-hardware example --level device --arch v1 --language native --device board-001
```

| 状态 | 已检查的范围 |
|---|---|
| `discovered` | `--list-hardware` 发现注册信息，尚未验证工厂 |
| `resolvable` | `--level static` 验证控制端、目标及资源 |
| `worker_ready` | `--level worker` 还验证作业端工厂、版本和依赖。`--check-hardware` 另列设备清单 |
| `device_ready` | `--level device` 在指定设备上执行自测。检查返回的 `simulated` 标记以区分模拟环境 |

前四条命令不执行设备算子。最后一条只在获准使用的设备上执行，验证绑定、张量操作、事件、构建和可选分析。为支持原生设备自测，Worker 需额外提供 `test_source(target) -> str`，返回实现 `run(x) = x + x` 的原生源码。测试输入为长度 8 的 float32 向量。此方法只在显式设备自测中调用。事件单位和多流覆盖仍需厂商使用原生工具核验。

任务目录沿用原有结构。下面是 `task.toml` 节选。

```toml
[task]
hardware = "example"
arch = "v1"
language = "native"

[reference]
run = "reference/run.py:run"
source = "reference"
```

```bash
forge new /opt/example/tasks/my_op --dry-run
forge new /opt/example/tasks/my_op
# 使用上一步打印的运行目录
forge run "$run_dir"
forge status "$run_dir"
forge export "$run_dir" --out kernel.src
```

预览只解析控制端。创建运行时冻结目标比值、时间阈值、计时窗口、监控策略、插件版本、依赖和资源。启动和恢复在调用模型前验证实际设备。校准完成后固定输入组、参照和容差，恢复时复用已完成的校准。允许调整模型与预算。若要更换插件、设备、工具链或目标，请新建运行。缺少 `objective` 或 `task_defaults` 的早期实验性外部计划也需重新创建。

恢复时，核心核对 `run.json` 中的硬件协议和计划摘要。外部运行缺少计划或声明不一致时会停止。启动前的配置错误和恢复预检失败会保留已有运行的结论，可在 `run.log` 中查看错误。`forge harvest` 只整理已有运行记录，不重新评测或更改达标状态。

如果建卡或封装参照时中断，恢复流程会在校准前重建未完成的候选树和参照树。评测合同冻结后，恢复流程会检查两棵树，缺少必要文件时停止并报告错误。

若上次运行的作业仍占用同一设备，恢复流程会先核对待接管记录，等待匹配的作业结束，再预检设备。只有预检通过后才允许复用作业结果。校准时遇到可重试的测量错误，核心会用同一份 Judge 再测一次。连续失败时保留评测树和诊断，修复设备后可恢复。

## 4. 查看结果

- 运行目录下的 `hardware/jobs/` 按算子、作业和尝试保存请求、回执、诊断和摘要清单。工具日志不参与评分。控制端重新按输入组、形状两级计算配对比值，默认需要同一候选的三个不同有效作业。
- 两种目标均要求完整配对。循环复测和最终确认按 `target.ms` 比较候选耗时中位数，按 `target.ratio` 比较各作业加速比的中位数。
- 最多追加两个确认作业。完成配对测量后，还须跑完冻结的全部正确性检查。缺项、中断或 `alarm` 会阻止发布新确认。同一提交出现 `alarm` 会使旧确认失效，后续检查超时不能恢复旧确认。已确认但未达标的源码也可导出。
- 循环异常退出时，本次运行会标记为失败，不能发布新确认或宣布达标。此前独立确认且监控仍有效的版本可继续导出。
- 离线导出使用已冻结的计划、Git 中的源码、控制端提交记录和归档的评测与监控回执，不需要安装插件或读取本机配置。请保留完整运行目录，包括 `operators/<算子>/.jobs/<作业号>/hardware-submission.json` 和 `operators/<算子>/correctness_monitor.jsonl`。无法核对确认绑定的监控记录时，导出会停止。
- 独立性能分析摘要位于 `hardware/profiles/<源码 SHA-256>/<作业号>.json`，记录迭代、评测作业、分析作业和采集范围。当前只采集首个形状的首个输入组，不能据此推断其他输入的性能。
- 插件资源冻结在 `hardware/resources/`。新增知识及来源保存在 `hardware/knowledge/`，可单独审阅并移入第三方仓库。
