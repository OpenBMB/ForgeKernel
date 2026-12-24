# RFC 草案｜ForgeKernel 通用硬件插件机制（第二版）

| 项目 | 内容 |
|---|---|
| 状态 | 待社区评审。第一版实现的使用方式和范围见[接入指南](../hardware-plugins.zh.md)，下文保留完整设计与验收目标 |
| 目标读者 | ForgeKernel 维护者、外部插件作者、负责验证评测一致性的贡献者 |
| 代码基线 | ForgeKernel `b2c8ae8`，参考 EvoInf-EvoInfer `39332d2` |
| 关联设计 | [任务创建与运行](v1-launch.md)、[黑盒参照](../blackbox-mode.md)、[正确性监控](../correctness-monitor.md)、[知识库沉淀](../kb-harvest.md) |

快速导航 · [现状](#2-为什么需要多个扩展点) · [架构](#3-架构与信任边界) · [插件注册](#4-用户与插件作者看到的接口) · [接口协议](#5-v1-插件协议) · [执行流程](#6-接入-forgekernel-的完整流程) · [实施计划](#7-实施与兼容策略) · [验收](#8-验证与社区验收) · [评审议题](#9-需要社区确认的设计取舍)

## 1. 提案摘要

让第三方在独立 Python 包中声明支持的硬件、架构和语言，提供设备发现、环境配置、候选编译、设备事件与可选性能分析。用户在机器上安装或登记插件，在任务中按名称选择平台。新增平台无需修改 ForgeKernel 的代码、依赖、知识库目录或平台枚举。

ForgeKernel 保留任务快照、作业生命周期、设备锁、评测输入、参照封装、精度判定、计时窗口、优化决策和最终确认。插件负责操作硬件。**插件可以提供两次事件之间的时间差，计入哪些操作、调用多少次、如何聚合以及是否达标都由核心决定。**

建议先交付一条可在独立仓库验证的完整路径，覆盖本地单卡、有源码参照、单文件候选、PyTorch 张量输入输出、设备事件计时和可选性能分析。候选可以是 Python，也可以由插件编译成原生扩展。现有 NVIDIA 任务继续使用原路径。外部插件的 SSH、多卡、无参照生成、黑盒参照、排行榜和非 PyTorch 张量体系分开评审。

### 1.1 社区仓库边界

| ForgeKernel 仓库维护 | 第三方仓库维护 |
|---|---|
| 插件协议、发现、版本校验、能力协商、错误分类 | 运行时和驱动依赖、设备探测实现、可见性环境变量 |
| 任务解析、锁与提交、作业入口、通用评测器 | 编译工具链、语言模板、加载器、设备同步和事件实现 |
| 计时及精度规则、通用性能摘要、Agent 策略 | 性能工具、指标映射、架构知识库、语言提示 |
| 原有 NVIDIA 实现、无硬件测试夹具、插件契约测试 | 厂商任务、硬件 CI、安装指南、发布和兼容性矩阵 |

社区 PR 不携带新的厂商 SDK、驱动探测脚本、设备专属环境变量、真实厂商样例、硬件知识库或可选依赖。外部验证结果以脱敏测试摘要附在 PR 讨论中。下文的 `example`、`v1`、`native` 仅代表虚构的插件、架构和语言。

### 1.2 评审通过的判断标准

1. 一个独立 wheel 可以在干净的 ForgeKernel 检出上完成发现、选择、生成、编译、校准、评测、一次优化迭代、恢复与导出。检出中不增加第三方文件。
2. 未安装外部插件时，旧任务、旧运行目录、本机和 SSH 的 NVIDIA 作业维持原行为。即使装有损坏的无关插件也不受影响。
3. 缺少编译器、计时器或指定架构时，在执行相关步骤前给出可定位的错误。可选分析工具缺失时，正确性与计时仍可工作。
4. 第三方代码不控制容差、参照可见性、候选可写范围、计时采样策略、得分或成功判定。
5. 无加速卡的社区 CI 能验证发现、隔离、协议、错误归因和回归。真实设备的性能语义由外部硬件 CI 另行证明。

### 1.3 本轮评审结论

| 评审发现 | 采用的设计 | 验收位置 |
|---|---|---|
| 入口点、机器配置和子进程各自解析，可能绑定不同实现 | [统一解析入口](#31-统一解析入口)冻结目标与工厂身份，作业端独立核对 | PR 1、3 |
| 仅凭方法名和自由字典，两个独立团队难以互操作 | [版本化协议](#51-数据模型与版本)、标准字段、失败语义与可独立运行的契约测试 | PR 1、2 |
| 预检先于 Judge，现有投递却需要已生成的算子树 | [独立预检](#61-从任务到运行计划)使用核心固定载荷，复用同一设备租约和启动器 | PR 4 |
| 旧路径能用另一次测量补齐缺失比例，日志也可能被工具输出覆盖 | [独立评测回执](#67-评测回执和结果交付)和[统一达标规则](#68-配对计时与最终判定) | PR 5、6 |
| 作业号只在算子树内唯一，恢复还要辨别设备、协议和输入是否改变 | [分层身份与恢复](#65-记录恢复和跨运行比较) | PR 4、6 |
| 关闭某个分析开关仍可能投递专有作业，原生候选也可能绕过 Python 观察点 | [能力分发矩阵](#54-能力协商)和[统一调用边界](#63-参照评测与精度) | PR 5、6、7 |

下文中“必须”用于首版互操作要求，“建议”用于可调整的产品策略。内置任务继续使用原有策略。新增限制仅适用于显式选择外部硬件的任务。

## 2. 为什么需要多个扩展点

### 2.1 现有实现的耦合位置

以下结论按基线提交读取。路径均相对 `src/forgekernel/`。

| 阶段 | 基线代码 | 需要解决的问题 |
|---|---|---|
| 任务与架构 | [task.py](../../src/forgekernel/task.py) 的 `load_task`、`_kb_dir` | 只允许 `cutedsl` 和 `cuda`，架构按 `sm…` 校验，知识库目录参与准入 |
| 语言与资源 | [loop/lang_mode.py](../../src/forgekernel/loop/lang_mode.py) | 未识别为 CUDA 的语言沿用 CuTe DSL，文件后缀、提示、知识库和来源记录相互关联 |
| 任务生成 | [taskcard.py](../../src/forgekernel/taskcard.py) 的 `write_card`、`write_submit`、`write_loop_toml` | 文件名、编译参数、作业脚本、参照树和分析命令都带有平台假设 |
| 投递 | [submit/direct.py](../../src/forgekernel/submit/direct.py)、[submit/config.py](../../src/forgekernel/submit/config.py) | 从 Git 分支打包作业，设置设备环境，在本机或远端锁卡。控制进程与作业可能使用不同解释器 |
| 参照 | [sealref.py](../../src/forgekernel/sealref.py)、[sealref_tool.py](../../src/forgekernel/sealref_tool.py) | 独立参照的检查、交叉验证和分析也需要正确的设备与时钟 |
| 作业评测 | [card_template/eval/leaderboard.py](../../src/forgekernel/card_template/eval/leaderboard.py)、[timing.py](../../src/forgekernel/card_template/eval/timing.py) | 普通任务和排行榜共用入口。普通任务从输入构造到同步、预热和计时均依赖具体运行时 |
| 优化循环 | [launch.py](../../src/forgekernel/launch.py) 的 `_drive`、[loop/cli.py](../../src/forgekernel/loop/cli.py)、[loop/driver.py](../../src/forgekernel/loop/driver.py) | 启动时探测 NCU，后续还有参照签名、时间线、停顿分析及多处独立的分析作业 |
| 结果与恢复 | [loop/parse.py](../../src/forgekernel/loop/parse.py)、[runs.py](../../src/forgekernel/runs.py)、[launch.py](../../src/forgekernel/launch.py) | 需保持原有评测字段，同时识别插件、工具链或测量环境变化 |

只增加设备环境变量会留下三个明显缺口。原生候选无法通过现有后缀分发，独立参照可能仍在默认设备上执行，优化循环可能把没有 NCU 输出误判为测量失败。因此必须同时设计任务、执行与证据消费接口。

### 2.2 从 EvoInfer 借鉴什么

EvoInfer 的 `harness/e2e_harness/extensions.py` 将硬件适配器与优化器分开，支持 `module:Factory`、`plugin:/absolute/file.py:Factory` 和外部清单命令。`resources.py` 筛选空闲设备，`engine.py` 向任务传递环境、容器参数和运行提示。

| EvoInfer 接口 | ForgeKernel 对应职责 | 设计选择 |
|---|---|---|
| `inventory()` | 运行主机上的设备清单 | 保留最小字段，执行前在锁内复查 |
| `environment(ids, managed=False)` | 启动新进程前配置设备可见性 | v1 只传一张物理设备，固定 `managed=False` |
| `container_args(ids)` | 容器执行器 | 作为可选扩展预留，v1 无容器投递，不能宣称已生效 |
| `instructions()` | 提供硬件和编程说明 | 由控制端加载静态资源，按目标注入受约束的提示区 |
| 工厂与方法检查 | 插件发现、版本和能力校验 | 增加 Python 入口点、控制端与作业端分离、显式协议版本 |

EvoInfer 的主机接口可通过第三方包装器复用。`inventory` 和 `environment` 的输入输出可直接映射，`instructions()` 由包装器适配为按目标读取的 `instructions(target)`，`container_args` 不进入首版执行路径。这种兼容性只覆盖主机管理。完整评测仍需 Worker、时钟等能力。

进一步对照 EvoInfer 的执行和验收代码，得到以下决策。文件均位于参考项目的 `harness/e2e_harness/`，社区代码无需安装或导入该项目。

| 参考实现 | 借鉴点 | ForgeKernel 的处理 |
|---|---|---|
| `extensions.py` 的 `CommandHardware`、`check_methods` | 清单显式给出可用状态和占用进程，方法按需检查 | 统一 Host 清单格式，保留命令型探测的包装方式。无效清单阻断分配 |
| `config.py`、`startup.py` 的 `check_platform` | 优化器和硬件分别声明支持边界，启动前核对 | 核心根据任务三元组与 Worker 能力决定能否运行，工厂可导入不代表任务受支持 |
| `resources.py` 的 `GpuPool.lease` | 限时等待、取消、锁内复查、区分调度器和托管优化器持有的锁 | v1 由 ForgeKernel 单方持锁，不叠加外部调度器锁。拓扑选组、多卡和外部托管租约另议 |
| `engine.py` 的 `resource_id`、`comparison_ids` | 区分一次执行尝试与可比较的测量条件 | 分离执行标识、比较键和候选源码身份。重试有新标识，不能重复计入同一份样本 |
| `extensions.py` 的 `GenericOptimizer.validate`、`evidence.py` | 独立评测回执、完整工作负载、精度摘要、产物关联和模拟标志 | 验证每个形状与输入组的配对读数，导出绑定已确认源码。结果由核心控制，插件只提供原始能力 |

EvoInfer 的 `command` 配置能独立提供清单。ForgeKernel v1 允许第三方 Host 用固定参数数组执行同类命令，解析 `{"devices":[...]}` 并按第 5 节校验。命令只能来自可信机器配置。首版不另设可直接执行评测命令的注册类型，也不照搬 EvoInfer 的工作流阶段或优化器协议。

## 3. 架构与信任边界

```mermaid
flowchart TB
    T["task.toml 中的目标三元组"] --> R["核心解析器与可信注册表"]
    R --> D["控制端插件 · 描述与资源"]
    D --> P["核心冻结 HardwarePlan"]
    P --> C["生成任务卡、参照树、优化配置"]
    C --> S["核心投递器 · 归档、锁、超时、停止"]
    S --> H["执行主机插件 · 清单与环境"]
    H --> W["新作业进程 · 先设置可见设备"]
    W --> E["核心评测器"]
    E --> B["插件 · 编译和加载"]
    E --> A["插件 · 张量设备、同步和事件"]
    E --> F["插件 · 可选性能分析"]
    E --> V["核心判定 · 正确性、成对计时、证据校验"]
    V --> L["优化循环与最终确认"]
    L --> C
```

三个角色适用于同一台机器的不同 Python 环境。普通作业通过 Git 归档分发，不能假定作业端能导入控制端的 `forgekernel`、看到源码仓库，或具有相同的 Python 版本。

| 角色 | 调用位置与生命周期 | 可做的事 | 约束 |
|---|---|---|---|
| 描述器 `Provider` | 控制端，按所选平台加载 | 声明目标、提供静态资源、返回主机适配器 | 无需导入设备 SDK 或 PyTorch，能在无卡机器做静态验证 |
| 主机适配器 `Host` | v1 本机提交进程，每次作业 | 查询资源、生成进程环境 | 不创建计算上下文，不设置调用进程的全局环境，不自行调度 |
| 作业适配器 `Worker` | 设置可见设备后在新进程内构造 | 加载 SDK、编译、加载候选、同步、计时、采集性能数据 | 不依赖控制端安装，不决定判定结果，进程结束时释放资源 |

**信任模型。** 安装或登记的插件会执行本机代码，属于操作者信任的软件。插件机制本身不能隔离恶意 Python 包。任务、Agent 生成的候选和下载的运行快照均不得选择任意导入路径、修改注册表或指定主机命令。运行不可信候选仍需要部署方提供操作系统隔离。核心保留现有的 Agent 文件权限、参照保护和评测文件完整性检查。

### 3.1 统一解析入口

控制端内部只提供一个 `HardwareManager`。它持有本次运行的配置和注册表，负责把任务解析为不可变数据。`Registry` 负责发现和冲突检查。业务模块只消费已解析的目标、资源和结果，不自行扫描插件，也不依赖第三方类。Manager 不是全局单例，独立进程不能依赖父进程中已加载的对象。

| 操作 | 输入 → 输出 | 权限与调用时机 |
|---|---|---|
| `discover()` | 机器绑定、入口点元数据 → 注册项 | 列举时不调用第三方工厂 |
| `resolve(task, machine)` | 纯任务定义、机器能力 → 目标与静态资源 | 仅显式外部任务加载对应 Provider，校验本机投递 |
| `freeze(resolved, worker_info)` | 两端静态声明、资源摘要 → `HardwarePlan` | 创建运行时保存，禁止从候选分支反向修改 |
| `preflight(plan)` | 计划和当前可信绑定 → 运行环境指纹 | 在首次付费调用前、恢复执行前运行 |
| `prepare_job(plan, request)` | 计划、作业身份 → 受租约保护的启动环境 | 每个执行主机重新核对本机注册和设备，离开作用域释放租约 |
| `validate_result(request, receipt)` | 冻结请求、回执与附件 → 核心评测结果或标准诊断 | 去重、校验身份、覆盖范围与数值，再交给优化循环 |

`Worker` 的引导器只实现已选目标的加载、校验和打开，不能重新挑选硬件。`HardwareManager` 和 `Registry` 属于内部实现，外部包只依赖第 5 节的协议。内置路径在查找外部注册表之前分流，避免无关插件错误影响原有任务。

## 4. 用户与插件作者看到的接口

### 4.1 任务只声明计算目标

```toml
# task.toml，节选
[task]
hardware = "example"
arch = "v1"
language = "native"

[reference]
run = "reference/run.py:run"
source = "reference"

[target]
timing = "device"
ratio = 1.2
```

`hardware` 是平台名，`arch` 是该平台的架构，`language` 是候选的编程方式。核心按三元组精确匹配，避免把平台拼进语言名称或从 `.py` 推断设备。同一平台可同时声明多种语言，同一语言也可在多个平台复用。物理卡号和机器路径保留在机器配置中。

新任务只从 `task.toml` 的 `[task]` 表选择硬件，忽略全局配置中的平台默认值。省略 `hardware` 或显式设置 `nvidia` 走内置路径。旧任务的 `cuda → cuda-sol`、`cutedsl → cutedsl` 映射、架构检查和原知识库沿用。显式未知平台、语言或架构报错，列出该插件实际支持的组合，禁止静默回落到内置平台。

### 4.2 安装注册

建议在第三方包的 `pyproject.toml` 注册两个标准 Python entry point。两者可以随同一 wheel 发布，也可以按角色拆成两个发行包。

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "forgekernel-example"
version = "0.4.0"
requires-python = ">=3.10"

[tool.setuptools.packages.find]
where = ["src"]

[tool.setuptools.package-data]
example_hw = ["descriptor.json", "resources/**/*.md", "resources/**/*.txt"]

[project.entry-points."forgekernel.hardware.v1"]
example = "example_hw.provider:create"

[project.entry-points."forgekernel.hardware.worker.v1"]
example = "example_hw.worker:create"
```

控制端使用 `importlib.metadata.entry_points` 发现第一个组。作业解释器独立发现第二个组。安装到操作者管理的受信环境即可注册。枚举阶段只读取元数据，只对任务选中的名称调用 `load()`。若两个角色的解释器不同，需分别安装相应发行包。清单命令能显示发现来源和版本，不加载所有插件。

### 4.3 配置注册

开发期间或无法安装 wheel 时，在已被 Git 忽略的 `global_config/hardware.local.toml` 中登记可信工厂。配置按平台整项解析，文件从控制端可信安装根定位，禁止从任务、候选或解包目录向上查找。

```toml
[hardware.example]
provider = "example_hw.provider:create"
worker = "plugin:/opt/example/worker.py:create"
worker_python = "/opt/example/venv/bin/python3"
device = "board-001"
resource_domain = "lab-accelerators"

[hardware.example.options]
probe_timeout_seconds = 10
```

- 工厂引用允许已安装的 `module:factory` 或绝对文件路径 `plugin:/absolute/file.py:factory`。文件引用面向单文件开发，解析真实路径并记录内容摘要。入口点场景可仅配置 `device`、`worker_python` 或 `options`。
- 内置名 `nvidia` 保留，外部名称按机器禁用规则、显式绑定、唯一同名入口点的顺序解析。平台表设置 `enabled = false` 时连同自动发现的同名入口点一起禁用。禁止覆盖内置名。两个发行包争用同名入口点且无显式绑定时拒绝该平台，报告候选来源，其他平台仍可用。
- 显式绑定工厂时同时给出 `provider` 和 `worker`。仅设置机器参数时两者均通过入口点解析。`worker_python` 未指定时沿用当前作业的 `python3`，记录实际解释器和运行时版本。文件绑定与入口点绑定采用相同的身份及版本检查。
- 外部平台选卡依次读取进程 `FK_DEVICE`、进程 `FK_GPU`、平台 `device`、`local.env` 中的 `FK_DEVICE` 或 `FK_GPU`。同一层两者冲突时报错。`FK_GPU` 保留非负十进制语义，`FK_DEVICE` 接受不透明 ID。由机器解析器保留变量来源，避免把现有默认的 `0` 当作显式选卡。未配置时仅尝试 ID `"0"`，找不到即报错。内置路径维持原 `FK_GPU` 规则。
- `device` 匹配清单中的 `id`。`resource_domain` 由机器管理员指定，未指定时默认为注册名。它用于统一同一类物理资源的锁域，不参与任务三元组。
- `options` 默认仅交给控制端，Worker 收到的 `options` 默认是空字典。确需传递时，机器侧在同一平台表下用 `worker_options` 显式列出非敏感值。两端的选项均由插件校验，影响生成代码的选项须参与构建摘要。凭据由机器的凭据机制提供。选项不得整体序列化给 Agent、写入快照或进程命令行。
- 机器绑定可声明 `simulation = true`。该值、Worker 的 `simulated=True`、逻辑设备类型为 CPU 三者任一成立即为模拟环境。非 CPU 模拟器必须主动声明。允许自测，禁止进入正式优化、计分和最终确认。
- 对受管环境可增加仅允许显式登记的平台策略。由不可信来源提供任务时，应使用受控的 Python 环境，避免用户目录和任务目录进入插件搜索路径。

### 4.4 命令行与运行体验

发现、静态解析、作业端检查和设备自测分别对应 `discovered`、`resolvable`、`worker_ready`、`device_ready`。`--check-hardware` 执行作业端检查并枚举设备。只有设备自测执行测试算子，设备自测成功仍需单独检查模拟标记。沿用顶层选项避免占用已有的 `forge <op> ...` 算子名。

```bash
forge --list-hardware
forge --check-hardware example
forge --test-hardware example --level static
forge --test-hardware example --level worker
# 仅在明确指定获准使用的设备后运行设备测试
forge --test-hardware example --level device --device board-001 --arch v1 --language native
forge new /opt/example/tasks/example_op --dry-run
forge new /opt/example/tasks/example_op
# 将下一行替换为 forge new 打印的实际运行目录
run_dir=".artifacts/example_op_<id>"
forge run "$run_dir"
forge export "$run_dir" --out kernel.src
```

| 操作 | 检查内容 | 是否占用设备 |
|---|---|---|
| 列出平台 | 注册名、来源和冲突，损坏的无关包按项报告 | 否 |
| 检查平台 | 显式加载所选工厂，核对作业端版本、静态依赖、资源及清单。工具链实测在设备自测阶段完成 | 只读探测，不运行算子 |
| 契约测试 | 按 `static`、`worker`、`device` 分级验证接口，详见第 8.1 节 | 仅 `device` 级别加锁并执行算子 |
| 创建预览 | 校验配置、目标组合、资源和声明能力，显示预计可用的优化步骤 | 不执行设备探测或编译 |
| 创建运行 | 生成任务快照和静态硬件计划，检查作业端静态依赖 | 不占卡 |
| 启动或继续 | 重新核对环境，锁内确认设备，进行动态能力测试与评测 | 是 |
| 状态与源码导出 | 读取冻结的运行元数据和已确认源码 | 无需设备或已安装插件 |
| 知识整理 | 仅消费已有证据时读取冻结资源。若需新探针则走正常执行预检 | 按是否新增作业决定 |

### 4.5 第三方仓库布局示意

```text
forgekernel-example/
├── pyproject.toml
├── src/example_hw/
│   ├── __init__.py           # 导入包时不初始化设备
│   ├── descriptor.json       # 静态能力声明
│   ├── provider.py           # 标准库即可加载，描述器和主机管理
│   ├── worker.py             # 作业端入口，延迟加载运行时
│   ├── compiler.py
│   ├── profiler.py
│   └── resources/
│       ├── native/stub.txt
│       ├── native/prompts/
│       └── native/v1/kb/index.md
├── tasks/example_op/
└── tests/                    # 契约测试、真实设备测试
```

资源使用发行包的 package data 发布。第三方任务目录可以位于社区检出之外。厂商依赖由第三方包的依赖项或安装手册管理。

## 5. v1 插件协议

### 5.1 数据模型与版本

控制端 `forgekernel.hardware.api` 提供结构化类型、校验器和契约测试。接口使用 `Protocol`，插件无需继承基类。边界数据用 `TypedDict` 表示，以便外部包直接返回普通字典。核心完成运行时校验后，将计划转换为不可变记录。跨进程只传 UTF-8 JSON，函数、事件、字节资源和设备对象不跨进程传递。资源以文件和摘要交付。

PR 1 随协议发布 `schemas/v1/` 下的 JSON Schema（Draft 2020-12）及正反例。数据字段以版本化 Schema 为准，跨对象约束以本节的校验规则为准。控制端和作业桥接器复用同一份标准库校验实现，CI 用 Schema 对照验证，运行时无需安装额外校验库。以下为拟议的公共签名。

```python
from typing import Any, Callable, Literal, Protocol, TypedDict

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

def create(config: FactoryConfig) -> Provider: ...
```

控制端工厂获得 `name`、`api_major` 和经机器配置提供的 `options`。每次解析只调用所选描述器。初始化、描述、指令和资源读取不得枚举设备、使用网络或创建运行时上下文。下面是一份可独立校验的 `describe()` 示例。

```json
{
  "api_major": 1,
  "api_minor": 0,
  "min_core_minor": 0,
  "name": "example",
  "release": "0.4.0",
  "targets": [
    {
      "arch": "v1",
      "language": "native",
      "kernel_file": "kernel.src",
      "build": "native",
      "artifact_type": "shared_library",
      "tensor_abi": "torch",
      "timings": ["device", "e2e"],
      "modes": ["source"],
      "delivery": ["local"],
      "profiles": ["timeline", "counters"]
    }
  ]
}
```

| 校验项 | 规则 |
|---|---|
| 版本 | 入口点分组及 `api_major` 同时匹配。主版本不兼容立即拒绝。`min_core_minor` 表示所需最低协议次版本。新增可选字段允许忽略，未知必需能力拒绝 |
| 身份 | 注册名、描述器名称和作业端名称一致。v1 要求控制端与作业端的逻辑 `release` 一致，独立发行包可拥有不同的分发版本 |
| 目标 | 平台、架构、语言使用 `[a-z][a-z0-9_-]{0,63}`，目标组合唯一。名称不能成为目录跳转或自由命令 |
| 文件 | 候选限一个纯文件名 `kernel.<suffix>`，后缀为字母数字或下划线。禁止路径、通配符和评测文件名称 |
| 构建 | `python` 使用核心的单文件 Python 加载器，`native` 需要编译及加载协议。二者均返回同一调用约定 |
| 能力 | 目标上的语言、计时、任务模式、投递方式和分析能力按组合声明。避免让两个架构或语言的能力产生错误的笛卡尔积 |
| 资源 | `resources()` 返回相对路径到字节的映射，限定为 `stub.txt`、`prompts/*.md`、`kb/**/*.md` 和 `kb/index.md`。提示资源仅接受 `judge.md`、`student.md`、`teacher.md` 或 `meta/common/` 下的 `*_prompt.md` 同名文件。内容追加到核心模板。拒绝绝对路径、路径穿越、重复路径与超限资源 |

**版本协商。** `api_major`、`api_minor` 和 `min_core_minor` 都是非负整数。主版本为 1。次版本取核心、Provider 和 Worker 所支持上限的最小值，低于任一方所需下限则拒绝。例如核心最高 2、Provider 最高 2、Worker 最高 1 时，协商为 1。如果 Provider 至少需要 2，则不能运行。`release` 标识同一逻辑插件发行版，不能替代协议版本或工厂代码摘要。

同一主版本只增加可选字段和能力，未知可选能力默认关闭。新增必需语义必须提高最低次版本，改变已有字段含义、单位或删除方法需新主版本。发布说明列出废弃项、替代项及迁移用例，旧接口在该主版本内继续有效。插件不得依赖核心内部模块。

**序列化约定。** JSON 对象键为字符串，拒绝重复键、非有限数、用布尔值充当数值及未声明的空值。摘要统一采用 SHA-256。对结构化数据使用 `json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))` 的 UTF-8 字节。源文件和产物直接按原始字节计算。目录摘要对按相对路径排序的 `[path, sha256]` 列表取摘要。协议固定会参与摘要的数值类型，禁止先四舍五入再计算。该编码是 ForgeKernel 的约定，外部框架导入时按各自协议重新计算。

**公共数据字典。** 下表字段默认必需，`?` 表示可省略。除 `job_dir` 外，作业路径均为执行端私有目录内的相对路径。绑定信息只在受控作业请求中传递。可公开的冻结计划不含本机路径。两端可以独立发布，作业端无需导入核心包。

| 类型 | v1 字段和约束 |
|---|---|
| `WorkerInfo` | `descriptor: HardwareDescriptor`、`dependencies: list[{name, status, version?}]`。状态为 `ready`、`missing` 或 `deferred`，按当前目标核对依赖 |
| `HardwarePlan` | `schema_version`、`protocol`、`target`、`capabilities`、`mode`、`gate_window`、`comparison_policy`、`confirm_jobs`、`release`、两端代码、资源与构建选项摘要。核心自用，详见第 6.1 节 |
| `DeviceBinding` | `target`、`physical_id: str`、`resource_id: str`、`job_dir: str`、`capabilities`、`protocol`。`job_dir` 是核心提供的私有目录绝对路径，仅在执行时有效 |
| `RuntimeInfo` | `physical_id`、`resource_id`、`logical_id`、`arch`、`model`、`driver`、`runtime`、`clock` 均为非空字符串，`visible_count: int` 必须为 1。可选 `simulated: bool`。原生目标提供 `toolchain` 名称和 `toolchain_version`，或将两者以一个空格连接后写入 `toolchain`。构建产物须逐项匹配名称和版本 |
| `BuildRequest` | `source`、`build_dir`、`entry`、`target`、`signature`、`shapes`、`timeout_s`，见第 5.2 节 |
| `BuildArtifact` | `path`、`entry`、`artifact_type`、`toolchain: {name, version}`、`diagnostics: list[str]`。种类与目标一致 |
| `ProfileProbe` | `status`、`capabilities`、`reason: str 或 null`，见第 5.3 节 |
| `ProfileRequest` | `side`、`workload`、`calls`、`capabilities`、`output_dir`。只允许当前目标实际可用的分析能力 |
| `ProfileResult` | `schema_version`、`status`、`tool`、`scope`、`metrics`、`events`、`artifacts`、`reason?`。无数据时列表为空 |
| `HardwareDiagnostic` | `stage`、`code`、`message`、`retryable`、`job_id?`、`attempt_id?`。未分配作业时可省略身份字段，分类见第 6.6 节 |

**资源渲染规则。** 以目标为单位返回资源。`kb/index.md` 必需。使用核心 Python 默认模板时可以省略 `stub.txt`，原生目标必须提供模板。只允许替换核心定义的文本标记，例如 `{{TASK_NAME}}`、`{{INPUT_NAMES}}`、`{{SIGNATURE_JSON}}`。替换内容来自已验证的任务与冻结的签名，未知标记报错，不执行表达式或模板代码。提示文件按固定角色名称选择，缺失时使用核心通用模板。

### 5.2 作业端、编译与事件

下面的签名引用上表及第 5.1 节的类型。Provider 和 Worker 的两个 `create` 位于不同模块，各自接收独立的配置副本。

```python
from __future__ import annotations
from typing import Any, Callable, Protocol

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

def create(config: FactoryConfig) -> Worker: ...
```

作业端工厂仅接收名字、协议版本与经批准的非敏感作业选项。`Worker.describe()` 在无卡情况下返回描述和依赖检查结果。两端的名称、发行标识、目标架构、语言、张量接口、文件和构建约定必须一致。次版本和可选能力按协议协商。加载驱动和上下文的操作延迟到 `open()`。作业端静态检查应能区分“依赖缺失”和“要在分配设备后才能探测”。

`open(binding)` 接收目标、物理 ID、预期架构、当前作业目录和允许的能力。作业端须验证实际架构与逻辑设备映射，只有一张指定设备可供本作业使用。`binding_info()` 返回物理资源标识、逻辑设备、实测架构、驱动、运行时、工具链和时钟版本，供核心核对和记录环境指纹。`device()` 返回能传入 `torch.device(...)` 的设备描述。作业不能假定物理编号和过滤后的逻辑编号相同。核心在 `finally` 中调用 `close()`，进程异常终止时由投递器清理本作业进程组并释放锁。

**接口调用顺序。** 下列伪代码展示作业端各对象的所有权，省略错误映射。核心在进入这个流程前完成版本协商、环境设置及计划校验。

```python
def evaluate_candidate(core, worker, binding):
    runtime = worker.open(binding)
    try:
        device = runtime.device()
        core.check_binding(runtime.binding_info(), device, binding)
        clock = runtime.clock()
        if binding["capabilities"]["build"] == "native":
            compiler = runtime.compiler()
            if compiler is None:
                raise RuntimeError("declared native target requires a compiler")
            request = core.build_request(binding["target"])
            artifact = core.validate_artifact(compiler.build(request))
            run = compiler.load(artifact)
        else:
            run = core.load_python(binding["capabilities"]["kernel_file"], entry="run")
        return core.check_then_measure(run, device=device, clock=clock)
    finally:
        core.close_preserving_error(runtime)
```

`core` 表示评测器内部操作，外部插件不能替换它。设备预检、校准、独立参照和分析使用各自的流程，不需要全部执行此段。

#### 生命周期与取消

| 状态转换 | 责任方 | 失败与清理 |
|---|---|---|
| 已发现 → 已校验 → 已冻结 | 控制端 | 解析失败不创建可运行计划。临时文件由核心清理 |
| 排队 → 已锁定 → 已绑定 | 投递器、Host | 等待可取消，锁内检查失败立即释放。不得持锁等待 Agent |
| 正在打开 → 运行时就绪 | Worker | `open()` 抛错前必须自行回收已经申请的上下文，核心此时没有 Runtime 句柄 |
| 构建 → 执行 → 完成采集 | 核心调度，插件提供原语 | 分阶段记录错误。可选采集失败只影响分析作业 |
| 清理 → 已释放 | Runtime、投递器 | `close()` 必须幂等。已有错误保留为主因，清理错误附加到诊断。即便执行成功，清理失败也应暂缓采纳读数，复核设备状态 |

`close_preserving_error` 是核心对 `runtime.close()` 的保护调用。收到停止请求时标记本次尝试已取消，先请求正常退出，超出宽限期后只清理本作业创建的进程组。确认子进程退出后释放锁。若进程失联，保留未确认状态并在下次分配前复查清单，不能把锁释放当成设备已经空闲。

#### 设备清单与锁

```json
[
  {"id": "board-001", "resource_id": "board-001", "arch": "v1", "available": true, "busy_pids": []},
  {"id": "board-002", "resource_id": "board-002", "arch": "v1", "available": false, "busy_pids": [4123]}
]
```

1. 公共 `id` 是非空、不含控制字符的不透明字符串。兼容适配器可将原始非负整数转换为十进制字符串，拒绝布尔值。字符串按原值匹配，不进行数字转换、大小写折叠或路径拼接。归一后 ID 必须唯一。`available` 严格为布尔值，`busy_pids` 为正整数数组。可用却带进程、缺少必需字段、重复设备或解析失败均为无效清单。空列表表示无设备。
2. `resource_id` 可给出稳定物理标识，`arch` 用于提前验证。缺少架构时必须由作业端在执行前确认。若隔离后无法核对物理设备，适配器应拒绝运行。
3. 核心先查询设备身份，非阻塞尝试加锁，锁内再次读取清单并核对物理身份、占用和架构。设备繁忙则释放锁并在剩余排队预算内等待。若映射变化则中止本次绑定。以单调时钟控制排队截止时间，同时服从运行总预算和取消信号。查询超时或结果不合法不能推断空闲。
4. 有稳定标识时使用 `resource_id`，否则在机器能证明索引稳定时使用 `id` 作为回退标识。新平台锁名对 `[resource_domain, resource_id]` 取摘要，同一物理卡的所有别名必须映射到相同锁域和标识。与内置设备重合时由机器显式映射到原 `gpu<id>.lock`。锁只协调共用锁目录和命名规则的进程。EvoInfer 采用不同锁名，不能假设两个框架天然互斥。外部系统持有相同锁时不可重复申请，v1 拒绝未约定归属的托管模式。
5. `environment(["board-001"], managed=False)` 产生仅供本作业使用的环境变量。核心在新解释器启动前应用。允许以运行时显式绑定代替环境变量，此时 `open()` 同样要证明绑定正确。禁止覆盖超时、参照密钥、插件加载路径及核心控制字段。日志只记录允许公开的键和已脱敏信息。
6. 无法获得独占权时返回可重试的资源错误。插件不得结束其他用户的进程、修改板卡频率或自行分配未授权设备。

#### 候选编译与加载

```json
{
  "source": "kernel.src",
  "build_dir": ".build/candidate",
  "entry": "run",
  "target": {"hardware": "example", "arch": "v1", "language": "native"},
  "signature": {
    "inputs": [
      {"name": "x", "shape": ["m", "n"], "dtype": "float32"},
      {"name": "w", "shape": ["n"], "dtype": "float32"}
    ],
    "outputs": [{"name": "y", "shape": ["m", "n"], "dtype": "float32"}]
  },
  "shapes": [{"name": "small", "axes": {"m": 4, "n": 256}}],
  "timeout_s": 120
}
```

`signature` 的数组次序定义调用约定。标量使用 `shape: null`，张量轴名必须能在每个 `shapes` 项中解析，输入和输出名称各自唯一。`timeout_s` 为剩余预算内的正整数秒。路径相对本次作业的私有工作目录。核心创建构建目录、限制时间并收集诊断。插件负责确定编译器、固定参数和依赖。调用外部工具使用参数数组，不把候选内容、文件名或 Agent 文本拼进 shell 命令。

```json
{
  "path": ".build/candidate/kernel.so",
  "artifact_type": "shared_library",
  "entry": "run",
  "toolchain": {"name": "example-compiler", "version": "2.1"},
  "diagnostics": []
}
```

核心解析真实路径、拒绝越界及符号链接逃逸、确认产物存在、记录源码与产物摘要。由 `load()` 返回 `run(*inputs) -> Tensor | tuple[Tensor, ...]`。原生实现可在插件内部完成语言绑定。Python 目标可直接使用核心的 `kernel.py:run` 加载器。输入次序、标量、输出数量、形状、dtype 和设备由核心验证。

`language` 表示源码语言，`build` 表示核心采用的加载方式，`artifact_type` 描述加载对象，`tensor_abi` 确定输入输出约定。v1 只标准化以下两条路径。

| 构建路径 | 加载与计时要求 |
|---|---|
| `python` + `python_source` | 核心加载 `kernel.py:run`。允许首次调用触发 JIT，必须按冻结的全部形状预热 |
| `native` + `shared_library` 或 `device_binary` | 插件先构建文件，再加载为统一的 callable。允许 AOT、DSL 生成代码和必要的设备端加载 |

核心在正式计时前为每种形状执行构建、加载及稳定性预热。执行方必须保证后续窗口不触发编译。若 JIT 可能在窗口内重新编译，插件须在检测到重编译时报告 `MEASUREMENT`，丢弃本轮配对并在预算内重新预热。无法保证或检测这一点的目标不能声明正式计时能力。纯内存的原生编译产物和独立图执行协议留待后续版本。

编译耗时和加载耗时单独记录。每作业使用私有构建目录，禁止复用其他候选留下的二进制。构建选项、代码生成器及工具链版本参与第 6.5 节身份校验。构建请求只传输入输出定义，不传输入样本、参照实现、密钥和判定脚本。核心启动构建子进程时仅传允许的环境变量。参照复用独立的 Python 入口与封装路径。

#### 设备计时

`Clock` 只提供同步和事件原语。计时器必须在候选和参照实际执行的流或等价队列上记录有序事件。多流实现必须在结束事件前建立所有相关完成依赖。无法满足该语义时拒绝声明 `device`。可选的性能工具数值不能代替事件时钟。

| 读数 | 核心算法 | 保留字段 |
|---|---|---|
| 单调用窗口 `e2e` | 一对事件包围一次调用，等待完成后读取毫秒数 | `bwd_median_ms`、`ref_median_ms` |
| 批量窗口 `device` | 一对事件包围连续多次调用，毫秒数除以调用次数 | `device_median_ms`、`ref_device_ms` |
| 主机提交开销 | 核心以主机单调时钟计量提交循环，末尾同步在计时外 | 原有主机开销与诊断字段 |

沿用 [timing.py](../../src/forgekernel/card_template/eval/timing.py) 的预热、轮换输入、稳定负载、窗口顺序和统计方法。单次窗口沿用现有事件定义，不将其解释为包含进程启动的整作业墙钟时间。首版普通任务要求两种窗口均可采集，`target.timing` 选定主判定窗口。只支持主机时钟的插件可通过平台检查查询资源，不能参加这套性能评测。

```python
# 计时边界示意，重复次数与统计规则仍取自核心 timing.py。
clock.synchronize()
start, end = clock.event(), clock.event()
clock.record(start)
for _ in range(batch):
    invoke()
clock.record(end)
clock.synchronize()
sample_ms = clock.elapsed_ms(start, end) / batch
```

控制器不对运行时做全局 monkey patch。评测器显式传递当前时钟或使用作业局部上下文。参照与候选在同一作业内按原有 A/B/B/A 顺序测量，独立参照检查和校准也要通过相同的运行时解析。无效事件、非有限值、非正有效窗口或缺失参照配对必须标明失败原因。计时分辨率不足不能自动切换成主机时间。缺少完整配对时禁止产生相对加速达标结论。

### 5.3 可选性能分析

`runtime.profiler()` 返回 `None` 是合法实现。声明了分析能力时，核心在设备绑定后执行 `probe()`，区分可用、工具缺失、无权限和不兼容。探测结果包含 `status`、`capabilities`、`reason` 三个字段，例如 `{"status":"ok","capabilities":["timeline"],"reason":null}`。仅在候选通过正确性检查后提交独立分析作业，参照取证使用独立的受控入口。分析过程不参与正式计时。

采集请求包含 `side`、`workload`、`calls`、`capabilities` 和 `output_dir`。其中 `side` 取 `candidate` 或 `reference`。回调每次仅运行一次指定工作负载，核心记录调用次数。工具输出必须标明实际采集范围。

`probe` 和 `collect` 的状态为 `ok`、`unavailable`、`failed`。非成功状态需有 `reason`，不能产生可用指标。`calls` 为正整数，`workload` 唯一指向冻结的形状与输入组。`collect(request, invoke)` 由插件开启和关闭采集范围，核心核对实际回调次数、运行时间、证据文件大小和读取目录。

首版实现进程内采集。后续若引入 `process_wrapper` 能力，由插件返回 `ProfileLaunchPlan(argv_prefix, environment, output_files)`，核心只允许经机器注册的分析器包裹固定的评测入口，保留超时、设备绑定和结果通道。v1 遇到仅支持包装器的分析器应报告通道不可用，不允许以任意命令替换评测器。

```json
{
  "schema_version": 1,
  "status": "ok",
  "tool": {"name": "example-profiler", "version": "2.1"},
  "scope": {"side": "candidate", "workload": "small/group-1", "calls": 8},
  "metrics": [
    {"name": "memory.read_bytes", "value": 4096, "unit": "byte", "aggregation": "sum"}
  ],
  "events": [
    {"name": "stage_0", "start_ns": 0, "duration_ns": 8200, "queue": "0"}
  ],
  "artifacts": ["profiles/trace.json"]
}
```

- 核心补充作业号、候选提交、目标、工作负载标识及文件摘要，检查证据与请求是否一致。事件时间相对采集起点。通用指标需要有明确单位、聚合范围和定义。厂商独有指标保留在插件命名空间中。
- v1 通用能力为 `timeline` 和 `counters`。时间线按队列展示，重叠区间不能直接相加当作延迟。缺测项保持缺失，不能填零或伪造 NCU 结果。
- 核心将已验证的通用摘要供 Teacher 诊断，原始附件只作为可追溯证据。NCU 特定签名、stall pricing、orchestration census、CUDA Graph 和专有计数器仅在已有路径生效。外部时间线不能隐式启用这些分析。
- 可选分析失败标记 `unavailable` 或 `failed` 并注明原因，继续使用已通过的正确性与计时结果。对于未来明确要求某一证据通道的任务，能力缺失应提前拒绝。

### 5.4 能力协商

核心计算“当前版本可处理的能力 ∩ 目标声明 ∩ 作业端实测可用能力”，再与任务要求比较。只使用正向声明，未知能力默认关闭。不得用单个 `is_cuda`、`ncu_available` 或“插件存在”开关代表平台的全部能力。

能力只在一个位置解析，输出供任务生成器、投递器和优化循环共同使用的执行计划。`build`、`timings` 和 `profiles` 是能力来源，避免再保存可能相互矛盾的布尔开关。控制端和作业端均要检查当前操作是否允许，禁止仅凭文件后缀推断。

| 操作 | 准入条件 | 缺失能力或失败时 |
|---|---|---|
| 设备预检与绑定 | `local`、`source`、清单可核对、可绑定指定设备 | 禁止启动候选，报告资源或环境错误 |
| 参照、Judge、候选 | `tensor_abi=torch`，签名和输出设备符合约定 | 不满足即拒绝，不跳过精度检查 |
| Python 加载 | `build=python`，`artifact_type=python_source` | 拒绝当前组合 |
| 原生构建 | `build=native`，产物类型匹配且编译器可用 | 缺工具链为环境错误，候选语法错误为构建错误 |
| 两种计时窗口 | `timings` 同时包含 `device`、`e2e`，动态事件验证通过 | 禁止正式计时，不切换到主机时钟 |
| 独立分析 | 正确性已通过，`profiles` 与探测结果都包含请求的 `timeline` 或 `counters` | 仅保留可用通道，空集不提交作业、不重试 |
| 正确性监控 | 核心保留基本验证。压力输入与内部观察按实际覆盖率报告 | 必需检查未完成不通过，可选项不伪报通过 |
| NCU、SASS、专有时间线、停顿计价、Graph 捕获 | v1 外部路径永不生成对应请求 | 不尝试调用，也不要求 Agent 补交专有证据 |

静态能力在 `new` 冻结为上限。`run` 的动态预检得到当前可用子集，每次投递复查身份和必需能力。可选能力只在上限内协商，变化逐作业记录。动态探测不能改变任务三元组、调用约定或时钟语义。

**分发点。** `launch._drive` 选择预检，`taskcard` 生成候选树与参照树可用的作业模式，`loop.cli` 将能力传入循环。`loop.driver` 的迭代、可疑读数复测、参照取证和最终确认共用分发器。先检查能力，再构造作业。基线的 `_ncu_profiler` 会直接提交并对空结果重试，单改 `ncu_available` 不能阻止投递。外部路径默认拒绝未知作业类型，原有 NVIDIA 分发保持原行为。

## 6. 接入 ForgeKernel 的完整流程

### 6.1 从任务到运行计划

将当前 `load_task` 的工作分为纯解析、硬件解析和运行验证。保持原入口供现有调用方使用。纯解析只检查允许字段、引用路径、形状、预算和目标，保留 `hardware` 默认值。插件加载仅由需要执行或计划新任务的命令触发。

1. **预览。** `parse_task` 得到任务定义，读取机器配置后由 `resolve` 检查语言、架构、资源和声明能力。预览不会启动 Worker 或写运行目录。硬件解析与现有模型服务配置检查分开。
2. **创建。** `new_run` 快照任务，控制端调用指定解释器的静态 `Worker.describe`，完成协议协商。将静态资源及计划写入临时目录，验证后原子发布。`run.json` 记录计划摘要和协议版本，原任务快照摘要算法不变。
3. **执行前预检。** 核心提供固定的 `HardwarePreflight` 载荷。它在运行私有目录启动，复用提交器的租约、超时、取消、解释器和结果通道，不依赖 `operators/<op>`、Git 分支、`submit.toml` 或 Judge。首次调用模型前验证设备绑定、基础张量操作、事件顺序及单位、编译器可用性和可选分析器。预检不编译用户候选，不产生得分。完成后立即释放设备。
4. **冻结评测约定。** Teacher 写 PyTorch judge，生成全部输入组。核心生成候选树、独立参照树与优化配置，封装参照、完成校准并冻结容差。此时才能确定实际输入与精度摘要，单独写入 `evaluation-contract.json`，不回写静态计划。重新生成 Judge 时废弃旧的校准尝试和未完成约定。
5. **迭代和确认。** 任务卡携带通用桥接模块与计划摘要。每个作业按已选目标重新核对可信绑定，按第 6.7 节收取结果，按第 6.8 节判定。静态预检、校准、参照测量和采集结果均不能代替候选正式评测。
6. **离线读取。** `status`、报告和普通 `export` 从运行目录读取冻结任务、文件名、确认提交和源码摘要。外部导出无需调用会查询注册表的 `load_task`，无需插件或设备。`harvest` 只整理已有证据时也走离线路径。

建议的运行目录增量如下。既有任务无需生成这些文件。

```text
.artifacts/<run>/
├── run.json
├── hardware-plan.json              # 不可变的目标、版本、资源摘要
├── evaluation-contract.json        # 校准完成后冻结的工作负载和精度定义
├── hardware/
│   ├── resources/                  # 冻结后的只读模板、提示和基础知识库
│   ├── environment.json            # 首次成功预检的设备与运行时指纹
│   ├── knowledge/                  # 本次运行的知识库增量及来源
│   ├── profiles/<kernel-sha256>/   # 按源码摘要和分析作业号归档的摘要
│   └── jobs/<operator>/<job-id>/<attempt-id>/  # 核心归档的本次执行证据
└── operators/                      # 原有候选树与独立参照树
```

`HardwarePlan` 采用第 5.1 节的数据字典。`protocol` 为 `{major, minor}`，`target` 为 `HardwareTarget`，`capabilities` 为已选的 `HardwareCapabilities`。`mode=source`，`gate_window` 取任务指定的窗口，`comparison_policy=paired_required`。记录 `provider_sha256`、`worker_sha256`、`resources_sha256`、`build_options_sha256`。`resources_sha256` 覆盖静态指令和模板。`confirm_jobs` 的规则见第 6.8 节。同时记录 `objective`（比值、耗时和计时窗口）、`task_defaults`（模型和预算）、声明的依赖、模拟标记、监控策略、监控项和确认重试上限。计划只用于校验一致性，不能授权加载插件。机器路径、原始环境、令牌和参照密钥均不入计划。

`evaluation-contract.json` 绑定任务快照、计划和参照源码摘要，包含冻结的 Judge、签名、形状、输入组、数据文件摘要或生成器与种子、容差、计时窗口定义及聚合方法。`workloads_sha256` 覆盖有序的工作负载清单，`precision_sha256` 覆盖判断规则和容差。每项以 `(shape_name, group_name)` 为键，传输时保留独立字段，禁止仅用可能重复的组名。控制端预先确定要验收的键集合。

### 6.2 单个作业

```mermaid
sequenceDiagram
    participant L as 优化循环
    participant D as 核心投递器
    participant H as 主机插件
    participant E as 核心评测器
    participant W as 作业插件
    L->>D: 提交分支、作业模式、计划摘要
    D->>H: 查询初始设备身份
    D->>D: 校验计划、解包并锁定物理资源
    D->>H: 锁内复查 inventory，获取 environment
    alt 设备不可用或身份改变
        D-->>L: 释放锁，返回资源错误
    else 资源可用
        D->>E: 在受控环境启动新解释器
        E->>W: 校验版本、open、验证绑定
        opt 请求需要原生候选
            E->>W: build 和 load
        end
        E->>E: 按模式执行核心检查
        opt 正式评测且正确性通过
            E->>W: 读取同一时钟的事件
            E->>E: 验证完整配对和覆盖率
        end
        E->>W: close
        E-->>D: 交付结构化结果与诊断
        D->>D: 验证并归档、清理、释放锁
        D-->>L: 返回标准结果或错误分类
    end
```

投递器在排队前固定分支对应的提交，按该提交归档。任务快照和候选分支只能携带目标数据和摘要引用。工厂、解释器和主机配置由可信机器绑定解析。控制端和 Worker 均排除任务、候选及解包目录的同名模块，先校验来源再加载插件。作业引导器显式加载受信桥接模块，不能把任意 `PYTHONPATH` 或候选目录用作插件搜索路径。

既有作业由 `submit.jobs` 管理。将 `DirectRunner` 中的锁、超时、进程生命周期和启动逻辑提取为共用执行步骤。普通作业先按提交解包，预检直接使用固定载荷。外部路径在锁内生成独立的环境副本，不修改全局环境。保留 `sealref` 的密钥移交与参照保护。校准、参照独立执行不加载候选，分析单独执行，监控使用固定入口。`cmd:` 不能注册插件或替换评测器。

**单文件交付。** 评测器从解包目录中选取声明的候选文件、核心评测脚本、冻结问题、文件输入及封装参照，放入独立临时目录。监控和独立参照作业按需补充各自的工具文件。Python 加载、原生编译、性能分析及确认均遵循这一范围。候选可使用 Worker 环境已安装的依赖，不可依赖同一提交中的额外模块、头文件或构建产物。这项约束用于保证交付可复现，不提供操作系统级沙箱。

**Agent 探针。** `cmd:python3 notes/<name>.py` 先通过参照保护检查，再通过绑定的 Python 执行 Worker 初始化和运行时身份核对。脚本结束后关闭运行时。脚本异常以文本反馈给 Agent。探针不写评测回执，也不参与计分。

设备查询、排队、构建和执行分别有上限，同时受剩余总预算限制。等待使用单调时钟，取消和超时进入同一清理路径。释放资源后再调用 Agent。超时、取消和丢失的尝试均不能因稍后出现的输出文件改判成功。

### 6.3 参照、评测与精度

- 保持 [window_contract.py](../../src/forgekernel/window_contract.py) 对输入、输出和计时边界的约束。所有输入在计时前准备。候选函数按约定返回输出，不能通过把固定工作搬到构建、加载或预处理阶段获得优势。
- 普通任务 `SUITE_TASK` 使用注入的设备和事件。独立参照的 `check`、`crosscheck`、`bench` 及同作业参照都使用该目标。排行榜专属的缓存冲刷、上游计时器及评分路径保持原样。
- 输入生成和加载使用实测逻辑设备。可在 CPU 上产生确定性输入后传输，前提是保持种子、内容、布局和 dtype 约定。输出设备错误必须在任何主机拷贝前判定。
- 设备缺少高精度比较算子时，仅允许核心在计时窗口外把输出和参照复制到 CPU，沿用同一误差公式、非有限值规则和冻结容差。无法保持这些语义就报告不支持。
- 保留 `parse_eval` 消费的正确性、计时及各组明细语义。外部路径从已验证对象构造 `EvalResult`，不扫描工具日志。任一形状失败时，已测得的部分结果只供诊断，不能产生正式加速比。

**监控覆盖。** 基线 [monitor/runtime/run.py](../../src/forgekernel/monitor/runtime/run.py) 通过 `PYTHONPATH` 注入 hook，[fk_monitor_hook.py](../../src/forgekernel/monitor/runtime/hook/fk_monitor_hook.py) 依赖模块来源。隔离解释器、原生扩展或插件返回的 callable 不一定触发模块观察。外部路径在独立监控作业中由核心显式包装 `run(*inputs)`，记录实际调用、输入扰动与输出摘要。正式计时不安装包装器，不重新开放插件导入路径。

| 层次 | 位置 | 处理 |
|---|---|---|
| 基本正确性 | 每个输入组，所有目标 | 必需。没有完整判定就没有有效得分 |
| 压力输入与重复执行 | 独立监控作业 | 记录实际运行的用例、种子和扰动覆盖。未发生预期扰动时不得声称通过 |
| 内部调用、流或模块观察 | 可选观察点 | 原生实现可能无法观测。零调用与工具缺失显式标记为不可用 |

每个检查返回 `passed`、`failed`、`unavailable` 或 `not_applicable` 和原因。缺少可选观察项不影响基本正确性结论。保留原监控汇总状态与告警约束，`alarm` 阻止达标。未执行的必需检查阻止确认。

### 6.4 优化循环、Agent 和知识库

**语言解析。** 在已有 `lang_mode` 旁增加显式的目标描述对象，传递平台、语言、内核文件、构建方式、资源目录和能力。外部目标不进入“未知语言默认 CuTe DSL”的回退逻辑。文件锁定、候选变更检查、最佳版本提取、恢复、导出和窗口审计应统一读取计划中的文件名。首版保持一个可编辑内核文件的约束。

**提示与能力。** 为外部平台提供通用的 Judge、Teacher、Student、诊断和知识整理提示片段。按核心固定策略、通用任务要求、插件的目标说明和语言示例组合。插件文本仅作为上下文，不能扩大 Agent 权限或替换参照保护规则。缺少插件覆盖时使用硬件中立的提示。避免在共享模板中加厂商条件。

**优化证据。** 源码参照且无分析器时使用参照源码、正确性、配对计时和主机开销。关闭强制 NCU 签名、NCU 预检、分析重试、专有时间线、停顿计价及依赖专有数据的探针。无通用取证时，源码模式显式设置 `recon_op = ""`，无可用计价通道时设置 `ref_price_op = ""`。保留独立参照作业和 `ref_in_job = true`。能够采集通用指标时仅开启对应的诊断入口。Agent 仍按既有里程碑推进，不要求提交无法采集的证据。

**知识库。** 外部包提供按平台、语言、架构划分的只读基础知识库，可先提供最小 `index.md`。由核心复制并冻结到运行目录。新增知识和来源写入运行独立的可写目录，保留原证据审查和 lint，按目标三元组隔离。调整 `kb_repo_root`、`harvest` 及 Git 状态检查中对源仓库路径的假设。默认输出可供第三方仓库审阅的补丁或文件集合，禁止直接写入安装包、社区知识库和社区 Git 分支。

### 6.5 记录、恢复和跨运行比较

| 身份 | 包含字段 | 使用规则 |
|---|---|---|
| 静态计划摘要 | 已协商的目标、角色代码、版本、资源、构建选项、窗口与确认策略 | 更换安装路径但内容相同可恢复。单文件按文件内容，wheel 按发行包内相关模块与数据，开发安装按模块和资源清单计算，不能只看版本号 |
| 环境摘要 | `RuntimeInfo` 的物理资源与实际架构、型号、驱动、运行时、工具链、时钟实现及版本，加执行机身份 | 在首次成功预检时冻结。排除时间戳、占用率、临时路径和可选分析工具是否可用 |
| 比较键 | 计划摘要、环境摘要、评测约定摘要 | 约束 KEEP、基线、平台期判断、确认与排名。候选变化不改变比较键。外部任务不能只按 `local` 比较 |
| 执行身份 | `run_id`、`operator`、`job_id`、`attempt_id` | 确定一次执行及其证据目录。每次物理重试生成新尝试 ID，不复用旧文件 |
| 待接管作业 | 执行身份、分支、模式、提交、源码摘要、比较键、请求摘要 | 只有与当前待办完全一致的尝试才能接管。预检、校准使用对应阶段的输入摘要 |
| 导出身份 | 已确认的提交、内核文件、源码字节摘要、确认回执集合 | 读取指定提交的原始字节并核对摘要，禁止导出工作区中未评测的版本 |

**恢复顺序。** 先验证任务快照和冻结文件，再按当前可信配置核对工厂与资源。发现尚在运行的同任务作业时先核对记录并等待其释放租约，不重复申请它持有的设备。新预检核对环境通过后，才允许消费旧作业回执、恢复计分或执行下一步。身份缺失、过期或不一致时保留诊断，不接管旧结果。平台、设备或性能相关版本变化时拒绝续跑，提示恢复环境或新建运行。外部路径不能先调用 `_refresh_machine` 改写记录后再检查。

**基线衔接。** [submit/jobs.py](../../src/forgekernel/submit/jobs.py) 的 `alloc_job_id` 只在一个算子树内去重，候选与参照可拥有相同数字 ID。保留原 `.jobs/<job_id>/result.json` 及其退出状态，额外归档用上表的四元组。扩展 [loop/cli.py](../../src/forgekernel/loop/cli.py) 中的 `_record_inflight` 与 `_adopt_inflight`，原有 branch、mode、SHA 检查仍保留。若恢复发生在 `evaluation-contract.json` 生成前，回到对应的预检或校准阶段，绝不把临时结果升级为正式读数。

恢复时可调整模型和预算。已经冻结的评测约定通过一致性检查后直接复用，避免重复校准。缺少 `objective` 或 `task_defaults` 的早期外部实验计划需要新建运行。运行识别统一由 `runs.hardware_plan` 负责。`run.json` 中的 `hardware_protocol` 与 `hardware_plan_sha256` 必须成对出现，并与计划内容和已声明的平台一致。无外部声明的旧任务始终使用 NVIDIA 路径，旁边的同名计划文件不参与判定。配置检查和恢复预检失败时，保留已有运行的结论。`harvest` 只读取已有轨迹并整理知识，不参与评测或状态判定。显式外部任务丢失必需计划或确认文件时只允许查看现存诊断，不能降级成内置任务。

恢复时，核心在校准前检查候选树和参照树。两棵树均须包含评测问题、本地提交配置和封装的参照，且各自的 Git HEAD 已提交参照载荷。封装中断时成对重建两棵树，复用已生成的 Judge。合同或容差已冻结时禁止重建，缺失或不一致的评测内容会阻止恢复。

### 6.6 失败归因与重试

| 类别 | 示例 | 处理 |
|---|---|---|
| `CONFIG` | 未知平台、重复注册、不支持的模式、缺资源 | 创建前拒绝，指出配置项及允许值 |
| `PLUGIN` | 工厂异常、版本不符、协议返回值无效 | 终止本次执行，显示角色、方法和修复建议 |
| `RESOURCE` | 无卡、设备忙、锁内身份变化 | 不启动候选。有限等待或稍后恢复，不计候选失败 |
| `ENVIRONMENT` | 运行时或工具链缺失、事件不可用 | 停止并保留运行，修复后重新预检 |
| `BUILD` | 已确认编译器可用，候选存在语法或类型错误 | 返回裁剪后的编译诊断，计入候选迭代 |
| `CANDIDATE` | 候选在正确性检查、预热或计时窗口内运行失败，超时、输出缺失或精度不符 | 按既有失败和重试规则反馈给 Student |
| `MEASUREMENT` | 无效事件、参照失败、配对缺失 | 标记无有效读数，限制重测次数，不伪造基线或速度比 |
| `PROFILE` | 可选工具无权限、失败或输出不合法 | 保留其他结果，禁用失败通道，避免空结果无限重试 |
| `TRANSPORT` | 归档、执行主机通信或作业启动失败 | 复用投递层错误路径和已有重试预算 |

控制端在 `hardware.api` 暴露 `HardwareError` 及按上表分类的子类。作业端无需导入核心包。插件需要主动报告错误时，抛出带 `hardware_diagnostic` 属性的异常，属性值为 `{stage, code, message, retryable}`。桥接器按 Schema 和当前执行阶段校验，再由核心补齐作业身份和最终分类。`retryable` 是建议，重试预算和是否计入候选迭代由核心决定。未归类异常视为 `PLUGIN`，无法启动解释器视为 `ENVIRONMENT`。清理失败不得覆盖主因。

校准和预热期间，设备同步归入计时阶段。可重试的校准测量故障使用同一 Judge 重测一次，连续失败时保留评测树和诊断。候选源码缺失、无法读取、Python 入口缺失或不可调用均按 `CANDIDATE` 处理。原生编译器的 `load()` 返回不可调用对象属于插件接口错误。

保留作业退出状态。对外部路径，[loop/cli.py](../../src/forgekernel/loop/cli.py) 的提交适配层先读取结构化诊断，再决定是否触发已有的不计候选开销的错误路径。禁止将所有缺少评测 JSON 的情况归为候选错误。资源忙受排队截止时间限制，明确可重试的传输故障与作业丢失共用 `lost_retries`。普通迭代遇到可重试的测量故障时，对原提交最多重测一次，无需再调用 Student。最终确认中的测量重试统一计入确认预算。取消不重试，未知故障停止并保留脱敏诊断。

### 6.7 评测回执和结果交付

基线 [loop/parse.py](../../src/forgekernel/loop/parse.py) 会从日志选取最后一个含 `correctness` 或 `performance` 的 JSON 对象。一次正确评测之后再打印带 `performance` 的工具诊断，就可能改变解析结果。外部作业把日志和判定分开，内置作业维持原解析路径。

**请求与回执。** 核心在启动前生成 `request.json`，包含执行身份、模式、当前阶段的输入摘要、运行预算及 `simulated` 标志。来自 Git 树的作业还需冻结预期提交和相应的源码摘要。独立预检使用保留的算子标识 `@preflight` 与核心载荷摘要，由运行目录分配作业号，直接保存在相同的证据层级，不依赖尚未生成的算子树。`request_sha256` 根据第 5.1 节的规范编码计算，摘要不包含自身。恢复时核对留存的原请求，不以新的剩余预算重建旧请求。评测器将该摘要和本次执行身份带回。控制端只认可与自己留存的请求匹配的回执。

```text
hardware/jobs/<operator>/<job-id>/<attempt-id>/
├── request.json                 # 控制端冻结的请求
├── evaluation.json              # 正式评测或仅正确性检查的核心判定
├── diagnostics.json             # 分阶段错误和重试归因
├── build.json                   # 有构建步骤时的产物和工具链摘要
├── profile.json                 # 仅分析模式，并附受限原始证据
└── manifest.json                # 最后提交，记录身份及以上文件的摘要
```

`preflight`、`calibrate`、独立参照、监控和分析分别产生自己的模式结果，清单按请求的模式列出必需文件。不能用 `profile.json` 或参照单独计时生成候选判定。以下是 `all` 成功回执的一个输入组示意，摘要以短占位符展示，实际传输使用 64 位小写十六进制 SHA-256。实际回执必须逐项包含约定中的所有输入组。

```json
{
  "schema_version": 1,
  "source": "forgekernel.evaluator",
  "simulated": false,
  "identity": {"run_id": "r1", "operator": "example_op", "job_id": "100", "attempt_id": "a1"},
  "mode": "all",
  "request_sha256": "<request>",
  "plan_sha256": "<plan>",
  "environment_sha256": "<environment>",
  "contract_sha256": "<contract>",
  "workloads_sha256": "<workloads>",
  "precision_sha256": "<precision>",
  "commit": "<git-commit>",
  "kernel_sha256": "<source>",
  "correctness": {"pass": true},
  "workload_results": [
    {
      "shape": "small",
      "group": "group-1",
      "passed": true,
      "order": ["ref", "kernel", "kernel", "ref"],
      "device_ms": [1.02, 0.81, 0.79, 0.98],
      "e2e_ms": [1.05, 0.84, 0.83, 1.02],
      "host_enqueue_ms": [0.02, 0.02, 0.02, 0.02]
    }
  ]
}
```

三个读数数组均与 `order` 逐位对应。每项是对应窗口按次调用折算的毫秒读数，保留未舍入值。`device_ms`、`e2e_ms` 为有限正数，`host_enqueue_ms` 为有限非负数，布尔值、字符串和非有限数均拒绝。正确性失败可在首个错误处停止，返回错误位置和原因，禁止聚合不完整性能数据。仅正确性模式不需要时间数组。

**交付步骤。**

1. 评测器向投递器创建的独立结果通道写入结构化数据。普通 stdout、stderr 只作诊断。原生编译器与分析器不继承结果通道。核心归档目录不从候选分支读取。
2. 投递器校验请求身份、运行状态和 Schema，核实附件均为私有目录内的普通文件，按字节计算摘要，拒绝越界路径和超限附件。完整文件先写临时路径，再在同一文件系统原子重命名。最后写 `manifest.json`。算子作业由原 `.jobs/<job_id>/result.json` 记录状态与清单摘要引用，独立预检由核心在运行目录记录同等信息。
3. 读取端同时验证成功终态、清单摘要、请求与模式、目标和实际环境、任务与候选身份、工作负载和精度约定。去重前后的数量都必须等于应测数量，且键集合完全相同。拒绝重复、缺项、多项、跨作业或模拟结果混用。模拟结果只进入测试报告。
4. 使用经验证的逐组读数重建现有 `EvalResult` 和性能字段。兼容仍接收文本的内部调用时，只允许把已验证结构序列化为单个评测对象，不能再拼接原始日志。进程异常、半写清单或证据不一致时按第 6.6 节归因，不从日志补救。

这些检查可以识别串单、旧结果和文件变化。摘要无法证明同一进程内任意代码给出的读数可信。若要抵抗不可信原生代码，部署方需提供额外隔离或独立评测环境，不能将文件摘要视为隔离边界。

来自 Git 树的作业在执行前保存 `operators/<算子>/.jobs/<作业号>/hardware-submission.json`。执行端和离线读取端都要求运行标识、算子、作业号、模式、提交、比较键和候选源码摘要与请求逐项相同。记录缺失、字段不完整或值不匹配时拒绝采信。

### 6.8 配对计时与最终判定

v1 外部源码参照任务固定使用 `paired_required`。保留现有 [timing.py](../../src/forgekernel/card_template/eval/timing.py) 的测量窗口和聚合算法，单独约束可用于判定的证据。

1. 每个输入组必须在同一设备、同一作业、同一时钟上按参照、候选、候选、参照完成四个窗口。两侧均按 `_mirrored` 取两个 device 读数的算术平均。e2e 和主机提交开销沿用各自首次测量。上例 device 窗口得到参照 1.00 ms、候选 0.80 ms、加速比 1.25 倍。
2. 每一侧先对同一形状内的输入组取几何均值，再对形状取几何均值。单作业比值为同一主窗口的参照时间除以候选时间。禁止将不同形状的全部输入组直接摊平。保留主机提交开销及原有计时审计，计算过程中不提前舍入。
3. 缺少任一组或任一侧、范围缩小、绑定错误、时钟异常、精度失败均不能成为有效的 `all` 样本。性能采集、校准、独立参照时间和历史基线可以帮助诊断，不能填补确认样本。`target.ms` 只使用候选时间判定，v1 仍要求同一套完整样本。
4. `confirm_jobs` 沿用默认 3，外部路径要求正整数。取同一候选与比较键的前 N 个有效、互不重复的作业，已有复测样本须满足相同规则。按基线默认最多追加 2 次尝试。拒绝通过设置 0 跳过外部确认。样本不足记为 `unconfirmed`，保留诊断，禁止发布达标结论。
5. 冻结监控策略为 `best`，按顺序执行全部默认检查项。插件执行器显式启用监控的 Worker 模式。每次执行和汇总均走独立结果通道，汇总回执进入作业清单。NVIDIA 本机与 SSH 作业清除桥接环境变量，监控沿用原有日志判定。校验源码摘要、执行状态和检查项覆盖范围后，重新分类监控结果。缺项、中断、无判定或 `alarm` 均阻止发布。完整的 `warn` 可保留诊断并通过。原子写入 `best_confirmation.json` 前不发布本轮结论。同一提交的最终监控出现 `alarm` 时，其旧确认也作废。离线导出重新校验源码、评测和监控回执。
6. 目标为 `ratio` 时以各作业配对比值的中位数比较，目标为 `ms` 时以候选时间中位数比较。必需检查均通过、无监控告警且满足目标时才写 `target_met=true`。已完成确认但未达标的最佳候选仍可导出，报告保留未达标状态。停止原因单独记录。

循环按同一提交复测两个配对作业。对毫秒目标，首次判断、复测中位数与离散度检查都使用主窗口内的候选耗时，停滞诊断不按参照性能调整目标。离线读取确认时，从最新记录回溯到该确认绑定的监控作业。期间同一提交的任何最终监控告警都会使旧确认失效，后续超时或未通过验证的检查不能解除告警。

外部任务只允许在 `target`、`budget`、`max_iters`、`meta_budget` 或 `infeasible` 停止时进入最终确认。异常退出、停止原因缺失或未知时，本轮失败且不能发布新确认。监控告警在追加日志前撤销同一提交的旧确认。新确认发布和离线导出都必须能在 `correctness_monitor.jsonl` 中找到绑定作业，并核对状态和回执内容。记录写入失败、所需记录缺失或无法核实时拒绝发布或导出。

| 基线调用点 | 外部路径必须处理的分支 |
|---|---|
| [loop/driver.py](../../src/forgekernel/loop/driver.py) 的 `run_best_confirmation`、`_paired_parity_stop` | 旧逻辑允许没有比值的样本进入绝对耗时统计。外部确认逐个验证完整回执，复测仅可复用相同候选的去重样本 |
| [loop/cli.py](../../src/forgekernel/loop/cli.py) 的最终确认 | 缺少 `median_ratio` 时禁止单独调用 `measure_ref_fresh` 补算比例 |
| [launch.py](../../src/forgekernel/launch.py) 的 `confirmation`、`confirmed_at_target`、`drive` | 禁止从 `arch_baseline.json` 回填比例。`stop == "target"` 只是循环停止原因，不能独自决定外部任务成功或返回 0 |
| `best_of`、`cmd_export` 与报告 | 使用同一份确认记录和源码摘要。区分未确认、确认但未达标、确认且达标，禁止导出与判定无关的工作区内容 |

外部任务运行结果按下表映射。命令退出码沿用现有约定，`forge status` 区分未达标与运行故障。

| 最终状态 | `target_met` | `forge run` 退出码 | 可导出已确认源码 |
|---|---|---|---|
| 确认完整、必需检查通过且达标 | true | 0 | 是 |
| 确认完整、必需检查通过但未达标 | false | 2 | 是 |
| 确认样本不足、检查失败或监控告警 | false | 2 | 不导出本次候选 |
| 基础设施故障或运行中止 | false | 2 | 只允许读取此前已独立确认的版本 |

## 7. 实施与兼容策略

### 7.1 建议代码组织

```text
src/forgekernel/
├── hardware/
│   ├── api.py                    # 对外暴露协议、数据类型和标准错误
│   ├── schemas/v1/               # 数据结构、正反例及兼容性测试向量
│   ├── registry.py               # 可信机器绑定、入口点、冲突与延迟加载
│   ├── manager.py                # 控制端统一入口，协调计划、租约与校验
│   ├── plan.py                   # 目标、能力协商、冻结与环境身份
│   ├── preflight.py              # 不依赖任务卡的固定预检载荷
│   ├── receipts.py               # 作业回执、完整性校验和比较策略
│   ├── testing.py                # 供第三方 CI 使用的契约测试入口
│   └── resources.py              # 资源冻结、提示与知识库路径
├── submit/                       # 保留 DirectRunner 和作业生命周期
├── card_template/
│   └── eval/
│       └── hardware_bridge.py    # 可随作业复制的标准库加载与运行时检查
└── loop/                         # 根据解析后的能力选择诊断和知识路径
tests/
└── hardware/                     # 假事件、假工具链、外部测试包和契约测试
```

只将 `hardware.api`、入口点组、数据格式和测试契约作为外部 API。禁止要求第三方导入 `loop.driver`、`taskcard` 等内部模块。新增核心模块依赖 Python 标准库，运行时依赖沿用已有作业环境。默认执行路径不导入外部包，不扫描外部设备，不要求额外配置。

### 7.2 增量 PR 计划

| PR | 变更范围 | 合入前要证明的结果 |
|---|---|---|
| 1. 协议与发现 | `hardware.api`、数据模型、错误、Schema、注册表和列举命令 | 两种注册方式均能发现。损坏插件和同名冲突不影响默认任务。暂不修改优化循环或 CUDA 评测 |
| 2. 开发者契约测试 | 临时 wheel、模拟 Host 与 Worker、静态和作业端检查 | 第三方独立 CI 无硬件即可验证注册、双解释器、字段和错误协议 |
| 3. 目标与资源 | 纯任务解析、统一 Manager、静态计划、资源快照与离线读取 | 旧任务和历史运行兼容，新任务可预览，未接通的执行入口明确拒绝 |
| 4. 本机投递 | 独立预检、设备租约、作业身份、取消、设备绑定测试 | Judge 未生成时可预检，冲突或锁内换卡时拒绝执行，失败可回收 |
| 5. 普通任务评测 | Python 与原生构建、时钟、参照、精度、监控边界、评测回执和设备级契约测试 | 完成校准和配对评测。错误输出、缺配对、工具诊断和模拟回执不会造成错误得分 |
| 6. 优化闭环 | 能力分发、提示与知识库、在途恢复、最终确认、达标与导出 | 脚本化 Agent 完成一次真实迭代。两类参照补算路径均被阻断，卸载插件后仍可导出。首个可用版本 |
| 7. 可选分析与发布 | 通用性能摘要、独立证据、降级、外部验证和接入指南 | 有无分析器均通过闭环测试，硬件 CI 给出脱敏实测记录，完成 v1 验收 |

前几项保持外部执行入口受能力检查保护，避免发布半通的运行路径。首版不强制将整个 NVIDIA 实现迁移成插件。待外部协议稳定后，可把原有事件原语和分析调用逐项包在内置适配器内，每次用基线对照验证。迁移不要求用户安装新的 NVIDIA 插件。

### 7.3 兼容性与回退

- 缺省任务和旧运行不要求 `hardware.toml`，不新增必须设置的环境变量。保留 `FK_GPU`、`FK_DELIVERY`、SSH 远端初始化、原锁文件及 CLI 返回码。
- 内置 CUDA 和 CuTe DSL 的任务生成、NCU 可用和不可用模式、参照保护、排行榜计时及导出均纳入回归。原有 CUDA 作业不因新增插件机制而强制执行设备清单探测。
- 现有 `forge export --hardware` 表示排行榜提交元数据，保持其含义。新增任务字段不改变此选项。
- 插件卸载只影响需要该插件的后续执行。状态、报告与普通源码导出依赖冻结文件。运行恢复时不得自动切换到另一平台或重写历史结果。
- 删除机器显式绑定后重新按入口点规则解析。若仍存在同名已安装入口点，需同时卸载相应包或在机器侧禁用该平台才能彻底取消注册。保留历史运行目录。发现层或执行层出现问题时可单独禁用外部路径，默认任务继续工作。

## 8. 验证与社区验收

### 8.1 无硬件 CI

测试包只在临时目录构建，使用虚构平台名、CPU 张量或替身、可控事件时钟和模拟编译器。它不出现在生产注册表，也不能把模拟计时作为性能证据。测试应覆盖以下矩阵。

| 测试组 | 正常路径 | 必测异常与断言 |
|---|---|---|
| 发现与版本 | wheel 入口点、模块、单文件、双解释器 | 同名冲突、缺方法、主版本不符、无关插件导入即报错但旧任务可运行 |
| 信任边界 | 受信机器绑定、资源复制 | 任务注入工厂、候选同名模块遮蔽、路径穿越、密钥泄露、篡改计划均被拦截 |
| 任务与资源 | 同一语言在两个平台使用，同名架构不同知识库 | 未知三元组、缺索引、不支持的模式、裸文件后缀推断错误 |
| 设备与并发 | 数字与不透明 ID、同一物理设备的两个别名按锁串行 | 重复 ID、空清单、忙卡、锁前后身份变化、等待取消、部分初始化失败、清理异常 |
| 阶段顺序 | 没有任务卡时执行固定预检，校准后才冻结评测约定 | 预检失败不调用 Agent，校准重试不读取上一次未冻结的精度数据 |
| 编译与加载 | Python 和原生候选均返回同一签名 | 工具链缺失、候选编译失败、越界产物、绑定缺失、首次加载超时分别归因 |
| 参照与正确性 | 校准、封装后参照独立执行、所有形状与输入组 | 错误 dtype、设备、输出数量、非有限值和故意偏差不得通过 |
| 计时 | 可控时钟验证事件顺序、批量除数、A/B/B/A、聚合和旧字段 | 时钟单位错误、非正时间、缺参照、跨作业时钟泄漏、分析开销进入正式计时 |
| 回执与确认 | 同一候选 N 个有效配对作业，按组再按形状聚合 | 缺组、重复组、子集、非有限值、部分配对、半写清单、缺少真实回执均不达标 |
| 分析与循环 | 分析可用、不可用、部分能力和失败 | 禁止无依据的 NCU 请求、错误工作负载、虚假零指标、重复重试和证据串用 |
| 监控与导出 | 原生 callable 输出可观测，确认源码按原始字节导出 | 模块 hook 未命中、实际扰动未生效、告警、源码摘要漂移不能误报成功 |
| 运行生命周期 | 创建、脚本化 Agent、迭代、停止、恢复、确认、导出 | 插件变更、环境漂移、资源摘要变化、插件卸载后仍能读取历史 |
| 内置回归 | 原全量测试、已有任务快照、本机与 SSH | 不引入额外平台依赖，不改变旧锁、NCU 开关、计时字段和排行榜输出 |

**独立契约测试。** `forge --test-hardware` 调用 `hardware.testing`，分三级执行。`static` 检查安装、声明、资源和工厂签名。`worker` 增加作业解释器中的发现、静态依赖与版本协商。`device` 要求明确指定获准设备、架构和语言，复用正式锁和预检，再验证最小算子、事件、按能力选择的编译与分析。结果按检查项列出状态、原因和版本。必需项失败或无法验证时返回非零。任何级别都不调用模型，不将测试数据发布为正式评测结果。

**原生设备自测。** 不同原生语言需要各自的最小可编译源码。当前实现仅在显式执行原生目标的 `--level device` 时调用可选接口 `Worker.test_source(target) -> str`。它提供长度为 8 的 float32 向量加法 `run(x) = x + x` 源码，由核心复用编译、加载和输出检查流程。缺少该接口的原生插件仍可执行任务，原生设备自测会报告缺少测试源码。普通任务预检不执行此接口。CPU 测试夹具的结果标记为 `simulated`，不能用作最终确认。

**最小外部测试包。** 在临时目录将第 4.2 节的 TOML 保存为 `pyproject.toml`，创建空的 `src/example_hw/__init__.py`，将第 5.1 节的 JSON 保存为 `src/example_hw/descriptor.json`。以下是 `src/example_hw/provider.py`。空清单刻意表示无卡，不能据此运行真实任务。

```python
import json
from importlib.resources import files

class ExampleProvider:
    def describe(self):
        data = files("example_hw").joinpath("descriptor.json")
        return json.loads(data.read_text(encoding="utf-8"))

    def host(self):
        return self

    def inventory(self):
        return []

    def environment(self, ids, managed=False):
        if managed or len(ids) != 1:
            raise ValueError("expected one host-managed device")
        return {"EXAMPLE_VISIBLE_DEVICES": ids[0]}

    def instructions(self, target):
        return "This fixture checks registration only."

    def resources(self, target):
        return {"kb/index.md": b"# Test architecture",
                "stub.txt": b"// {{TASK_NAME}}\n// {{SIGNATURE_JSON}}"}

def create(config):
    return ExampleProvider()
```

`src/example_hw/worker.py` 的最小静态示例如下。此示例只提供静态协议。真实外部包需在 `open` 实现运行时，不能把静态测试结果解释为设备能力已验证。

```python
from .provider import ExampleProvider

class ExampleWorker:
    def describe(self):
        return {"descriptor": ExampleProvider().describe(), "dependencies": []}

    def open(self, binding):
        raise RuntimeError("no device in the static fixture")

def create(config):
    return ExampleWorker()
```

在临时虚拟环境中执行 `python -m pip install .`，随后可直接用标准库验证两个入口点和包内资源，无需在作业端安装 ForgeKernel。

```python
from importlib.metadata import entry_points

def load_role(group):
    entry, = entry_points(group=group, name="example")
    return entry.load()({"name": "example", "api_major": 1, "options": {}})

provider = load_role("forgekernel.hardware.v1")
worker = load_role("forgekernel.hardware.worker.v1")
assert provider.describe() == worker.describe()["descriptor"]
target = {"hardware": "example", "arch": "v1", "language": "native"}
assert "kb/index.md" in provider.resources(target)
assert provider.host().inventory() == []
```

完整社区测试夹具在此基础上增加虚拟清单、可控事件、假编译器、已知错误候选与两种分析探针，并在临时环境显式开启模拟模式。模拟结果不能出现在生产注册表或真实硬件验收报告。单独构造无入口点的模块和绝对路径工厂，用于验证机器绑定。

**必须保留的回归样例。** 这些场景针对基线已有行为和插件新增约束分别断言，避免为了通过外部测试而改变旧任务的语义。

| 输入 | 外部任务的预期结果 |
|---|---|
| 同一秒，候选树和参照树都获作业号 `100` | 两份清单独立，交叉使用回执失败 |
| 分支、模式、SHA 相同，计划或环境不同 | 不接管旧作业，不复用旧的 KEEP 读数 |
| 有效评测后工具向日志打印 `{"performance":{"probe_duration_ms":3.2}}` | 只读已验证的回执，评测值不变 |
| 候选 1.0 ms，缺同作业参照，历史或单独重测参照 1.5 ms，目标 1.2 倍 | 不产生 1.5 倍达标结论。即使循环返回 `target`，也不能把该记录标为成功 |
| 请求 3 个确认作业，只收到 2 个有效作业，另一个是重复回执 | 有效数保持 2，预算到期后记为 `unconfirmed` |
| 两种形状分别有 3、6 组输入，后一种缺 1 组 | 禁止发布总体比值。补全后按形状等权聚合 |
| 分析能力为空，模拟提交器记录所有请求 | 不出现 `ncu`、专有取证、停顿分析和空结果重试 |

### 8.2 外部设备验收

1. 从干净社区提交安装 ForgeKernel，单独安装插件包。用仓库外部的任务完成 `new --dry-run`。保存发现来源、版本和能力摘要。
2. 指定获准的空闲设备，验证锁内复查、进程可见性和真实物理绑定。模拟设备忙或权限不足，确认未投递候选、未影响其他作业。
3. 使用小型确定性算子和多组输入完成参照校准、独立参照检查和候选评测。先用相同实现做 A/A，随后提交已知错误版本，再提交正确版本。A/A 只验证测量一致性。
4. 用已知工作量和设备原生工具交叉检验事件单位、异步完成语义及批量测量。插件作者事先披露样本量、噪声区间和允许偏差。不能用固定加速倍数证明插件正确。
5. 验证原生编译和错误诊断。分别开启与禁用分析工具，确认评测口径一致，原始记录与目标工作负载匹配。
6. 完成至少一次候选生成、评测、诊断、修改、再次评测、停止再恢复和最终导出。记录使用真实 Agent 或脚本化 Agent 的范围。
7. 提供脱敏的核心版本、插件版本、硬件与驱动、模式、各步结果、未验证项和社区检出变更检查。厂商源码、SDK、任务与原始设备日志留在外部仓库。

### 8.3 合并检查清单

- [ ] 新平台由独立包注册，新增平台无需修改社区平台列表或重复提交厂商 PR。
- [ ] 安装、导入、运行旧任务均不要求第三方 SDK，原有 CLI 与历史运行兼容。
- [ ] 控制端和作业端可在不同环境运行，工厂绑定、资源与协议均可验证。
- [ ] 正确性、计时、归因、降级和恢复按本 RFC 有明确的失败测试。
- [ ] 外部插件执行中没有隐式调用 NVIDIA 工具，也不会写入社区知识库。
- [ ] 具备最小外部接入指南、契约测试、脱敏硬件验证记录和已知限制。
- [ ] 社区变更清单中没有新的厂商实现、专属文档、依赖、测试数据或本地机器配置。

## 9. 需要社区确认的设计取舍

| 议题 | 建议与理由 |
|---|---|
| 插件信任范围 | 独立受控环境默认通过 wheel 发现。多用户部署可要求显式机器绑定，社区需确认是否作为默认值 |
| 确认策略 | 外部路径要求完整配对，默认 3 个有效样本。是否允许 1 或 2 个样本用于正式结论，需结合硬件 CI 噪声和成本评估 |
| 入口点与文件加载 | wheel 入口点作为正式发行方式，可信绝对文件作为开发方式。保留模块工厂便于已有适配器复用 |
| 接口粒度 | 描述、主机和作业三种生命周期。编译器、事件和分析器作为作业端能力，避免在任务配置中自由组合互不兼容的运行时 |
| 张量接口 | v1 复用 PyTorch judge，可接入有 PyTorch 绑定的原生编译语言。完全独立的张量体系需要另行定义数据交换、精度和监控协议 |
| 性能分析 | v1 只标准化有明确语义的时间线和计数器。整进程启动式分析、设备专有诊断和指标映射单独演进 |
| 远端作业 | 第二阶段在执行主机上完成发现、锁内清单、版本检查和环境绑定。远端信任配置独立管理，不能用控制机清单代表远端 |
| 黑盒与排行榜 | 必须先证明参照保护、二进制加载、证据脱敏及官方计时协议等价，再逐模式开放 |
| 内置路径迁移 | 保留 NVIDIA 默认实现作为兼容基线。先让一个纯外部插件跑通闭环，再判断哪些原有代码适合迁移 |

**建议的首个评审里程碑**是认可三方职责边界、目标三元组、两端版本协商和核心计时所有权。随后以 PR 1 的协议与发现、PR 2 的无硬件契约测试验证这些决定。完整 v1 的完成条件是第 8 节的验收结果，不能仅以列出设备或成功导入插件替代。
