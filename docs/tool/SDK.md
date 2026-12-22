# Tool SDK

本文是 Tool 的第二级契约，必须服从 [Tool 第一原则](FEATURES.md)。框架演进应保持这些使用方式成立。

## Python 函数工具

普通同步函数、异步函数和显式传入的实例绑定方法可以用 `@tool` 声明，再由 `ToolKit` 显式组装。decorator 保持原 callable 与类型签名不变，不在 import 时全局注册工具。

```python
from typing import Annotated, Literal

from pydantic import BaseModel, Field
from pygent import (
    Context,
    IdempotencyPolicy,
    ToolKit,
    ToolSideEffect,
    tool,
)


class WeatherResult(BaseModel):
    city: str
    temperature: float
    unit: Literal["c", "f"]


@tool(
    tool_id="weather.lookup",
    version="1.0.0",
    side_effect=ToolSideEffect.READ,
    timeout=10,
    resource_key="weather-api",
    required_permissions=("weather:read",),
)
async def lookup_weather(
    city: Annotated[str, Field(description="需要查询的城市")],
    unit: Literal["c", "f"] = "c",
) -> WeatherResult:
    """查询指定城市的天气。

    Args:
        city: 城市名。
        unit: 温度单位。
    """
    return WeatherResult(city=city, temperature=20, unit=unit)


toolkit = ToolKit(lookup_weather)
```

`tool_id`、`version` 和 `side_effect` 必须显式声明。PURE/READ 工具未指定 `idempotency` 时默认使用 `INHERENT`；WRITE/EXTERNAL 工具必须显式选择 `INHERENT`、`REQUIRES_KEY` 或 `NOT_IDEMPOTENT`，避免便利 API 把外部写操作误标为可安全重放。

Pydantic 根据类型注解生成 Draft 2020-12 input/output schema，并负责把已验证 JSON 参数还原为 Python 参数及把返回模型序列化为严格 JSON。参数不允许缺少类型注解，也不允许 positional-only、`*args`、`**kwargs` 或生成器。工具描述来自显式 `description` 或 docstring 首段；参数描述按显式 Pydantic `Annotated`/`Field` 优先、Google/NumPy/Sphinx docstring 次之的顺序生成。

## 标准工具

`pygent.tool.standard` 通过遵循 0.3 契约的普通 Python 工具提供 Bash、文件和 Web 能力。它不是第二套 Tool API：每个工具仍由 `@tool` 生成 `ToolDefinition/ToolSpec`，由 `ToolKit` 安装本地 executor，并由 `ToolCallLayer` 完成可见性、授权、admission、执行和结果归一化。

```python
from pygent import Context, ToolAuthorizationDecision
from pygent.tool import StandardTools


def authorize_standard_tool(request, _context):
    # 生产代码应依据租户、调用方和 request.spec.required_permissions 决策。
    allowed = set(request.spec.required_permissions) <= {
        "filesystem:read",
        "filesystem:write",
        "shell:execute",
        "web:search",
        "web:fetch",
    }
    return ToolAuthorizationDecision(
        call_id=request.call.call_id,
        allowed=allowed,
        reason_code="allowed" if allowed else "missing_permission",
    )


standard = StandardTools(workspace_root=".")
toolkit = standard.toolkit
tool_layer = toolkit.local_layer(
    authorization_adapter=authorize_standard_tool,
    max_concurrency=8,
)
context = toolkit.make_visible_in(Context())
```

`StandardTools` 是部署本地装配助手，不是 portable value。应用也可以只选择一个能力，并保持 SDK 的显式组装方式：

```python
from pygent import ToolKit
from pygent.tool import FileTools

files = FileTools(workspace_root="./workspace")
read_only_tools = ToolKit(
    files.read,
    files.glob,
    files.grep,
    files.read_lints,
)
```

`glob` 与 `grep` 保留 Pygent 的工具名，并采用 Pi coding agent 的精简模型接口：

```text
glob(pattern, path?, limit=1000, include_ignored=false, is_background=false, timeout=null)
grep(pattern, path?, glob?, ignoreCase=false, literal=false, context=0, limit=100, include_ignored=false, is_background=false, timeout=null)
```

`glob` 返回相对于搜索目录的路径；`grep` 返回
`path:line: content`，并在 `context > 0` 时使用 `-` 标记上下文行。两者都会搜索
未被忽略的隐藏文件并遵守默认排除目录与分层 `.gitignore`；没有匹配时分别返回
`No files found matching pattern` 与 `No matches found`。

被排除的目录不会被静默丢弃：搜索与一次并发探测同时进行，探测统计每个被跳过目录
（如 `.venv/`、`node_modules/`、被 `.gitignore` 排除的 `build/`）中的命中数，并以
`[Collapsed ignored directories: .venv/ 3 matches in 2 files; ...]` 的形式追加到结果
末尾，只列出有命中的目录、按命中数降序最多 5 条。单个目录的计数在达到
`max_collapsed_matches`（默认 1000）后停止并显示为 `≥N`；探测整体受
`collapsed_probe_seconds`（默认 1.5 秒）约束，未在期限内完成的目录以
`N directories not probed before the time limit` 汇总。两者都是 `FileTools` 构造参数。
模型可以用两种方式下钻：把 `path` 指向被排除目录内部时会自动解除排除规则；或者传
`include_ignored=true` 在整棵树上一次搜全。版本控制内部目录（`.git`、`.hg`、`.svn`）
在任何模式下都不会被搜索或统计。

本地实现优先使用 `fd`
执行 glob，并以 `rg --files` 作为高性能兼容后端；grep 优先使用 `rg --json`。
部署环境未安装这些二进制时，框架使用有界 Python fallback，继续遵守 ignore、glob
和结果限制，因此标准工具仍可开箱即用。安装 `rg`，以及可选的 `fd`（部分 Linux
发行版命令名为 `fdfind`），只用于获得更高搜索性能。include glob 只能缩小候选集，
不能覆盖 ignore 规则。

标准集合提供以下模型可见名称与策略：

| 工具 | ToolSideEffect / 幂等 | 权限 | 关键边界 |
|---|---|---|---|
| `bash` | `EXTERNAL / NOT_IDEMPOTENT` | `shell:execute` | 默认限制 cwd 在 workspace；独立任务默认前台等待 600 秒，到期返回任务引用并继续执行；显式停止和治理取消使用最多 2 秒的进程树清理预算；输出最多投影 512 KiB |
| `tool_task_get`, `tool_task_stop` | `READ / INHERENT`、`WRITE / INHERENT` | 由应用授权 | 查询同一管理器中的任务、输出和结果，或请求取消；停止请求不证明副作用未发生 |
| `read`, `glob`, `grep`, `read_lints` | `READ / INHERENT` | `filesystem:read` | 默认拒绝 workspace 外路径；`read` 按文件类型返回文本、PDF 文本或指定页渲染图、结构化图片/视频或二进制描述；文本以 UTF-8 优先自动识别编码（支持 cp936/GB18030 中文与带 BOM 的 UTF-16），避免中文乱码；`grep` 对非 ASCII 模式额外以 `gb18030` 解码重扫一遍，以覆盖 GBK/GB2312 文本；图片按交付字节、长边和像素预算归一化；视频在 PyAV 或系统 FFmpeg 可用时按时长、交付字节、长边和帧率预算探测及归一化，否则只透传无需压缩的小文件；glob pattern、匹配结果和符号链接目标都重新验证；读取与搜索有界 |
| `write` | `WRITE / INHERENT` | `filesystem:write` | 完整 UTF-8 原子替换；同一 FileTools 实例内的同路径变更串行；相同输入可重复得到相同文件内容 |
| `edit`, `edit_notebook` | `WRITE / NOT_IDEMPOTENT` | `filesystem:write` | 同一实例内串行 read-modify-write 并原子提交；取消在所属写线程退出后返回；不确定失败不谎报未提交；读取时按 `read` 的编码识别解码，写回统一为 UTF-8；无法解码的文本以 `unsupported_text_encoding` 失败，不写回有损内容 |
| `web_search`, `web_fetch` | `READ / INHERENT` | `web:search`, `web:fetch` | 公开 HTTP(S)；限制响应大小；默认 fetcher 连接已验证 IP、保留 Host/SNI，并逐跳重新验证重定向 |

`write@2.1.0` 的模型可见契约只把它用于新建或刻意整文件替换，要求提供完整字面内容并禁止省略占位符。已有文件的局部、复杂或较长修改必须改用多个更小的原子 `edit` 调用，不能借整文件重写规避拆分。`edit@2.1.0` 要求先读取当前文件并保持精确空白、缩进和换行；`old_string` 只携带定位所需的未变上下文，不应包含长段未修改文本。

Bash 与文件工具的 `sandbox_profile` 为 `workspace`；Web 工具通过 URL/DNS 边界限制访问，任务查询与停止工具只调用已装配的任务设施。该字段只是隔离需求，不是标准工具或 Runtime 已经实施宿主机沙箱的证明。在 managed/durable 部署中，应用必须为精确工具版本注册实际支持 `workspace` 的 sandbox-aware executor，Runtime 据此派生并验证 capability；应用不得通过重复 ToolSpec 声明或手工添加 capability 绕过该验证。Direct 模式不会因为工具名是“标准工具”而自动获得沙箱、授权或跨 Root 容量治理。

### Shell 身份与运行环境

标准工具在装配阶段解析一次原生 Shell 身份，并把它作为定义配置保留。`ShellIdentity` 只包含 `platform`、`name`、`executable`、`args` 和可选的 `version`，不包含 cwd、环境变量变更、Shell 变量或进程状态。Bash 的解析顺序保持不变：显式 `bash_executable`、`PYGENT_BASH_PATH`、平台候选探测、按平台回退；`BashTools.shell_identity` 暴露解析结果，`bash_executable` 仍是同一个可执行文件路径。

应用需要让模型知道当前执行环境时，用 `describe_shell_environment` 生成只陈述事实的文本，再通过自己的 `Reminder` 或 `StandaloneUserMessage` 注入。框架不自动改写 System Prompt，也不在该文本中加入“使用某种 Shell 语法”这类行为指令。

```python
from pathlib import Path

from pygent import UserMessage
from pygent.agent import InjectionKind, StandaloneUserMessage
from pygent.tool import BashTools, describe_shell_environment

tools = BashTools(workspace_root=Path.cwd())
environment = describe_shell_environment(tools.shell_identity, cwd=str(Path.cwd()))
message = StandaloneUserMessage(
    UserMessage(content=environment, kind=InjectionKind.RUNTIME_CONTEXT.value)
)
```

### Native PowerShell 工具

`PowerShellTools(workspace_root=..., powershell_executable=None, restrict_to_workspace=True, timeout=600, task_manager=None)` 提供 `standard.shell.powershell@1.0.0`，它不在 `StandardTools` 的默认可见集合中，需要应用显式装配。每次调用启动一个独立的原生 PowerShell 进程（`-NoLogo -NoProfile -NonInteractive -Command`），因此工作目录、环境变量和会话状态不跨调用保留；工作目录沿用同一 workspace 边界校验。

```python
from pathlib import Path

from pygent.tool import PowerShellTools

async with PowerShellTools(workspace_root=Path.cwd()) as tools:
    output = await tools.powershell("Get-ChildItem | Select-Object -First 3 Name")
```

`ShellIdentity` 经 `tools.shell_identity` 暴露；解析顺序为显式 `powershell_executable`、`PYGENT_POWERSHELL_PATH`、`pwsh`/Windows PowerShell 候选探测、按平台回退。命令字符串原样交给 PowerShell，不做语法翻译或转义；退出码是进程退出码，因此报告非终止错误的 cmdlet 仍可能以 0 退出，需要严格状态时应显式检查 `$?` 或调用原生命令。前台等待、后台任务与 `is_background` 语义和 Bash 相同：`ToolSpec` 声明 `wait_timeout=600`、没有执行硬超时，前台等待到期只返回后台任务引用并让命令继续执行，不会重新启动命令。PowerShell 与 Bash 共用 `resource_key="shell"`；需要用同一个任务设施承载两者的后台任务时，把同一个 `task_manager` 传给两个装配对象，模型侧的任务查询与停止使用该设施上的一组 `tool_task_get` / `tool_task_stop`。

### Interactive Terminal 工具

`TerminalTools(workspace_root=..., shell=..., backend="pipe", sandbox=False, timeout=0, task_manager=None, session_store=None, task_event_sink=None)` 提供 `standard.shell.terminal` 与 `standard.shell.terminal_input`。持久会话由显式 ToolTask 承载：`terminal` 以 detach 生命周期 admission 独立任务，session 由该任务的 executor 在任务执行内创建，并在其 driver 的 finally 中唯一释放；`terminal_input(task_id, input)` 按 `task_id` 向会话 stdin 写入一行，同一会话的并发输入在 per-session 锁上串行，保持单一有序输入流。

Python 原生调用 `terminal(...)` 返回 `str | ToolTaskHandle`，前台等待语义与 Bash 相同。启动握手在返回前等待三种终局之一：session 注册、任务到达终态、或有界观察超时；任务在创建 session 之前失败时直接传播其 `ToolExecutionError`，不返回指向已死任务的 handle。`terminal_input` 的返回值区分输出观察与执行就绪：`observation.output_quiet_seconds` 是传输层最后一次捕获输出字节以来的秒数；`foreground_active` 与 `waiting_for_input` 在 pipe/pty 后端不可观测，固定为 null。

会话活状态（process、capture file、发布游标）存放在显式部署资源 `TerminalSessionStore` 中：process-local、single event loop、non-durable，一个 store 内每个 `task_id` 至多一个 live session（重复创建报 `terminal_session_already_exists`）。同一 event loop 中的多个 `TerminalTools` 可显式共享一个 `session_store`；它不跨线程、不跨进程，Runtime 重启后 session 不恢复。`session_store` 缺省时装配对象自建并持有；`task_manager` 的所有权语义与 Bash 相同。

### Bash 的有限等待与任务控制

`BashTools(workspace_root=..., timeout=600, task_manager=None, task_event_sink=None)` 的 `timeout` 单位为秒，只控制独立任务的前台等待时长。`standard.shell.bash@3.1.0` 声明 `wait_timeout=600`，没有执行硬超时；模型可传 `timeout` 覆盖本次等待时长，单位同为秒；省略或传 `None` 时使用装配配置。`bash(command, working_directory=None, description=None, is_background=False, timeout=None)` 只提交一次命令。期限内完成返回结果；等待到期或 `is_background=True` 返回同一任务的引用，进程与输出捕获继续由任务管理器持有。

Python 原生调用返回 `str | ToolTaskHandle`。handle 提供稳定 `task_id`、`snapshot()`、`wait(timeout=None)`、`result()` 和 `cancel()`；`wait()` 到期返回 `None`，取消观察不会取消任务。未传管理器时，BashTools 自动创建并持有本地 `InMemoryToolTaskManager`，应用用异步上下文或 `await tools.aclose()`（也可 `await tools.close()`）关闭。传入的管理器仍由原所有者关闭；已接纳任务不因装配对象关闭而失去执行 owner。

以下 direct 示例可以直接运行，需要本机有可用的 Bash：

```python
import asyncio
from pathlib import Path

from pygent.tool import BashTools, ToolTaskHandle


async def main():
    async with BashTools(workspace_root=Path.cwd(), timeout=0.1) as tools:
        result = await tools.bash("printf 'before\n'; sleep 1; printf 'after\n'")
        if isinstance(result, ToolTaskHandle):
            print(result.task_id)
            print(await tools.tool_task_get(result.task_id))
            print((await result.result()).output)
        else:
            print(result)

        background = await tools.bash("sleep 30", is_background=True)
        assert isinstance(background, ToolTaskHandle)
        print(await tools.tool_task_stop(background.task_id))


asyncio.run(main())
```

`tools.toolkit` 包含 Bash、`tool_task_get(task_id)` 和 `tool_task_stop(task_id)`，并投影实例等待配置。`StandardTools(..., bash_timeout=600, max_media_bytes=20 * 1024 * 1024, max_image_output_bytes=3_500_000, max_image_edge=2048, max_image_pixels=40_000_000, max_video_output_bytes=12_000_000, max_video_duration_seconds=120, max_video_edge=1280, max_video_fps=15, max_video_bit_rate=1_000_000, max_pdf_render_pixels=20_000_000, max_fetch_bytes=2 * 1024 * 1024, max_output_bytes=512 * 1024, max_capture_bytes=16 * 1024 * 1024, task_manager=None)` 提供相同装配和关闭接口，共十二个工具。也可用 `ToolKit(tools.bash, tools.tool_task_get, tools.tool_task_stop, wait_timeouts={"bash": 2.0})` 按模型可见工具名覆盖等待时长。`@tool(wait_timeout=...)` 与 `ToolSpec.wait_timeout` 是可移植的装配策略；普通 `ToolSpec.timeout` 的执行截止语义仍适用于其他工具。

模型调用必须由应用授权选择 `lifecycle="detach"`，才会 admission 独立任务并应用有限等待；`is_background=True` 只请求立即返回，不授予权限。`lifecycle="sync"` 保持当前执行内同步等待；显式后台参数与同步授权冲突时拒绝调用。未配置 `wait_timeout` 的 detach 默认立即返回。有限等待释放并恢复 Parent runnable lease，实际工具执行仍占用其工具资源。Parent 的截止限制观察等待，不作为新任务的命令截止时间。

模型侧得到 JSON `ToolResult`。仍运行时返回 `status="detached"`、`task` 快照及当前可用的 `output`。活 handle 在工具适配边界转换，不进入 schema output、Context 或 wire。

`tool_task_get(task_id, wait_seconds=0)` 默认立即查询。正数表示最多等待多少秒，等待到期后任务继续执行。运行时读取 `output`，完成后读取 `result.output`。模型侧只返回一次最终内容。任务管理器有计时信息时，`task.metadata.elapsed_seconds` 给出已运行的秒数。`tool_task_stop` 返回 `cancel_requested` 及同样快照，实际状态以 `task.state` 为准。

Pygent V1 对 `grep`、`glob` 和 `diff` 使用已有的 detach 执行路径。默认前台等待 30 秒，单次调用的 `timeout` 覆盖等待时间。`is_background=true` 立即返回任务引用。`RunConfig.tool_output` 支持以下设置。

| 字段 | 默认值 | 作用 |
|---|---:|---|
| `query_timeout_seconds` | 600 | 查询执行截止时间，设为 `None` 可取消这一层截止时间 |
| `snapshot_bytes` | 4096 | Shell 运行中快照的尾部字节预算 |
| `max_bytes` | 134217728 | 每个运行目录的托管输出文件预算 |
| `retention_seconds` | 604800 | 托管输出文件保留时间，设为 `None` 只按容量清理 |

托管 Shell 快照含 `tail` 和可用时的 `output_path`。可用 `read` 或 `grep` 查询已写入的文本。动态进度可能覆盖末尾的显示行。大搜索结果通过 `full_output_path` 引用本次查询捕获的内容，查询和捕获限制仍然生效。`read` 自身不产生新的结果文件。

Pygent V1 的工具审计保留结构化结果，模型历史由 `ModelOutput` 单独生成。直接调用 Python 工具仍可读取任务快照和错误详情。

- `tool_task_get` 优先展示最终结果。任务运行时展示任务 ID、耗时和最近输出。收到输出后，连续 10 秒没有新内容才显示静默时长。
- `tool_task_stop` 发出取消请求。执行器确认终止后，任务记录为 `cancelled`，`error_code` 为 `execution_stopped`，模型看到 `stopped`。已启动的写操作仍可保留 `side_effect_committed=None`，表示先前修改可能已生效。没有终止确认的此类任务保留 `unknown`。
- Windows 管道模式的 Shell 在挂起状态下加入独立的 Job Object，再开始执行命令。取消时终止整个作业并确认活动进程数归零及管道关闭。无法建立作业时命令启动失败。正常退出不主动终止另行启动的应用，detach 也不会触发终止。
- 托管的 `terminal_input` 展示自上次输入观测后新增的可见内容。光标重写使原有前缀失效时，返回当前窗口。没有新输出不能证明命令执行完毕。
- 短 Shell 输出省略日志路径。长输出、查询和网页正文按预算预览，附可用的日志或结果文件位置。搜索达到查询上限时，保存的文件也只包含已捕获的部分。
- `diff` 默认返回路径、变更种类和调用 ID，使用 `format="patch"` 查看补丁，使用 `format="json"` 查看详细记录。

清理在托管输出工具结束时触发，只处理当前运行目录下由该机制命名的文件。优先删除过期文件，再按时间从旧到新释放空间。当前结果及仍在写入的日志受保护，因此并发任务期间可能暂时超出预算。日志到期或被淘汰后，历史任务记录中的文件路径可能失效。

打断转后台适用于已通过独立任务 admission 运行且被同步等待的 shell 调用（detach 生命周期 + 有限等待）：ReAct 立即响应打断时，该等待立即返回 `status="detached"` 快照与已捕获输出，任务不因打断停止。打断不重新执行命令、不更换 `task_id`、不重置任务执行预算，也不向进程发送停止或中断信号；停止与 Ctrl+C 仍只能通过任务控制表达。以同步生命周期执行的 shell 调用没有可移交的独立任务，打断时与其他工具一致返回 `status="cancelled"`。

下面的 managed 入口可由部署直接调用；参数 `workspace_executor_factory` 必须提供实际实施 workspace 隔离的 executor。示例不通过给本机执行器添加声明来伪造沙箱：

```python
from pathlib import Path
from pygent import AIMessage, Context, ToolAuthorizationDecision, ToolCall
from pygent.runtime import LocalRuntime
from pygent.tool import BashTools, ExecutorRegistry, InMemoryToolTaskManager, LocalToolExecutor


async def run_managed(workspace_executor_factory):
    tools = BashTools(workspace_root=Path.cwd(), timeout=0.1)
    runtime = LocalRuntime()

    def authorize(request, _context):
        return ToolAuthorizationDecision(
            call_id=request.call.call_id,
            allowed=True,  # 示例允许调用；生产部署在这里检查身份与权限。
            reason_code="application_allowed",
            lifecycle="detach" if request.call.name == "bash" else "sync",
        )

    def executor_factory(spec, handler):
        if spec.sandbox_profile == "workspace":
            return workspace_executor_factory(spec, handler)
        return LocalToolExecutor(handler)

    toolkit = tools.toolkit
    layer = toolkit.managed_layer(
        runtime, executor_factory=executor_factory,
        authorization_adapter=authorize,
    )
    # Runtime 执行回调按部署 registry 解析 executor；管理器持有同一次任务。
    runtime.attach_tool_task_manager(InMemoryToolTaskManager(ExecutorRegistry()))
    bound = runtime.bind(layer)
    try:
        message, _ = await bound.invoke(
            AIMessage(tool_calls=(ToolCall(
                call_id="shell-example", name="bash",
                arguments={"command": "printf 'before\n'; sleep 1; printf 'after\n'"},
            ),)),
            toolkit.make_visible_in(Context()),
        )
        result = message.results[0]
        if result.status == "detached":
            assert result.task is not None
            print(await runtime.get_tool_output(result.task.task_id))
            print(await runtime.get_tool_result(result.task.task_id, wait=True))
        else:
            print(result)
    finally:
        await runtime.close()
        await tools.aclose()
```

任务控制声明使用 `@tool(task_control=True)`；这是受信部署 adapter 标记，不是模型可设置的权限，也不进入 ToolSpec。解析到 `ToolTaskControlExecutor` 的同步控制调用仍受 Execution 容量与授权约束，但不等待工具 permit，因此可以查询或停止已经占满工具容量的 Bash。

进程 owner 等待启动、进程退出和管道 EOF；父进程退出不代表输出结束。显式取消、适用执行预算到期和失败使用同一有界清理路径，重复取消不重置预算。Windows 使用 `taskkill /T /F`，POSIX 使用进程组信号。无法确认全部后代退出时保留不确定结果；关闭本地管道不证明后代停止。捕获总量上限 16 MiB，超限仍排空管道；投影截断时保留原有完整捕获文件提示。内存设施只承诺当前进程内查询；重启查询须显式装配持久任务设施，见 Runtime SDK。

默认 `web_fetch` 不使用环境 HTTP 代理，因为代理会使实际连接目标脱离本地 DNS 校验。部署方注入的 `web_fetcher` 属于受信 adapter，必须自行提供等价的目标解析、实际 peer 约束、逐跳重定向校验、响应大小和连接清理保证。

### Direct/local 组装

```python
tool_layer = toolkit.local_layer(
    authorization=WeatherAuthorization(),
    max_concurrency=16,
)

model_layer = ModelCallLayer(
    model_group=model_group,
    retry_policy=retry_policy,
    generation=generation,
    tools=toolkit.definitions,
)

context = toolkit.make_visible_in(Context(messages=history))
agent = ReActLayer(model=model_layer, tools=tool_layer)
```

`local_layer()` 只缩短本地 ExecutorRegistry 与 ToolCallLayer 的组装，不改变授权规则；未传授权 Module 或受信 adapter 时仍然 fail closed。`make_visible_in()` 返回新的不可变 Context；相同定义重复加入是幂等操作，同名不同定义会拒绝，而且可见性仍不代表授权。

### 绑定方法与 managed 部署

```python
class WeatherService:
    def __init__(self, client):
        self.client = client

    @tool(
        tool_id="weather.current",
        version="1",
        side_effect=ToolSideEffect.READ,
    )
    async def current(self, city: str) -> WeatherResult:
        """查询当前天气。"""
        return await self.client.current(city)


service = WeatherService(client)
toolkit = ToolKit(service.current)


def executor_factory(spec, handler):
    # 由部署选择真正实施 spec.sandbox_profile 的 executor。
    return DeploymentExecutor(spec, handler)


tool_layer = toolkit.managed_layer(
    runtime,
    executor_factory=executor_factory,
    authorization=WeatherAuthorization(),
)
bound_tools = tool_layer.bind(runtime, binding=binding)
```

绑定实例、client 和 handler 只存在于 Worker/Runtime 启动侧；managed 图与 ExecutionPlan 只携带 `toolkit.specs`。`managed_layer()` 会先用部署提供的 `executor_factory(spec, handler)` 构造整套 executor，再由 Runtime 原子校验并注册每个精确 `(tool_id, version)`；任何一个 sandbox profile 不匹配都不会留下半套注册。Runtime 在首次注册时会创建部署 Registry，也仍允许应用预先 `attach_executor_registry()`。已有 direct Registry 可以用 `toolkit.register_into(registry)` 安装，但不能用 `build_registry()` 生成的裸 `LocalToolExecutor` 冒充 managed 沙箱能力。重复身份默认拒绝，只有部署代码显式传入 `replace_existing=True` 才替换 executor。detach、远程 executor、MCP 与自定义 ToolTaskManager 继续使用下文的低层显式组装接口。

## ToolDefinition 与 ToolSpec

```python
weather = ToolSpec(
    tool_id="weather.lookup",
    version="1.0.0",
    definition=ToolDefinition(
        name="weather.lookup",
        description="查询城市天气",
        parameters={
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    ),
    side_effect=ToolSideEffect.READ,
    idempotency=IdempotencyPolicy.INHERENT,
    timeout=10.0,
    resource_key="weather-api",
    required_permissions=("weather:read",),
)
```

ToolDefinition 只描述模型可见接口；ToolSpec 描述可移植执行语义。handler、credential 和连接不进入两者。direct execution 由显式本地 adapter 解析 executor，调用方负责连接生命周期与跨 Root 并发；managed execution 由执行注册表和 Runtime 资源层解析。单次调用 fan-out 由 ToolCallLayer 声明，托管的跨 Execution 与物理资源容量由 Binding/resource capacity 声明。

`IdempotencyPolicy.REQUIRES_KEY` 要求 executor 收到稳定的 `ToolCall.idempotency_key`。direct execution 必须由应用显式提供，否则在 executor admission 前拒绝；managed execution 由 Runtime 使用稳定 Execution、Module 路径与 `call_id` 派生，恢复时保持不变。模型生成的参数不能覆盖该字段。

Python DSL 中的 dict、list、tuple 和 Enum 在构造时必须被防御性复制、规范化为严格 JSON 并递归冻结；构造后修改原 schema dict 不得改变 ToolDefinition 或 ToolSpec。NaN、Infinity、bytes、handler 和其他任意 Python 对象必须在构造边界被拒绝。

ToolDefinition、ToolSpec、ToolCall、ToolTask 与 ToolResult 是封闭的 portable value 类型，不支持 Python 子类追加字段。领域扩展放入已有的严格 JSON schema、arguments、metadata 或 output 槽位；codec 对未知 subtype fail-closed，不能静默丢弃 handler 或自定义字段。Pygent 不维护历史 wire 的别名、迁移或专用拒绝逻辑；能否被当前构造路径自然读取不构成兼容承诺。

## 外部沙箱 executor

E2B、Daytona、Modal、自托管容器或任意其他外部沙箱不形成第二套 Tool API。开发者只需把 provider SDK 包装为现有 `ToolExecutor`；Pygent 不要求 provider 实现统一的模板、快照、PTY、文件系统或生命周期对象。框架只标准化工具执行入口、沙箱能力证明和 managed admission。以下最小公共装配面是 0.3 Tool SDK 契约，provider adapter 可以拥有更多私有能力，但不能把它们加入 portable Tool 值：

> 参考实现已经提供 `SandboxExecutorSupport`、`runtime.register_tool()`、sandbox bind preflight、managed invocation 复核与结构化 admission reason。手工传入 `tool.sandbox.*` capability 会被拒绝；沙箱能力只能从当前注册的兼容 executor 派生。

```python
from pygent.tool import (
    SandboxExecutorSupport,
    ToolExecutionContext,
    ToolExecutionError,
)


class E2BWorkspaceExecutor:
    sandbox_support = SandboxExecutorSupport(
        profiles=("workspace-write",),
        durable_reconnect=True,
        deployment_fingerprint="e2b:python-template-v3",
    )

    def __init__(self, sandboxes):
        self._sandboxes = sandboxes  # 部署本地 client/pool，不可移植

    async def execute(self, spec, call, context: ToolExecutionContext):
        sandbox = await self._sandboxes.acquire(
            execution_id=context.execution_id,
            task_id=context.task_id,
            recovery=context.recovery,
        )
        result = await sandbox.commands.run(
            call.arguments["command"],
            timeout=spec.timeout,
        )
        if result.exit_code != 0:
            raise ToolExecutionError(
                f"sandbox command exited with {result.exit_code}",
                kind="command_error",
                code="nonzero_exit",
                side_effect_committed=True,
            )
        return {
            "stdout": result.stdout,
            "stderr": result.stderr,
            "exit_code": result.exit_code,
        }
```

`SandboxExecutorSupport` 是 executor 的受信部署声明，不是第四层工具值。`profiles` 表示该 adapter 实际实施的 profile；`durable_reconnect` 表示进程重启后能否使用稳定 ToolTask 身份重新取得 provider session；`deployment_fingerprint` 是不含 secret 的稳定部署修订，用于防止恢复时把同名 profile 解析到不兼容环境。provider session 的共享方式、外部状态存储与清理策略仍由 adapter 负责。

managed 部署使用一个原子装配助手把 ToolSpec 与 executor 注册为精确配对：

```python
spec = ToolSpec(
    tool_id="shell.command",
    version="1",
    definition=shell_definition,
    sandbox_profile="workspace-write",
    timeout=30.0,
)

registry = ExecutorRegistry()
runtime.attach_executor_registry(registry)
runtime.register_tool(spec, E2BWorkspaceExecutor(e2b_sandboxes))
runtime.attach_tool_task_manager(DurableToolTaskManager(history, registry))
```

`runtime.register_tool(spec, executor)` 是部署装配助手，不进入 Module 图，也不改变 `ToolSpec + ToolExecutor + ExecutorRegistry` 三者已有职责。它必须先验证 executor 实现 `ToolExecutor`，再核对 `spec.sandbox_profile` 与 `executor.sandbox_support.profiles`，成功后才注册 executor 并为该精确工具身份提供对应 sandbox capability。ToolSpec 不得为 Runtime 自动授予 `tool.sandbox.<profile>`；单独向 Runtime 传入同名字符串也不能代替兼容 executor。普通无 sandbox profile 的 `LocalToolExecutor`、`HttpToolExecutor`、`AgentToolExecutor` 和 MCP executor 保持原装配语义。

应用仍可直接操作 `ExecutorRegistry`，但不能借此绕过 managed invocation 验证。bind/compile 会预检图中每个 sandbox ToolSpec 是否存在精确 executor、该 executor 是否支持所需 profile，并通过 `bound.durability.detached_tool_gaps` 报告具体缺口；为了不阻塞只使用同步沙箱的应用，该报告本身不会拒绝 Binding。每次 managed invocation 都会重新核对基础 profile。只有真正申请可恢复的 durable Job detach 时才要求 `durable_reconnect=True` 与稳定 `deployment_fingerprint`；首次 detach admission 和恢复还会重新验证，以覆盖注册表替换、Worker 漂移、provider session 过期与部署修订变化。

验证失败必须保留可判定原因。例如缺少 `workspace-write` 时，结果或 admission error 至少包含：

```text
error_kind: capability_error
error_code: missing_sandbox_capability
missing_capabilities: [tool.sandbox.workspace-write]
message: shell.command@1 requires tool.sandbox.workspace-write
```

不得把 executor 缺失、profile 不匹配、durable reconnect 不可用或 provider session 过期都折叠为 `detach_unavailable`。`ToolExecutionContext` 提供稳定 `execution_id`、可选 `task_id`、`recovery` 事实和可选异步 `publish_output(JsonValue)` 回调；它不携带 provider client 或活 session。`admitted` 是 execution lifecycle fact：仅表示当前 executor invocation 运行在一个已完成 admission、具有稳定 `task_id`、生命周期独立于原同步调用观察窗口的独立 ToolTask 内（框架不变量：`admitted=True` 的 context 必然携带非空 `task_id`）；它不表达 sandbox 能力、durability、recovery 能力、资源权限、业务授权或持久状态许可，这些事实分别由 `ToolSpec`、Runtime capability、recovery 协议、授权决策与部署 adapter 表达。外部 adapter 可以据此在自己的并发安全存储中解析 session，因此并发调用不依赖全局“当前沙箱”，Pygent Module 仍保持无状态。`DurableToolTaskManager` 仅保存普通任务的状态、输出与结果用于重启查询，不因此要求进程重连能力；查询也不调用 executor 或重放命令。

Direct execution 可以继续显式传入同一个外部 executor，但没有 managed capability 派生、跨 Root 容量或 durable recovery。调用方必须确保 adapter 真正实施所声明的隔离，并负责 provider session 的拥有、取消、join 和关闭。框架可以提供基于 command/file 最小接口的标准工具便捷 adapter，但该 helper 必须建立在 `ToolExecutor` 之上，不能成为接入外部沙箱的强制协议。

## MCP 工具与连接池

MCP Server 接入不形成第二套 Tool API：部署侧用 `MCPClientPool` 为每个 Server 维持一条常驻活跃会话（stdio 下为常驻子进程），经 `tools/list` 发现工具并映射为现有 `ToolSpec`，执行实现复用 `ToolExecutor` 协议与 Runtime 注册接口。连接池不绑定 Runtime、不管理 Session 状态；活连接、凭据和池状态只留在部署侧，不进入 `ToolSpec`、Context、Module 或 ExecutionPlan。

### 部署注册

```python
from pygent import Context, ToolAuthorizationDecision, ToolKit, tool
from pygent.runtime import LocalRuntime
from pygent.tool import MCPClientPool, MCPStdioTransport


servers = {
    "github": MCPStdioTransport("github-mcp-server", args=("--token", "...")),
    "search": MCPStdioTransport("search-mcp-server"),
}
pool = MCPClientPool(servers=servers, max_concurrency={"search": 1})
await pool.connect()

# MCP 工具使用现有 Runtime 注册接口注册执行器，只注册一次。
runtime.register_tools(pool.executors())


@tool(tool_id="local.calculate", version="1", side_effect=ToolSideEffect.PURE)
def calculate(expression: str) -> str:
    """计算一个表达式。"""

    return expression


python_toolkit = ToolKit(calculate)
python_toolkit.register_into_runtime(runtime, executor_factory=executor_factory)
```

`pool.executors()` 返回 `tuple[tuple[ToolSpec, ToolExecutor], ...]`，不引入新的公共注册对象；连接池不提供 `bind(runtime)`。工具身份为 `<namespace>.<server>.<remote tool name>@<version>`：version 在配置基值上附加稳定契约指纹，定义未变时身份保持稳定，定义变化不会静默复用旧版本，需要按新版本重新注册执行器并重新装配。不同 Server 暴露同名工具时，模型可见名称确定性地加 Server 前缀（如 `github.get_file`），唯一名称保持原名。`max_concurrency` 按 Server 用信号量限制并发调用，保护不接受并行请求的 Server；默认经 JSON-RPC 多路复用不限并发。`MCPTool` 是连接池的内部装配对象（`server`、`name`、`spec`、`executor`），不是公共导出，也不进入 Module 状态。

### Session 选择

Session 阶段只选择工具声明，不重复向 Runtime 注册执行器：

```python
toolkit = ToolKit(
    calculate,
    *pool.tools(
        servers=session.enabled_mcp_servers,
        filter=session.mcp_tool_filter,
    ),
)

model_layer = ModelCallLayer(
    model_group=model_group,
    retry_policy=retry_policy,
    generation=generation,
    tools=toolkit.definitions,
)

tool_layer = ToolCallLayer(
    tools=toolkit.specs,
    authorization=authorization,
)

agent = ReActLayer(model=model_layer, tools=tool_layer)
context = toolkit.make_visible_in(Context())
```

`pool.tools(servers=None, names=None, filter=None)` 返回当前发现目录的固定快照：三个参数取交集，`None` 表示不限制，空列表表示选择空集；`names` 匹配远程 MCP 工具名（`MCPTool.name`），不是重命名后的模型可见名。`filter` 在装配时运行。一次装配得到的工具集合固定；Session 配置变化后由应用重新构造 `ToolKit` 和 Agent，不修改已运行 Execution 的声明。多个 Session 共享同一连接池与 Runtime，各自 `tools()` 选择得到互不相同的可见集合。

### 会话生命周期

- MCP 执行经池内活会话多路复用，不按调用冷连接拉起子进程；`MCPStdioTransport` 保留为无池单次用法后备（子进程生命周期限于单次操作）。
- 断线采用懒重连：下一次调用触发重连并重新 `initialize`，重连失败抛出可重试的 transport 错误；重连后刷新工具目录，但不静默更改已注册声明。
- `pool.refresh()` 重新执行 `tools/list` 并重建快照；已装配的 ToolKit 与运行中的 Execution 不受影响。刷新不写入 Runtime：新增或新版本的工具要先注册其 `(ToolSpec, ToolExecutor)` 才能执行，再为新 Session 重新装配 `ToolKit` 与 `ToolCallLayer`。
- `await pool.aclose()` 先 join 在途调用再关闭会话，对齐 `DefaultModelInvoker.aclose()` 的严格关闭语义；关闭后的调用按可重试 transport 错误返回。

筛选只影响工具可见性；工具调用仍走现有授权与执行机制，工具可见性不等于执行授权。

## 自定义授权 Module

授权 Module 接收包含 ToolCall、已解析 ToolSpec 与请求事实的不可变 `ToolAuthorizationRequest`，返回 `ToolAuthorizationDecision`。决定至少包含原 `call_id`、`allowed`、稳定 `reason_code` 与由应用选择的 `lifecycle`（`"sync"` 或 `"detach"`）。模型提供的 ToolCall 参数不得设置或覆盖 lifecycle。

这两个框架公开 Message 类型具有显式 wire discriminator 和严格字段 codec；其 ToolCall、ToolSpec、permissions、decision 字段及基础 Message metadata 在 Context、持久化和 HTTP Worker 边界无损往返。未知字段或不可移植值必须 fail-closed，不能因远程 placement 丢失授权事实。

```python
class WeatherAuthorization(
    Module[ToolAuthorizationRequest, ToolAuthorizationDecision]
):
    def __init__(self, *, lifecycle="sync"):
        super().__init__()
        self.lifecycle = lifecycle

    async def forward(self, request, context):
        allowed = "weather:read" in request.permissions
        decision = ToolAuthorizationDecision(
            call_id=request.call.call_id,
            allowed=allowed,
            reason_code="allowed" if allowed else "missing_permission",
            lifecycle=self.lifecycle,
        )
        return decision, context
```

ToolCallLayer 必须显式接收自定义授权 Module 或受信执行适配器。两者都未配置时默认拒绝，不得默认放行，也不得把业务授权委托给 Runtime。

## ToolTask 与 ToolResult

ToolCall 是 AIMessage 中的调用请求，不代表已经获得授权或已被执行。授权允许后，调用才被接纳执行。被拒绝的调用不创建 ToolTask，但必须生成 `ToolResult(status="rejected", call_id=<原 call_id>)`，以便 ToolMessage 保留原批次的身份与顺序。direct execution 的同步调用由当前 Root 执行；独立调用须有显式任务设施，Bash 装配对象可以自动持有本地设施。managed Runtime 通过公共基础设施接纳并持有 ToolTask。两种模式都不把业务授权决策交给 Runtime。

同一 `AIMessage` 内的 `ToolCall.call_id` 必须唯一。重复 ID 的所有调用在 visibility、authorization 和 ToolTask admission 之前明确返回 `error_code="duplicate_call_id"` 的 validation rejection；框架不能依赖 Provider 通常生成唯一 ID，也不能让两个调用共享同一 ToolTask。

ToolTask 的公开快照至少包含 `task_id`、`call_id`、`tool_id`、`version` 和 `state`。ToolResult 至少包含 `call_id`、`status`、可选 `task`、可选的严格 JSON `output`、`error_kind`、`retryable` 与 `side_effect_committed`。`timeout` 或 `unknown` 状态不得默认把 `side_effect_committed` 设为 false。`status="cancelled"` 表示调用未产生最终业务结果即被终止：ReAct 立即响应打断（见 Agent SDK）中未开始或进行中被终止的调用使用该状态，`error_kind="cancelled"`、`error_code="interrupted_by_steering"`、`retryable=False`；未开始的调用 `side_effect_committed=False`，进行中被终止的调用副作用是否已发生未知，记为 `None`。已完成调用保持其真实结果不变。cancelled 结果只出现在支持执行中取消的部署（ephemeral managed）；durable 执行上工具批次完整执行，不产生 cancelled 结果。direct 独立任务由显式传入或 Bash 装配对象持有的任务设施承载；自动内存设施不承诺 Runtime 持久恢复。

同步 Agent-backed Tool 在 managed execution 中可以作为当前 Execution 的结构化 Child；detach 时任务设施创建独立 ToolTask，未配置有限等待时 ToolCallLayer 立即返回 `ToolResult(status="detached", task=<ToolTask 公开快照>)`。该调用自此不再是 Child，但仍受声明的 Binding、资源与 capability 治理。需要故障后重新获得时，由独立 Job 承载该 ToolTask，调用方必须要求并获得相应 durable task capability。

```python
detached_tools = ToolCallLayer(
    tools=(weather,),
    authorization=WeatherAuthorization(lifecycle="detach"),
    executor_registry=executor_registry,
    max_concurrency=16,
)
runtime.attach_executor_registry(executor_registry)
runtime.attach_tool_task_manager(tool_task_manager)
bound_detached_tools = detached_tools.bind(runtime, binding=binding)
tool_message, _ = await bound_detached_tools.invoke(ai_message, context)
detached_result = tool_message.results[0]
task = detached_result.task

snapshot = await runtime.get_tool_task(task.task_id)
await runtime.cancel_tool_task(task.task_id)
final_result = await runtime.get_tool_result(task.task_id)
```

`ToolTask` 是不可变 JSON 快照，不携带 Runtime 对象或活 handler。查询、取消和取结果都使用稳定 `task_id`。

## 多模态工具结果

标准 `FileTools` 使用一个文件读取入口：

```python
from pygent import ToolKit
from pygent.tool import FileTools

files = FileTools(
    workspace_root="./workspace",
    max_media_bytes=20 * 1024 * 1024,
    max_image_output_bytes=3_500_000,
    max_image_edge=2048,
    max_image_pixels=40_000_000,
    max_video_output_bytes=12_000_000,
    max_video_duration_seconds=120,
    max_video_edge=1280,
    max_video_fps=15,
    max_video_bit_rate=1_000_000,
    max_pdf_render_pixels=20_000_000,
    max_search_files=10_000,
    max_search_output_bytes=50 * 1024,
    max_grep_line_length=500,
)
read_tools = ToolKit(files.read)
```

`read(file_path, limit=None, offset=None, pages=None, page=None)` 根据文件类型选择读取策略。
相对路径从 `workspace_root` 解析，默认拒绝 workspace 外路径。参数类型由工具 Schema 校验。
文本只使用 `limit` 和 `offset`。PNG、JPEG、GIF、WebP 和 MP4 忽略分页参数，直接返回媒体块。
PDF 默认提取文本。选择单页用 `page=2` 或 `pages="2"`，连续页用 `pages="2-5"`。
PDF 的两种选页参数互斥。选页后忽略行范围，按页码顺序返回渲染后的 PNG。
图片先验证实际格式、尺寸、像素数和动画状态。
满足模型输出边界的小图保持原字节；超出 2048 px 长边、3,500,000 字节输出预算或带 EXIF
方向的图片会纠正方向、等比缩放并受控重编码。动态 GIF 被明确拒绝。PDF 渲染页复用同一
图片管线。视频转码码率上限由 `max_video_bit_rate` 约束；若按最低码率推算仍无法装入
输出预算，读取在转码前直接失败并提示调整 `max_video_output_bytes`。读取器使用
`MediaSource.inline(bytes)` 把有界媒体字节规范化为 Base64，并返回
文本块和 `MediaBlock`。Base64 位于结构化 `content`，不会复制到业务 `output` 或
日志；OpenAI-compatible Adapter 最终生成 `data:<mime>;base64,...`。空媒体、格式不匹配、
解码像素、渲染像素或媒体总字节超限以及读取失败都会返回明确的工具错误。业务 `output`
记录原始/交付尺寸和大小、最终 MIME 及转换步骤；未知二进制文件返回有界元数据描述。

MP4 的模型交付预算默认为 120 秒、12,000,000 字节、1280 px 长边和 15 FPS。部署环境的
安装 `pygent-ai[video]` 后，读取器通过 PyAV 验证真实容器流、时长、尺寸、帧率和编码，
并在需要时输出 H.264/yuv420p 视频及 AAC 单声道音频；环境中已独立安装的 `av` 也会被
自动使用，不要求它必须来自该 extra。没有 PyAV 时，读取器继续探测 `PATH` 中成对存在的
`ffmpeg` 与 `ffprobe`。两种后端都未找到时，小于交付字节预算且具有 MP4 签名的文件以
`processing="passthrough_unverified"` 原样返回；必须压缩的文件明确失败为
`video_processing_unavailable`，不会假装已经验证时长或编码。视频预算属于部署配置，
不会增加 `read` 的模型可见参数。降级成功的模型可见文本和业务 metadata 都附带安装
`pygent-ai[video]` 或完整 FFmpeg 可改善校验与归一化效果的提示。基础安装不会拉取 PyAV。

模型调用示例：

```json
{"name": "read", "arguments": {"file_path": "screenshots/result.png"}}
```

返回普通字符串、对象、Pydantic model 或其他严格 JSON 值的工具保持原行为。工具需要把
文本、JSON、图片或视频作为模型可见的有序内容块返回时，显式返回 `ToolOutput`：

```python
from pygent import (
    MediaSource,
    ToolOutput,
    ToolResultJson,
    MediaBlock,
    ToolResultText,
    ToolSideEffect,
    tool,
)


@tool(
    tool_id="media.load_image",
    version="1.0.0",
    side_effect=ToolSideEffect.READ,
)
def load_image(resource_uri: str) -> ToolOutput:
    return ToolOutput(
        output={"resource_uri": resource_uri, "width": 640, "height": 480},
        content=(
            ToolResultText("工具读取到的图片。"),
            ToolResultJson({"width": 640, "height": 480}),
            MediaBlock(
                media_type="image",
                mime_type="image/png",
                source=MediaSource.resource(
                    resource_uri,
                    sha256="0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
                    size_bytes=12345,
                ),
                width=640,
                height=480,
            ),
        ),
    )
```

`output` 是任务查询和业务持久化使用的严格 JSON；`content` 是模型可见投影。两者不会
互相隐式复制。`ToolResultJson` 在没有原生 JSON 内容块的协议上编码为独立文本块。
图片和视频分别使用 `media_type="image"` 与 `media_type="video"`，MIME 必须与类型匹配。
媒体的 `width`/`height` 必须成对提供；inline 图片会自动探测，视频可另外提供
`duration_seconds`、`fps` 和 `has_audio`。resource/URL 媒体建议由工具显式填写这些元数据，
以便在不读取传输数据的情况下进行上下文 token 预算。

内置协议按各自原生 wire contract 投影媒体：Anthropic Messages 的 `tool_result`
和 OpenAI Responses 的 `function_call_output` 默认接受图片；Gemini 3.x 使用
`functionResponse.parts[].inlineData`，Gemini 2.x 会在路由阶段把媒体投影为 unavailable
文本。Chat Completions 的官方 tool message 没有标准化媒体块，因此只对显式配置了
`MediaTransportCapabilities` 的兼容 endpoint 开启图片或视频。当前三个原生函数结果
协议都不声明视频支持；视频只在明确支持 `video_url` 的兼容 endpoint 上传递。

`MediaSource.inline(data)` 接受有界 `bytes` 并规范化为 Base64；
`MediaSource.remote_url(url)` 保存 Provider 可访问的公开 HTTP(S) URL；
`MediaSource.resource(uri, sha256=..., size_bytes=...)` 保存稳定资源引用，由部署边界的
`MediaResolver` 解析。文件句柄、任意本地路径和 Provider 请求结构不能进入内容块。
需要跨进程恢复时应使用稳定 resource，并保存摘要与大小。

内容块连同 `call_id`、MIME、资源引用和顺序进入 Message/effect/durable codec。只有
`status="succeeded"` 的 ToolResult 可以携带 `content`；direct、managed 和 detached
任务使用同一结果类型。prepared-request 事件只记录媒体身份、摘要和大小，不复制内联
Base64。模型组按声明顺序跳过无法消费媒体结果的模型或 endpoint，并发布
`model.route.skipped`；存在兼容候选时由其接收原媒体。全部候选都不兼容时，Invoker 为
首个候选生成一次不持久化的模型请求投影，把媒体表示为保持原 `call_id` 的不可用说明，
让模型可以继续回复。原 ToolResult 与 Context 不变。资源无法解析、摘要不符或媒体超限且
无法通过候选能力筛选处理时，模型调用仍在 Provider I/O 前明确失败。

`MediaBlock` 与 `MediaSource` 同时是用户消息多模态输入的块类型：`UserMessage.media`
接受相同构造与校验，路由门控、request-local 投影、token 估算和 `not_viewed` 降级共用
同一套管线；各 Adapter 把用户媒体编码为该协议原生的 user 消息部分。投递细节见
`docs/llm/SDK.md` 的「多模态用户消息」。

仓库提供 opt-in live probe，使用标准 `FileTools.read` 验证图片与视频完整链路，
并只输出脱敏结果。下面的命令仅测试 `.env` 中 AZ endpoint 的指定模型：

```powershell
uv run python -m tests.live.multimodal_tool_result_probe --az-only --az-model glm-5.3-flash
```

进程内独立任务设施可以使用
`InMemoryToolTaskManager(registry, max_retained_tasks=1024, emit=None)`。该上限只保留最近完成的
task snapshot/result；运行中的任务不会被淘汰，超过窗口的查询返回不存在。需要跨进程
或长期查询的任务必须使用 durable Job/ToolTask 实现，不能依赖扩大内存窗口模拟持久化。

任务设施支持独立事件 sink：`InMemoryToolTaskManager(registry, emit=...)` 与
`DurableToolTaskManager(history, registry, emit=...)` 接受一个异步 `emit(kind, data)` 回调。
`tool.task.started` 表示 admitted ToolTask 进入 RUNNING 生命周期状态；`tool.started` 表示该
任务内的一次 ToolRunner 调用开始执行——两者属于不同边界，性能统计必须显式选择 ToolTask
lifecycle（`tool.task.started` → `tool.task.*`）或 invocation（`tool.started` →
`tool.completed`），不能混用。到达终态时发布 `tool.task.completed` / `tool.task.failed` /
`tool.task.cancelled` / `tool.task.unknown`，data 携带 `task_id`、`call_id`、`tool_id`、
`status`；由 durable Job 承载的任务另带 `job_id` 与 `attempt` / `recovery`：crash recovery
重放会为同一 logical ToolTask 再次发布 `tool.task.started`，观察方必须用 attempt/recovery
区分 event duplicate、recovery attempt 与新 execution。任务执行内的 runner 级
`tool.started` / `tool.completed` 等事件也经同一 sink 发布。

该 sink 是 best-effort 的实时观察通道，不是 durable 或权威的 ToolTask 事件流：终态先落库、
后发布，进程在两者之间崩溃时该事件不会补发，恢复执行也不会重放历史事件。应用不得以
"收到 tool.task.completed" 判断 durable ToolTask 是否完成，必须以 `get_task` / `get_result`
/ Job 查询得到的 ToolTask/Job state 为权威，并在需要 durable observation 时对账；真正的
durable lifecycle subscription 需要独立的事件 journal，再把 sink 作为该事件源的实时投影。
sink 失败——包括 observer 自身抛出的取消——不会改变任务结果；只有 ToolTask owner 自身的
取消才照常传播。Bash/PowerShell/Zsh/Terminal 装配对象的 `task_event_sink=...` 只作用于
自动创建的本地设施；显式传入的 `task_manager` 由其所有者自行配置 sink。

当 Binding 的 durable capability 实际生效时，detach admission 必须按稳定 logical key 原子 get-or-create 一个独立 Job；该 key 绑定 run/Root/Module path、该 Module 在 Execution 内的确定性 occurrence、call 与 idempotency identity，确保 Parent recovery 不会重复创建 Job，同时保证跨轮或重复 Module 调用即使复用 `call_id` 也不会折叠成同一 Job。occurrence 必须由可重放调用顺序派生，不能使用随机数或仅使用参数 hash。返回的 `ToolTask.job_id` 指向该 Job。`JobRef(job_id, task_id)`、`JobSnapshot` 与 `JobState` 都是严格、不可变的公开值：Job 保存 logical key、Binding、ExecutionPlan、resource 与 required-capability 身份以及可移植 ToolSpec/ToolCall 请求，但不保存 callback、handler、registry、连接或 Runtime 对象。

```python
task = detached_result.task
job = await runtime.get_job(task.job_id)
assert job.ref == JobRef(task.job_id, task.task_id)

# 进程重启后，先重建同一声明并 bind，再显式恢复：
recovered = await runtime.recover_tool_jobs(bound_detached_tools)
```

`recover_tool_jobs()` 在启动 executor 前重新验证 Binding identity、ExecutionPlan identity、ToolSpec version、resource identity 与 required capabilities，并重新进入该 Binding 的共享 Tool capacity/resource gates。任一身份或 capability 不匹配都拒绝恢复，不得回落为直接调用 registry。`RUNNING` 的非幂等副作用在崩溃后变为 `unknown`；固有幂等，或携带稳定 idempotency key 的调用，才允许创建新的 Job attempt。

`ToolSpec.sandbox_profile="restricted"` 对应必需 capability `tool.sandbox.restricted`；其他 profile 使用同样的 `tool.sandbox.<profile>` 稳定命名。该 capability 只能由为精确工具身份注册的兼容 sandbox-aware executor 提供，不能由 ToolSpec 自证或由应用手工字符串替代。bind/compile 负责预检和报告；managed invocation、durable detach admission 与恢复发现 executor、profile、durable reconnect 或部署修订不兼容时必须 fail closed，并报告具体缺失能力。

部署执行注册表按 `(tool_id, version)` 解析 executor。普通 executor 与 Agent-backed executor 可以有不同内部适配器，但必须共享上述 ToolCall、ToolTask、ToolResult、sync/detach 与授权契约；ToolSpec 不携带 executor 或 Agent 对象。

Agent-backed executor 使用普通 ModuleDependency 和应用转换函数，不创建第二套 Agent API：

```python
executor = AgentToolExecutor(
    agent=bound_or_raw_agent,
    request_builder=lambda spec, call: (to_message(call), to_context(call)),
    result_builder=lambda message, context: to_json_result(message),
)
executor_registry.register(tool_id, version, executor)
```

使用自定义调用 adapter 时，adapter 接收同一个 `ToolExecutionContext`，因此可以按
本次调用的 deadline、`execution_id`、`task_id` 与 recovery 状态解析部署资源，而不把
运行状态保存到 Agent 或全局变量中：

```python
async def invoke_agent_tool(spec, call, execution_context):
    session = await sessions.resolve(
        execution_id=execution_context.execution_id,
        task_id=execution_context.task_id,
        recovery=execution_context.recovery,
    )
    return await session.invoke(spec, call, deadline=execution_context.deadline)

executor = AgentToolExecutor(invoke=invoke_agent_tool)
```

managed sync 调用通过当前 ExecutionScope 成为结构化 Child，继承 lineage、deadline、取消和 join；detach admission 会先可靠建立独立 ToolTask，再在 Parent 可以返回 detached 引用后启动 Agent Root，因此 `max_runnable_runs=1` 也不能形成 Parent RESUME 与新 Root 的互等死锁。detach 创建后台 Task 时不得继承原 Parent execution scope。

`ToolCallLayer` 与 `AgentToolExecutor` 只通过公开 `pygent.core` Infrastructure SPI 取得 Tool permit、executor registry resolver、幂等 key、managed effect 和当前执行状态，不导入私有 `_execution_scope`。用户自定义工具基础设施 Module 使用同一 SPI；Runtime 仍只负责治理与解析，不实现授权、schema、executor 或 Agent 业务逻辑。

## 构造工具层

```python
tools = ToolCallLayer(
    tools=(weather,),
    authorization=WeatherAuthorization(),
    executor_registry=executor_registry,
    max_concurrency=16,
)
```

ToolCallLayer 使用仅关键字构造参数。Layer 的 `max_concurrency` 只限制单次调用的工具 fan-out。direct execution 不增加跨 Root 门禁；managed execution 中，该值不替代 Binding 跨 Execution 总并发或 resource capacity。

managed 部署也可以让 Layer 省略 `executor_registry`，并在服务启动时调用 `runtime.attach_executor_registry(executor_registry)`；Runtime 按 `(tool_id, version)` 解析 executor 并治理其 permit。业务授权仍必须由 Layer 的应用授权 Module/适配器完成。

## 在组合层中调用

```python
class ToolStep(Module[AIMessage, ToolMessage]):
    def __init__(self, tools: ToolCallLayer):
        super().__init__()
        self.tools = tools

    async def forward(self, message: AIMessage, context: Context):
        tool_message, unchanged_context = await self.tools(message, context)
        return tool_message, unchanged_context
```

ToolCallLayer 从 AIMessage 的 `tool_calls` 读取调用，并返回聚合 ToolMessage。即使并发调用的完成顺序不同，或结果混合 success、rejected、failed 与 detached，`tool_message.results` 也必须与原 `message.tool_calls` 顺序一致：

```python
assert [r.call_id for r in tool_message.results] == [
    call.call_id for call in ai_message.tool_calls
]
```

## 作为 Root 直接调用

```python
tool_message, context = await tools.invoke(ai_message, context)
```

直接调用要求 ToolCallLayer 具有本地执行 adapter；独立 admission 另需任务设施和 detach 授权。Bash 的 local_layer 装配可复用 bound handler 所属的 task_manager，调用方负责设施关闭与跨 Root 治理。

## 作为 Root 使用已有 Binding

```python
bound_tools = tools.bind(runtime, binding=binding)
tool_message, context = await bound_tools.invoke(ai_message, context)
```

这里是把 ToolCallLayer 作为 Root 接入已有 Binding。作为子 Module 时默认继承 Parent Binding；只有需要独立治理边界时才使用不同 Binding。

长任务的进度通过同一 Execution 的事件通道观察：

```python
async with bound_tools.stream(ai_message, context) as stream:
    async for event in stream:
        ...
    tool_message, context = await stream.final_result()
```


## 标准文件读取分页

`FileTools.read(file_path=..., offset=1, limit=...)` 的 `offset` 是从 1 开始的行号，
`limit` 是最多返回的行数。先跳过目标行之前的内容，再对本次选中的文本应用
`FileTools(max_read_bytes=...)` 的字节预算（默认 1 MiB；行号和提示文字不计入预算）。
因此可以分页读取超过 1 MiB 的文件。LF、CRLF 和 CR 换行统一返回为 LF。

达到字节预算时优先保留完整行，并在结果中提示 `continue with offset=N`。
如果首个目标行本身超过预算，会返回该行的 UTF-8 完整字符前缀，并明确提示
行偏移不能读取该行余下内容，需要使用支持字节范围的工具。显式 `limit` 已满足或
文件已读完时不追加大小截断提示。PDF 文本提取最多读取前 20 页，沿用相同的行范围和字节预算。
不指定行范围时保留原有的无行号格式。指定 `offset` 或 `limit` 后，页标题和页间空行也计入行号。

Bash 的等待优先级为：调用 `timeout` > 装配配置 > 默认 600 秒。`timeout=0` 立即返回任务引用，`is_background=True` 同样立即返回；负数、非有限数和非数字被拒绝。覆盖值不修改装配配置，direct 和 managed 共用同一解析规则；该值不授予 detach 权限，也不延长 Runtime 的执行预算。`ToolSpec.wait_timeout_parameter="timeout"` 显式声明覆盖来源，不改变其他工具同名参数的含义。
