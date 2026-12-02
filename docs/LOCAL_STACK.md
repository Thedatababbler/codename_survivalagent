# 本地栈：折叠与交接（实现说明）

分支 `local-handoff`，2026-12-02。方案与用户决定的原文在 `docs/survival_local_handoff.md`；新服务器上的部署步骤在
`docs/LOCAL_BRINGUP.md`。本文件说明实现了什么、规则是什么、哪些地方与上游或与方案有出入。到目前为止没有用真实模型跑过任何一次，
全部验证来自脚本模型的正对照。

## 1. 结构

| 部分 | 文件 |
|---|---|
| 本机设置（路径、端口、用户编号、模型服务、slurm） | `configs/site.yaml`，读取：`src/orchestra/site.py` |
| 计数器（按所服务模型的分词器；文件在部署时准备） | `src/survival/lh/tokens.py`，`scripts/lh_prepare_tokenizer.py` |
| 硬额度（逐层预留、结算；批次额度是带锁的文件） | `src/survival/lh/budget.py` |
| 后端与唯一的调用入口（重试、退避、账本） | `src/survival/lh/backends.py` |
| 策略函数的驱动与检查（`decide`、`compact`、`handoff`、`observe`） | `src/survival/lh/policy.py`；语法检查与子进程沿用 `policy_ast.py`、`policy_child.py`、`cb_policy.Child` |
| 智能体命令的沙盒环境、两个本地命令 | `src/survival/lh/toolenv.py`，`src/survival/lh/tools/{search,open_doc}.py` |
| 会话（执行者、子智能体、题目串、存盘与续跑） | `src/survival/lh/session.py` |
| BrowseComp-Plus 适配（索引、密封、划分、题目串） | `src/survival/lh/bcp.py`，`configs/bcp.yaml`，`scripts/bcp_prepare.py` |
| 密封侧评分与汇总 | `src/survival/lh/judge.py`，`scripts/lh_judge.py` |
| 题目串的参照点（平均分配、事后最优；只有接口） | `src/survival/lh/reference.py` |
| 运行入口 | `scripts/lh_run.py` |
| 五个对照组、固定函数、各组的函数 | `configs/lh_arms/`，`configs/lh_policy_pi0/`，`configs/lh_policies/` |
| 运行设置、提示词 | `configs/lh_run.yaml`，`configs/lh_prompts/` |
| slurm 模板与渲染 | `deploy/slurm/*.tmpl`，`scripts/slurm_render.py` |
| 脚本模型、假服务、测试夹具 | `src/survival/lh/fake.py`，`scripts/lh_fake_server.py`，`tests/fixtures/bcp_mini/` |
| 隔离方式（配置项、系统调用过滤与监督进程、权限基准） | `configs/site.yaml` 的 `isolation`；`src/orchestra/sandbox/{policy,exec,guard,seccomp,permwatch}.py` |
| 正对照、单元测试 | `scripts/positive_control_local.py`（49 条），`scripts/positive_control_isolation.py`（16 条），`tests/test_lh_units.py` |

ContextBench 那套代码没有因此改变行为。被改动的共用文件：`policy_ast.py`（多认两个函数名；`.spawn` 只在检查 `handoff` 时允许）、
`policy_child.py`（多了 `tools.spawn`，`handoff` 与 `observe` 的调用方式）、沙盒三个文件和 `cb.py`、`cb_policy.py`
（本机的值改为从 `configs/site.yaml` 读；非 root 拒绝运行）、`cb_run.py`（删掉无调用的 `summary_instruction`）。

## 2. 一次会话怎么走

- 一个会话 = 一个执行者依次回答 N 道题；单题模式就是 N = 1。题目在密封目录，程序只把题目文字交给会话。
- 执行者每次回复以一个动作结尾：`search <词>`、`open <文档号> [第几段]`、`FINAL ANSWER: <答案>`。前两个是本地命令，
  在沙盒里以智能体用户运行，只读本地索引；默认不提供通用 shell（正对照里可打开）。
- 当前题目写在第 2 条消息（任务消息）里，折叠和交接都不会丢掉它；下一题到达时任务消息被换成新题，同时在对话里追加一条送达消息。
- 每一步之前：`decide` 最多被问 3 次。它选的动作若不被本组允许或次数已用完，记为诊断项，这一步不做任何管理动作。
- 窗口由程序强制：每次调用前“上下文 + 最小输出”必须放得下。放不下时，允许折叠且有次数就由程序用固定的 `compact` 折叠，否则丢最旧的轮次。
- 工具输出进入上下文之前经过 `observe`（默认原样返回），再由程序截到上限。

## 3. 四个函数

    decide(state) -> "none" | "compact" | "handoff" | "give_up"
    compact(messages, state, tools) -> messages          # tools.summarize, tools.count_tokens
    handoff(messages, state, tools) -> messages          # 另有 tools.spawn(brief, carry, budget, max_steps, window, model)；见 §10
    observe(output, state) -> output

- 运行方式与 ContextBench 的策略函数相同：语法树白名单、单独的沙盒子进程（智能体用户、无网络、无可读写目录）、每个返回值都检查、
  失败就退回固定函数（`configs/lh_policy_pi0/`，哈希锁在 `lh/policy.py`；其中 `compact` 与 ContextBench 的固定副本逐字节相同）。
- `state` 只有数字和标志：上下文占比、窗口、剩余额度与已用占比、折叠与交接的已用次数和占比、已完成题数与总题数、本题步数等。没有题目内容。
- 交接：`brief` 与 `carry` 的每一行必须是当前上下文里的行，或本次调用中 `tools.summarize` 的回复里的行；每次 `handoff` 最多 2 个子智能体；
  子智能体的额度不超过剩余额度的 `sub_budget_share`，它花的 token 全部记在本题（会话）的额度上；结果带 `[Sub-agent result]` 标记、
  长度有上限；子智能体没有策略、不能再开子智能体。交接失败（任何一项检查不过、超时、崩溃、没有真的开子智能体就改写上下文）→ 不交接，
  允许折叠时由程序用固定的 `compact` 折叠。
- `give_up` 只在题目串里有效：当前题记为未答，下一题送达。单题时只记诊断项。
- 没有 `remind`：本地栈不给执行者发提醒文字。

## 4. 额度、计数、账本、续跑

- 层级：子智能体 → 会话（实验变量：单题时是 `task_budget`，题目串时是 `session_budget`；都以成本计，见 §10）→ 安全上限 → 批次（可选）。
- 每次模型调用前：用程序自己的计数器数输入，预留“输入 + 允许的最大输出”；任何一层放不下就不调用。输出上限不超过剩余额度，
  回复若比允许的长就截短。结算数不可能超过预留数，所以没有任何一层会超过上限。
- 批次额度是一个带文件锁的 JSON，多个进程共同扣减。
- 触发判断、窗口检查、记账用同一个计数器；服务端返回的用量不读。
- 单次调用失败会重试（次数与退避在 `configs/site.yaml`）；仍失败则本次调用不记账，会话带着上一步存好的状态停下（退出码 3）。
- 每一步结束后存盘（`state.json`）；账本（`ledger.jsonl`，每次调用一行，落盘后才继续）是花费的唯一依据。续跑时额度按账本恢复：
  丢失的那一步已经花掉的 token 仍然记着（`lost_on_interrupt`），不会记第二次。已有 `result.json` 的会话不重跑。
- 一次交接是一个整体：中途断掉，续跑时从交接之前重做；已花的子智能体 token 记为丢失。

## 5. 五个对照组（`configs/lh_arms/`）

| 组 | 折叠 | 交接 | 函数 |
|---|---|---|---|
| `none` 无管理 | 否 | 否 | 无；上下文满了丢最旧的轮次 |
| `fold_only` 只许折叠 | 是 | 否 | 0.75 窗口时折叠（π_0 的 `compact`） |
| `handoff_only` 只许交接 | 否 | 是 | 0.75 窗口时交接 |
| `both_fixed` 都许，固定规则 | 是 | 是 | 0.75 窗口时：本题还没交接过且已用额度不超过 60% 就交接，否则折叠 |
| `both_evolved` 都许，进化得到 | 是 | 是 | 起点是 `both_fixed` 的副本。**本地栈的进化程序还没有写**，在跑过进化之前这一组与 `both_fixed` 相同 |

`max_folds`、`max_handoffs` 是每个会话的次数上限（题目串共用一份）。

## 6. BrowseComp-Plus：确认到的事实与我们的出入

上游的事实（仓库、提交号、许可证、规模、检索与评分方式）记在 `configs/bcp.yaml`。它们是 2026-12-02 从上游仓库、数据集页面和论文网页上
查到的，由调研子任务完成，我们没有逐项复核，也没有把任何数据下载到这台机器上。部署时第一步应当核对提交号和文件名。

与官方做法的出入（都需要在结果里说明）：

| 项目 | 官方 | 我们 |
|---|---|---|
| 关键词检索 | Pyserini 的预建 BM25 索引（需要 Java 21） | 用语料自建 sqlite FTS5 索引（BM25 排序，纯 CPU，无 Java）。分词与参数不同，检索结果不会逐条相同 |
| 片段长度 | 前 512 个 token（Qwen3-0.6B 分词器） | 前 `snippet_chars` 个字符（默认 2000） |
| 读全文 | `get_document` 默认关闭 | `open` 默认提供，按段返回 |
| 裁判 | 仓库默认 Qwen3-32B（vLLM），论文用 gpt-4.1 | 用官方的评分提示（从固定提交的检出里读出，不改写），裁判模型由用户决定 |
| 指标 | 准确率、证据召回、检索次数、校准误差 | 准确率、未答率，按题目位置和分层；证据召回与校准误差没有实现 |
| 难度分层 | 数据集没有难度标签 | 记录每题的证据文档数、金标文档数作为可用的替代；`stratum` 字段留空 |

题目文件要用上游自己的解密脚本得到，我们不重写它。划分规则：`sha256("<盐>:<题号>")` 落在哪个累计份额区间；份额和盐在 `configs/bcp.yaml`，
各题的归属只写进密封目录。

## 7. 隔离方式（2026-12-02 用户决定）

`configs/site.yaml` 的 `isolation` 必须写明，没有默认值。未写、写了不认识的值、写了 `container`（预留，未实现），或本机不满足所写方式的
条件，一律拒绝运行并报错；程序不会自己换成别的方式。守卫（`guard.require_sandbox`）和启动器（`sandbox/exec.py`）各查一遍。

| 方式 | 条件 | 做法 |
|---|---|---|
| `separate_user` | 驱动程序是 root | 现状：Landlock + 网络拦截库，启动器切换到 `identity.agent_uid` 这个普通用户后再执行命令 |
| `landlock_seccomp` | 驱动程序是普通用户（是 root 时拒绝）；内核能装带监督进程的系统调用过滤 | 见下 |
| `container` | — | 预留，未实现 |

**`landlock_seccomp` 怎么做。** 这种方式下智能体与驱动程序是同一个用户，文件属主不提供任何保护，所以：

- 启动器先分出一个子进程。子进程自成一个会话，套上 Landlock 规则，设 `no_new_privs`，装上系统调用过滤，再执行命令；过滤对它之后的
  全部子进程都有效，去不掉。启动器自己留在过滤之外，做监督进程。
- 名单里的系统调用不是简单地返回错误，而是交给监督进程：它判断、回答“权限错误”（不杀进程），并把每一次拒绝写进日志
  （`denials-<角色>.denials.jsonl`）。所以不管是哪个程序发起的（包括静态链接的程序），拒绝都有记录；越界扫描把每条记为
  `syscall_denied`（WARNING）。监督进程不在了，内核对这些调用一律返回错误（失败时是关着的）。
- 名单（x86-64；全文在 `seccomp.py` 开头）：改权限与改属主的全部调用（含带 ACL 的扩展属性）；向本会话之外发信号（`setsid` 被拒，
  所以“本会话”恰好就是它自己起的进程）；除 TCP 与本地流式套接字以外的一切套接字；`connect` / `sendto` 到不是“允许的本机端口”的地址，
  到本地套接字地址的一律拒绝；`ptrace`、读写别的进程内存、改别的进程的资源上限与调度；命名空间与挂载；`keyctl`、`bpf`、`io_uring`、
  内核模块等；System V 与 POSIX 的共享 IPC。`clone3` 返回“未实现”，让 libc 改用 `clone`（它的标志可以检查）。
- Landlock 侧收紧：不再整体授予 `/proc`，只授予几个与进程无关的文件（`meminfo`、`cpuinfo`、`stat` 等），所以 `/proc/<别的进程>` 和
  `/proc/self` 都读不到；`/dev` 只授予 `null`、`zero`、`full`、`urandom`、`random`、`tty`，`/dev/shm` 不可写。
- 执行者、子智能体、策略函数子进程走的是同一个启动器，都适用。

**对正常操作的影响（从严处理的代价）。**

- 工作区内也不能 `chmod` / `chown`（过滤器分不清路径）。脚本要用 `bash x.sh`、`python3 x.py` 来运行；`cp -p`、`tar`、`install`、
  `git` 的某些操作会报权限错误。本地栈的智能体只有 `search` 和 `open` 两个命令，不受影响。
- 读不到 `/proc/self/*`，`/dev/fd` 也就不可用（bash 的进程替换 `<(...)` 用不了）。
- 不能向已经脱离本会话的进程发信号，不能 `setsid`（`nohup`、`setsid` 这类起后台服务的做法用不了）。
- 没有 UDP（也就没有 DNS）、没有本地数据报套接字（`syslog()` 会失败）。

**权限基准。** `scripts/lh_run.py` 在一批运行开始前记下家目录、`~/.ssh`、各密封目录（及其直接子项）的权限与属主
（`outputs/lh/<运行名>/perm_baseline.json`），每个会话结束后比对；有任何变化就写 `PERMISSION_CHANGED.json`（CRITICAL）并停下，
这个文件存在期间同一批运行不再启动。程序只看不改，不会替用户把权限改回去。`scripts/sandbox_selfcheck.py` 会打印当前的基准和隔离方式。

**已知的剩余风险（`landlock_seccomp`）。**

1. 没有第二个用户：隔离全靠 Landlock 的允许清单和过滤名单。名单之外、又与“同一用户的其他进程”有关的内核接口若有遗漏，就是漏洞。
2. 过滤名单是按 x86-64 的调用号写的；内核新增的调用不在名单里，默认放行。换内核大版本后要复核。
3. `connect` / `sendto` 的地址在用户内存里，监督进程读它和内核用它之间有时间差；TCP 由 Landlock 在内核里兜底，
   本地套接字没有兜底（Landlock 在这个内核版本上不管本地套接字）。多线程程序理论上可以利用这个时间差连上同一用户的本地流式套接字。
4. 监督进程要读被监督进程的内存（`/proc/<pid>/mem`）；系统若把 `ptrace_scope` 设到 2 以上，这一步会失败，
   这时 `connect` 交给 Landlock 判断，`sendto` 带地址的一律拒绝。
5. 智能体能读到 `/etc`、`/usr`、`/sys` 里对所有用户可读的内容，以及授予它的索引目录。
6. 驱动程序被 `SIGKILL` 时，监督进程和它直接起的那个进程会跟着结束，更下层的进程可能留下（它们的名单内调用此后一律失败）。
7. 密封评分没有独立用户：这种方式下“评分用户”不存在。本地栈的评分在驱动程序一侧调用裁判模型，不执行被评内容，不受影响；
   代码仓库实验的密封评分（执行被评代码）不应在这种方式下运行。
8. 在这台开发机上，`unshare` 等调用先被容器自带的过滤器拒绝，轮不到我们的监督进程记录；新服务器上没有这层外部过滤时才会由我们记录。
9. 没有在新服务器上实测过：这里的全部验证是在本机用一个普通用户编号扮演“没有 root 的驱动程序”做的。

## 8. 正对照覆盖了什么（`scripts/positive_control_local.py`，49 条）

数据集与密封、两个命令与沙盒（读不到密封目录、仓库、配置、别的运行；任何地址都连不上）、非 root 被拒、模型地址不猜、计数器、
额度（单进程与四个进程并发）、五个组的开关与次数上限、被禁止动作的诊断、20 个会话上的硬额度与窗口、批次上限、子智能体的记账与沙盒、
只能一层、8 种对抗的 `handoff` 函数、读文件与联网的尝试、`observe`、题目串（按题记账、额度用完后未答、N = 1 等同单题、放弃当前题）、
在 4 个位置中断后续跑、进程中途死掉后续跑、HTTP 假服务上的本地后端（不带密钥、不读服务端用量）、slurm 模板、夹具上的全流程与密封评分、
汇总、参照点。

`scripts/positive_control_isolation.py`（16 条）：以普通用户身份的驱动进程运行 `landlock_seccomp`。25 种越界尝试（改工作区内外、家目录、
`~/.ssh`、密封目录的权限与属主；向驱动进程、无关进程、全部进程发信号；UDP、原始套接字、TCP 外连、驱动进程的本地套接字；静态链接程序的
TCP 与 UDP；读驱动进程的环境变量、内存、根目录；`ptrace`、`process_vm_readv`、改驱动进程的资源上限；新命名空间、新会话、`/dev/shm`、
密封题目）全部被拦下、目标未变、进入越界日志；常见操作不受影响；一整个带交接和子智能体的会话正常跑完；策略函数子进程同样被过滤；
权限基准能发现改动并停下；五种“方式没配好”的情况全部拒绝启动。

## 9. 还不可靠或没有做的地方

1. **没有用真实模型验证过。** 执行者的回复格式（以一行动作结尾）对弱模型是否稳妥、提示词是否合适，都要等冒烟运行。
2. **本地栈没有进化程序。** `both_evolved` 目前只是配置和起点。
3. **检索与官方不同**（见 §6），与论文数字不可比；若要可比，需要另接 Pyserini 的索引。
4. **子智能体中途断掉时整个交接重做**，已花的 token 记为丢失；交接内部没有更细的续跑点。
5. **计数器对每条消息加固定的 4 个 token** 来代表聊天模板的开销，与真实模板有出入；记账与触发用的是同一把尺，但它不等于服务端真正处理的长度。
   窗口上限若贴着模型的真实上限设置，要留余量。
6. **批次额度文件**依赖文件锁，在不支持 `flock` 的网络文件系统上不可靠；持有者崩溃后的预留只在下一个进程启动时回收。
7. **`src/adamas_unit/`（冻结）里仍有写死的路径和默认模型名**，没有动；代码仓库实验（v0.2、v0.3）在新机器上没有数据，对应的正对照会整体标为跳过。
8. **总结调用没有“回复不合格重试一次”**（ContextBench 那套有）；空回复按失败处理。

## 10. 成本记账、子智能体规则、统一接口（2026-12-02 补充；与前文不一致处以本节为准）

**唯一的规则**（`src/survival/cost.py`）：每次模型调用，不管谁发起，

    成本 = 输入 token 数 × 该模型的输入单价 + 输出 token 数 × 该模型的输出单价

token 数是程序自己的计数。交接没有特殊计费：交代文字是子智能体每次调用的输入，返回的结论此后是执行者每次调用的输入。
进化者的调用记在自己的账本里（`backends.evolver_complete`），不进任何任务额度。

**价目表** `configs/prices.yaml`：每个模型一组 `input` / `output` 和 `source`（来源必填）。2026-12-02 用户确认了 API 模型的价格并锁定（**价格经网页转换读取，未逐行核对原页**）；本地模型的价格还没有。模型没有价格时运行拒绝启动。
价目表的 sha256 写进每个结果；一批运行（`outputs/lh/<运行名>/prices.json`）和续跑的会话发现哈希变了就拒绝继续——改价目表等于另开一组实验。
价格最多四位小数；程序内部把成本存成整数（单位的万分之一），预留与结算没有舍入误差。

**单位。** 成本 = token × 单价。单价全为 1 时成本就是 token 数，各层额度就是 token 额度。API 模型若按"美元 / 百万 token"填，成本的单位是百万分之一美元，
`task_budget: 600000` 即 0.60 美元。

**本地模型的单价怎么定（方法；脚本还没有写，留给部署的人）。** 在实际使用的服务配置上实测，两个数：

1. 输入单价 ∝ 每个输入 token 占用的显卡秒 = 显卡数 ÷ 预填充吞吐（输入 token / 秒）；
2. 输出单价 ∝ 每个输出 token 占用的显卡秒 = 显卡数 ÷ 解码吞吐（输出 token / 秒）。

测法：固定一组请求（上下文长度取窗口的一半左右，输出 256 token，并发数取正式运行时的并发数），各跑 3 遍取中位数；预填充吞吐用"只生成 1 个 token"的请求测，
解码吞吐用总时间减去预填充时间。记录模型、精度、vLLM 版本、显卡布局。几个模型之间用同一把尺（显卡秒 / 百万 token），或都除以执行者的输入单价化成比值。
测完写进 `prices.yaml`，`source` 写明日期、配置和原始数字。之后不再改。

**各层额度**都以成本计，都是调用前检查的硬上限：`Client.call` 预留"输入 × 输入单价 + 允许的最大输出 × 输出单价"，放不下就把输出上限降到剩余额度买得起的长度，
连 `min_output_tokens` 都买不起就不调用。配置键：`task_budget`、`session_budget`、`safety_cap`、`sub_max_budget`；命令行 `--batch-budget`。

**子智能体**（`session.SubAgent`；ContextBench 用的是同一个类，经 `cb_sub.Spawner`）：

- 没有折叠、没有记忆文件、不能再开子智能体；命令输出原样进上下文（只按固定长度截断）。
- 窗口、步数、成本上限是 `tools.spawn(brief, carry, budget, max_steps, window, model)` 的参数，不超过配置的最大值（`sub_max_steps`、`sub_max_window`、`sub_max_budget`）
  和剩余额度的 `sub_budget_share`。`model` 只能是配置里 `model.subagent_models` 的键，不在表里就拒绝。
- 每一步之前程序检查：再走一步、之后再做一次收尾调用，三个上限是否都还放得下。有一个放不下，就立刻发收尾要求（`[limit] ...`），
  这次调用的额度因此总是留着的。给出 `FINAL ANSWER:` 就返回（记下触及的是哪个上限）；没给出就是**交接失败**：返回固定的一句失败说明，已花成本照扣。
- 账本按次记一行（`event: subagent`）：模型、交代文字长度、结论长度、步数、成本、是否返回、触及的上限。
- 收尾要求只认 `FINAL ANSWER:` 开头的一行；没有这一行的回复算没给结论。这一点对弱模型是否过严，要等冒烟。

**函数看到的 state 新增**：`prices`、`models`、`cost_used`、`cost_left`、`budget_used_share`、`step_cost`（按当前上下文长度和此前回复的平均长度估的下一步成本）、
`folds_left`、`handoffs`、`handoffs_left`、`handoffs_failed`、`sub_max_*`。

**执行者的读数**：每条命令输出之后由程序加一行 `[resources: budget N% used | context N% | next step ~C | folds a/b | handoffs a/b]`，在 `observe` 之后写入，函数改不到。
误差：state 里的数与下一次调用实际扣减只差输出项（|实际回复长度 − 此前平均长度| × 输出单价）；读数另差读数这一行自己的长度（不超过 64 token × 输入单价）和显示的四舍五入。

**统一接口**：本地栈与 ContextBench 用同一组函数 `decide`、`compact`、`remind`、`observe`、`handoff`；`decide` 的 `"give_up"` 只在题目串模式有效。
本地栈新增了 `remind`（固定实现返回 `None`）。ContextBench 一侧见 `docs/CONTEXTBENCH.md` §27。

**给进化者的接口说明**：`src/survival/interface_doc.py` 的 `text()`，只写机制与规则，数字从配置和价目表读入；`advice_problems()` 检查其中没有"何时该交接或压缩"一类的话。
本地栈的进化程序仍然没有写。

**"人工先验"对照组**：`configs/lh_arms/human_prior.yaml` + `configs/human_prior/advice.md`。文字由用户提供，现在是空的；空着时这一组拒绝运行。

**进化者**：角色 `evolver`（`configs/site.yaml`），自己的后端和密钥变量（`EVOLVER_BASE_URL`、`EVOLVER_API_KEY`）。密钥只在驱动进程发请求时读出，不写进环境变量，
所以任何智能体进程都继承不到。

**正对照**：`scripts/positive_control_cost.py`（38 条，不花额度）。

**这一部分还不可靠的地方**

1. 价目表里只有 API 模型（经网页转换读取，未逐行核对原页）；本地模型的测价脚本没有写。
2. 单价不同时，同一个策略函数的行为会变（例如按 `cost_left` 的比例给子智能体额度），不同价目表下的结果不能直接比。
3. 读数里的"下一步成本"让上下文多了一个随价格变化的数字，所以"单价全为 1"与"按 token 记账"的一致性是在调用和额度这一层验证的（逐次调用成本 = token 数、
   预留 = 输入 + 允许的输出），不是与旧版逐字节比对：旧版没有这一行读数。
4. 输入的缓存折扣没有计入（规则里只有输入、输出两个单价）。
