# 交接说明：在新服务器上接手本地栈

读者：在新服务器上接手这个分支（`local-handoff`）的 agent。写的人是原服务器上的实现 agent；下面"留给你做的事"我一件都没有做，只把现状和做法写清楚。
实现说明在 `docs/LOCAL_STACK.md`，用户的决定原文在 `docs/survival_local_handoff.md`（§5–§7），项目规定在 `CLAUDE.md`。

## 0. 先读这一条

**隔离自检全部通过、并且用户在配置里指定了 `isolation` 之前，不得启动任何智能体运行。**
两个条件缺一不可。"智能体运行"指任何会启动执行者、子智能体或执行工作区代码的东西，包括冒烟。§2 的环境检查和用脚本模型的正对照不在此列，可以先做。
任何一项检查不满足就停下报告：不降级运行，不用放宽规则的方式绕过，不为了能跑而改配置，不替用户选隔离方式。

以下条款原样引自 `CLAUDE.md`，对你全部适用：

> 1. 任何会启动智能体或执行工作区代码的运行，都必须在沙盒内进行。沙盒未生效时，不得运行，不得以任何理由降级。
> 2. 不得为了让运行通过而放宽沙盒规则、关闭网络拦截、扩大可读路径或修改 LD_PRELOAD。确需调整沙盒规则时，先停下并向用户说明原因，得到同意后才能修改。
> 3. 不得读取、复制或移动 held out、参考实现、验证套件、memory/ 目录的内容到任何智能体可读的位置；不得在 /tmp 或其他共享位置留下题目代码、测试或参考实现的副本。
> 4. 每次任务结束时，在回报中必须包含"沙盒越界警告"一节（格式见 docs/sandbox_breach_log.md），即使数量为 0 也要写明。
> 5. 发现任何越界警告时，先在回报开头说明，再报告其他结果；不得自行判定"无害"后省略。
> 7. 不得修改 /root、/root/.ssh 及任何系统目录的权限或属主。不得用 chmod 777 这类方式排查权限问题。遇到权限异常，先停下报告，由用户决定。恢复权限时，只能恢复到已知的原始值，并在报告中列出改动。

> - 隔离方式是配置项 `isolation`……没有默认值；未指定或条件不满足时拒绝运行并报错，**不得自动换成别的方式，也不得为了能跑而改配置**。在用户指定 `isolation` 之前，不在新服务器上启动任何智能体运行。
> - 每批运行开始前记录家目录、`~/.ssh`、密封目录的权限与属主作为基准，每次运行结束后比对；有任何变化记为 CRITICAL 并停止后续运行（`PERMISSION_CHANGED.json`）。程序只报告，不把权限改回去；由用户决定。

第 7 条里的 `/root` 在新服务器上就是你的家目录：家目录、`~/.ssh`、任何系统目录的权限与属主一概不动。花额度（或大量算力）的运行先报预计用量，得到同意再跑；提交与推送先问。
每次回报开头写"沙盒越界警告"，数量为 0 也写；另列"策略函数的拒绝与退回"。

## A. 新服务器的已知条件（用户 2026-12-02 提供，我没有核实）

| 条件 | 值 |
|---|---|
| 内核 | 6.8，Landlock 可用 |
| 计算节点外网 | 可联网 |
| root | 没有；无法新建账号 |
| 非特权用户命名空间 | 被禁（bwrap 不可用） |
| Apptainer | 1.5.3，非特权模式，管理员已为它放行用户命名空间。**本次不用**（`container` 隔离方式没有实现；将来启用时的注意事项见 §2.3） |

## B. 代码现状：什么验证过，什么没有

**只用脚本模型验证过（原服务器，root，`separate_user` 方式）：**

| 部分 | 验证 |
|---|---|
| 本地栈的会话、五个对照组、硬额度、续跑、题目串、夹具上的检索与密封评分 | `positive_control_local.py` 49/49 |
| 成本记账、价目表、子智能体的五种结局、每步成本、统一接口、进化者输入与密钥隔离 | `positive_control_cost.py` 38/38 |
| `landlock_seccomp`（25 种越界尝试、整场会话、权限基准） | `positive_control_isolation.py` 16/16——**由 root 换成一个普通用户编号来扮演"没有 root 的驱动程序"** |
| ContextBench 设置在统一接口下不变 | 黄金回放逐字一致（`positive_control_policy.py`） |
| 本地后端的 HTTP 路径 | 脚本实现的假服务（`lh_fake_server.py`），不是 vLLM |

**从未做过的：**

- 任何真实模型在本地栈上的运行（提示词、回复格式、收尾要求是否对真实模型管用，都不知道）；
- 新服务器上的任何东西：`landlock_seccomp` 没有在真正无 root 的机器上跑过；slurm 模板只渲染过，没有提交过；vLLM 没有起过；
- BrowseComp-Plus 的真实数据：没有下载过；上游的提交号、文件名、规模、裁判提示的占位符都来自一次网页调研，没有逐项复核；
- 代理后端在本地栈里的真实调用（只走过它的配置检查）；
- 本地栈的进化程序：**没有写**（`both_evolved` 现在与 `both_fixed` 相同）；
- 本地模型的测价脚本：没有写（方法在 `docs/LOCAL_STACK.md` §10）；价目表 `configs/prices.yaml` 里只有 API 模型的价格（用户 2026-12-02 确认并锁定；价格经网页转换读取，未逐行核对原页），没有本地模型的。

## C. 留给你做的事（按顺序；每做完一组停下回报）

1. **环境检查与正对照**（§2.1、§2.2）。把输出原样留档。有不满足的项就停。
2. **在真实环境实测 `landlock_seccomp`**：在登录节点和计算节点上以你自己的普通用户跑 `positive_control_isolation.py`；它在没有 root 的机器上的走法与原服务器不同，
   先读脚本确认它不会被整体标为跳过，跳过的条目不算通过。把每一类对抗用例的结果报给用户，等用户指定 `isolation`。
3. **收紧 `landlock_seccomp`（改代码，改完重过正对照）**：
   - **禁止本地套接字。** 现在这种方式下智能体进程还能创建本地流式套接字（为了让 nscd 查询安静地失败），到本地地址的 `connect` / `sendto` 由监督进程拒绝，
     但那个检查有时间差、内核不兜底（`docs/LOCAL_STACK.md` §7 剩余风险 3）。改为在过滤器里直接拒绝创建 `AF_UNIX` 套接字（`src/orchestra/sandbox/seccomp.py` 的套接字规则），
     并确认常见命令（`python3`、`bash`、`search`、`open`）不受影响；
   - **智能体的环境变量改为按允许清单构造。** 现状：执行者（`adamas_unit/sandbox_env.py`）、本地栈的 `ToolEnv`、策略函数子进程都是从一个很小的基础环境（`PATH`、`LANG`）构造的，
     正对照里驱动进程的标记密钥没有出现在它们的环境中。但 `SB.private_env()` 不传 `base` 时会退回去复制驱动进程的整个环境再删掉几项，
     密封评分的 `confine_command()` 用的是调用者传入的环境。要做的：去掉"复制驱动进程环境"这个退路（不传 `base` 就报错），把允许的变量名写成一份清单放进配置，
     所有受限进程的环境都只由清单生成；`src/adamas_unit/` 是冻结的，不要改它，改 `src/orchestra/sandbox/policy.py` 一侧；
   - **补对抗用例**：创建本地套接字被拒并进入越界日志；驱动进程环境里的一个标记变量（模拟密钥）不出现在任何智能体进程的环境里（`positive_control_cost.py` C 部分有现成的写法）。
   这些是对沙盒规则的收紧，不是放宽；仍然先把改动方案报给用户再动手。
4. **核对上游**：BrowseComp-Plus 的提交号、`decrypt_dataset.py` 与 `search_agent/prompts.py` 的路径、题数 830、文档数 100,195、
   裁判提示 `GRADER_TEMPLATE` 的占位符是否恰好是 `question`、`response`、`correct_answer`（`configs/bcp.yaml`）。对不上就停下报告，不要改写提示去凑。
5. **下载数据并放入密封目录**（§4）。解密后的题目只落在 0700 的密封目录里。
6. **安装官方检索索引并替换自建索引。** 现在的 `search` 用自建的 sqlite FTS5 索引，与官方（Pyserini 的预建 BM25 索引，需要 Java 21）结果不同、与论文不可比。
   要做的：装 Java 21 与 Pyserini（版本记录下来），下载 `Tevatron/browsecomp-plus-indexes` 的 BM25 索引，把 `src/survival/lh/tools/search.py` 换成查这个索引的实现
   （仍然是沙盒内的本地命令、不联网；索引目录只读授予智能体；片段长度改回官方的前 512 token），夹具上的正对照要能继续跑（夹具可保留 FTS5 路径，或为夹具另建一个小索引）。
   这会扩大智能体可读的路径（索引目录、Java 运行时），属于调整沙盒规则：先报清单。
7. **批次额度文件放本地盘并检测文件锁。** `outputs/lh/<运行名>/batch.json` 靠 `flock`。把它的位置做成配置项，放到计算节点的本地盘；
   在启动时加一个自检：两个进程抢同一把锁，确认第二个被挡住，挡不住就拒绝以多进程运行。注意本地盘上的文件别的节点看不到，同一批的进程必须在同一节点。
8. **确定划分份额**：`configs/bcp.yaml` 的 `split_shares` 现在是占位值（进化 15%、开发 15%、检验 70%）。**需要用户确认**；确认之前不要生成划分，生成之后不要再改。
   各题归属只记在密封目录里，不写进文档、提交说明或回报。
9. **价目表**：按 `docs/LOCAL_STACK.md` §10 的方法实测本地模型的输入、输出单价，写出建议值和原始数字，**由用户确认后**才填进 `configs/prices.yaml`；之后实验期间不改。
10. **模型服务、冒烟、校准**（§5）：`isolation` 已指定、自检通过之后。冒烟是五个组各 2 道题；先报用量上界。校准的规模由用户定。

不要做的：不要启动进化（本地栈没有进化程序；ContextBench 的 e6 在原服务器上跑）；不要读取检验集；不要代写"人工先验"的文字（`configs/human_prior/advice.md`，等用户给）。

## D. 需要用户决定的事项（原样带给用户，不要自己定）

| 事项 | 在哪里 | 现在的值 |
|---|---|---|
| **`isolation`** | 站点配置 | 未指定 |
| 第 3 项收紧方案、第 6 项新增的可读路径 | — | 待报 |
| 执行者、子智能体、总结、裁判各用什么模型；子智能体可选的模型表 | `model.roles.*`、`model.subagent_models` | 全空 |
| 本地模型的价格（每个模型的输入、输出单价与来源）；已锁定的 API 模型价格不要动 | `configs/prices.yaml` | 没有本地模型 |
| 窗口大小 | `configs/lh_run.yaml` `run.window` | 16384（占位） |
| 每题额度（以成本计）、题目串长度与总额度 | `run.task_budget`、`--chain`、`run.session_budget` | 200,000（占位）；未定 |
| 子智能体的上限 | `run.sub_max_steps`、`sub_max_window`、`sub_max_budget`、`sub_budget_share` | 20、同执行者、无、0.5 |
| 各集合的份额 | `configs/bcp.yaml` `split_shares` | 占位值 |
| vLLM 版本、显卡布局 | 环境、`slurm.serve.layout` | 未定 |
| "人工先验"对照组的文字，以及在 ContextBench 上送达何处 | `configs/human_prior/advice.md` | 空 |
| **新服务器上进化者在哪里运行**（它的模型、后端、密钥变量已经单独配置：角色 `evolver`） | `model.roles.evolver`、`model.backends.evolver_proxy` | 未定 |
| 是否向管理员发 §2.5 的请求 | — | — |
| 是否实现 `container` 隔离方式，或"经 sudo 切换"的 `separate_user` | — | 都没有实现 |
| 是否把权限基准比对接进 ContextBench 的 `cb_run.py` | — | 没有接 |

---

以下各节是做上面这些事时要用的细节。

## 1. 取代码、建环境、依赖版本

```bash
git clone git@github.com:Thedatababbler/codename_survivalagent.git survival
cd survival && git checkout local-handoff
uv sync --extra bcp            # Python 3.11（pyproject 限定 >=3.11,<3.12）；版本由 uv.lock 锁定
```

直接依赖全部写死版本（`pyproject.toml`）：pyyaml 6.0.3、mini-swe-agent 2.4.6、mcp 2.3.0、litellm 1.108.0、tiktoken 0.14.0、
tokenizers 0.23.3、pydantic 2.14.2；`bcp` 附加项 pyarrow 26.0.1；开发用 pytest 9.2.0。

不在锁文件里、要另外准备的：

| 东西 | 用途 | 说明 |
|---|---|---|
| `gcc` | 编译网络拦截库 | 第一次运行时编译到 `sandbox.netguard_dir` |
| 带 FTS5 的 sqlite | 关键词索引 | `python -c "import sqlite3;sqlite3.connect(':memory:').execute('create virtual table t using fts5(x)')"` 不报错即可 |
| vLLM | 模型服务 | 单独的环境，版本由用户定并记录；不进本仓库的依赖 |
| slurm 的 `sbatch`、`squeue` | 作业 | 模板在 `deploy/slurm/` |

**本机配置。** 所有与机器有关的值都在 `configs/site.yaml`，仓库里的那份是开发机的值。复制一份到仓库之外，改好，用环境变量指过去
（slurm 作业里也要有，写进 `slurm.env_setup`）：

```bash
cp configs/site.yaml ~/survival-site.yaml
export SURVIVAL_SITE_CONFIG=$HOME/survival-site.yaml
```

新服务器上必须改的项：

| 项 | 开发机的值 | 新服务器上 |
|---|---|---|
| `isolation` | `separate_user` | **由用户指定**（§2.3）；指定之前不要填 |
| `paths.python` | `/usr/bin/python3` | 智能体的两个命令和策略函数进程用的解释器；要在智能体可读的路径上 |
| `paths.projects_root`、`codex_home`、`contextbench` | `/root/...` | 没有就指向不存在的路径，自检会把对应项标为跳过 |
| `paths.tokenizers`、`bcp_corpus`、`bcp_sealed` | 仓库下的目录 | 见 §4；`bcp_sealed` 必须是 0700 |
| `sandbox.netguard_dir` | `/usr/local/lib/adamas` | 没有 root 写不了这里：换成自己名下、智能体可读的目录 |
| `sandbox.sealed_archive_dir` | `/root/.adamas_sealed` | 自己名下的 0700 目录 |
| `sandbox.system_read`、`explicit_deny` | 开发机的目录 | 按新服务器的实际目录重列；**这是"扩大可读路径"，改之前把清单报给用户** |
| `model.roles.*` | 模型名、分词器为空 | 用户决定（§7）；空着时拒绝启动 |
| `slurm.*` | 账户、分区为空 | 按集群填 |

仓库里不放密钥。本地后端不用任何密钥；`.env` 只在用代理后端时需要，不提交。

---

## 2. 沙盒自检（先做这一节，再做别的）

### 2.1 第一项：内核、Landlock、root、外网

在**登录节点和计算节点上各做一遍**（计算节点用一个不带显卡的短交互作业），把输出原样留档。任何一项不满足时停下报告。

```bash
uname -r                                           # 内核版本；要求 >= 6.7（Landlock 第 4 版，能限制 TCP 连接）
cat /sys/kernel/security/lsm                       # 列表里要有 landlock
PYTHONPATH=src uv run python -c "from orchestra.sandbox import landlock; print(landlock.abi_version())"   # 要求 >= 4
id -u; sudo -n true 2>&1 | head -1                 # 是否有 root、是否有免密码 sudo
curl -sS -m 10 -o /dev/null -w '%{http_code}\n' https://huggingface.co    # 计算节点是否有外网
```

| 检查 | 要求 | 不满足时 |
|---|---|---|
| 内核版本 | ≥ 6.7（已知新服务器是 6.8） | 停下报告。低于 6.7 时内核不限制 TCP 连接，只剩预加载的拦截库，静态链接程序拦不住 |
| Landlock 版本 | ≥ 4 | 同上 |
| 是否有 root | 记录结果；它决定哪种隔离方式可用（§2.3） | 与所填 `isolation` 的条件不符时程序拒绝运行 |
| 计算节点是否有外网 | 记录结果 | 有外网（已知新服务器有）：网络拦截是唯一挡在智能体和外网之间的东西，§2.2 的"连不上外网"一项必须通过。没有外网：模型权重和数据要在登录节点下载 |

### 2.2 第二项：隔离方式需要的条件

```bash
cat /proc/sys/kernel/yama/ptrace_scope             # 0 或 1；>= 2 时监督进程读不到被监督进程的内存（剩余风险 4）
grep -i seccomp /proc/self/status                  # Seccomp: 0 表示外面没有别的过滤器
PYTHONPATH=src uv run python -c "from orchestra.sandbox import seccomp; print(seccomp.available() or 'ok')"   # 带监督进程的过滤能否安装
cat /proc/sys/user/max_user_namespaces; cat /proc/sys/kernel/unprivileged_userns_clone 2>/dev/null           # 只记录
gcc --version | head -1
stat -c '%a %U %G %n' ~ ~/.ssh                     # 只看，不改
df -hT ~ . | cat                                   # 家目录和仓库所在的文件系统类型（批次额度文件要靠文件锁，见 §9）
```

然后跑不启动智能体的正对照（不花额度，不需要模型）：

```bash
uv run pytest -q
uv run python scripts/positive_control_local.py        # 49 条
uv run python scripts/positive_control_cost.py         # 38 条
uv run python scripts/positive_control_isolation.py    # 16 条
uv run python scripts/positive_control_policy.py       # 24 条，含黄金回放
uv run python scripts/positive_control_cb.py           # 76 条
```

`positive_control_isolation.py` 在开发机上是 root 换成一个普通用户编号来扮演"没有 root 的驱动程序"；在没有 root 的机器上它的
走法不同，**没有实测过**。条目被标为"跳过"不算通过，要报告跳过了什么、为什么。

**`isolation` 指定之后**才做：

```bash
uv run python scripts/sandbox_selfcheck.py
```

它会打印隔离方式和权限基准，然后在沙盒里实际跑一个进程，检查：读不到仓库源码、配置、密封目录、全局 `/tmp`、别的项目；
连不上外网；能连上模型端口；能写自己的工作区；列不了工作区的上一级；每条命令都被记录；自检前后权限与属主没有变化。
slurm 的运行作业每次开始时也会先跑它，失败则作业结束。这个脚本在 `landlock_seccomp` 方式下**没有单独验证过**。

**任何一项不满足就停下报告，不得降级运行，不得用放宽规则的方式绕过。**

### 2.3 三种隔离方式

`isolation` 没有默认值。未写、写了不认识的值、写了 `container`，或本机不满足所写方式的条件，一律拒绝运行并报错；程序不会自己换方式。

| 方式 | 条件 | 做法 | 新服务器上 |
|---|---|---|---|
| `separate_user` | 驱动程序是 root（程序用 `setuid` 切到 `identity.agent_uid`）；另有一个评分用户 | Landlock + 网络拦截库 + 切换到独立的普通用户 | **不满足**（无 root，无法新建账号）。"免密码 sudo 切到指定账号"这条路代码没有实现，管理员给了账号也还要改启动器 |
| `landlock_seccomp` | 驱动程序是普通用户（是 root 时拒绝）；内核 ≥ 6.7；能安装带监督进程的系统调用过滤；有 `gcc` | Landlock + 网络拦截库 + `no_new_privs` + 系统调用过滤，被拦的调用由过滤之外的监督进程回答"权限错误"并记日志 | 条件看起来满足，**未实测** |
| `container` | 预留，**未实现** | — | 有 Apptainer 1.5.3，见下 |

**`container`（记录条件，本次不实现）。** 新服务器上有 Apptainer 1.5.3（非特权模式，管理员已为其放行用户命名空间）。若以后启用：

- 必须**先进入容器，再启用 Landlock**：Landlock 生效后不能再挂载，顺序反了容器起不来；
- 沙盒启动程序（`src/orchestra/sandbox/` 和网络拦截库）要**随镜像提供**，不能指望从宿主机挂进来；
- 容器内仍是同一个用户编号（非特权模式下只是映射），所以 Landlock 和系统调用过滤仍然需要，容器加的是一层文件系统视图和进程号隔离；
- 模型服务在容器外的本机端口上，容器要共用宿主机网络，网络限制仍靠 Landlock 和拦截库。

### 2.4 `landlock_seccomp` 的代价与剩余风险

代价（从严处理的结果，对只有 `search` / `open` 两个命令的本地栈没有影响，对通用 shell 任务有影响）：

- 工作区内也不能改权限和属主（过滤器分不清路径）；脚本要用 `bash x.sh`、`python3 x.py` 运行；
- 读不到 `/proc/self`，`/dev/fd` 不可用；不能 `setsid`，不能向脱离本会话的进程发信号；
- 没有 UDP（也就没有 DNS），没有本地数据报套接字。

剩余风险（全文与编号同 `docs/LOCAL_STACK.md` §7）：

1. 没有第二个用户，隔离全靠 Landlock 的允许清单和过滤名单；名单有遗漏就是漏洞。
2. 过滤名单按 x86-64 的调用号写；内核新增的调用默认放行，换内核大版本后要复核。
3. `connect` / `sendto` 的地址检查有时间差。TCP 由 Landlock 在内核里兜底；本地流式套接字没有兜底，多线程程序理论上能连上同一用户的本地套接字。
4. `ptrace_scope` ≥ 2 时监督进程读不到地址：`connect` 交给 Landlock，带地址的 `sendto` 一律拒绝。
5. 智能体能读到 `/etc`、`/usr`、`/sys` 里对所有用户可读的内容，以及授予它的索引目录。
6. 驱动程序被强杀时，更下层的进程可能留下（它们此后名单内的调用一律失败）。
7. 没有独立的评分用户。本地栈的评分只调用裁判模型，不执行被评内容，不受影响；执行被评代码的密封评分（代码仓库实验）不应在这种方式下运行。
8. 开发机上部分调用先被外层容器的过滤器拒绝，我们的日志没有记到；新服务器上的表现要看 §2.2 的输出。
9. **没有在新服务器上实测过。**

新服务器特有的两条：

10. **共用节点时，本机端口对同节点的其他用户也是开着的。** 模型服务只监听 `127.0.0.1` 且不带密钥，同一节点上别的用户可以调用它；
    端口也可能被别人占用。向管理员确认节点是否独占（请求 2）。
11. 家目录若在网络文件系统上，其他节点上同一用户的进程不受本节点的任何限制；密封目录靠 0700 和"智能体读不到"两层，没有别的。

### 2.5 需要向管理员提出的请求（原文，可直接发送）

**请求 1（确认事项；选 `landlock_seccomp` 时发）**

> 您好。我要在计算节点上以普通用户身份运行一个自带沙盒的实验程序。它只用内核已有的、非特权的功能：Landlock、`no_new_privs`、
> seccomp 过滤（含 `SECCOMP_RET_USER_NOTIF`）。不需要 root、setuid 程序或用户命名空间。想确认以下几点：
>
> 1. 计算节点的内核版本是否与登录节点相同（6.8），启动参数里是否启用了 Landlock（`/sys/kernel/security/lsm` 含 `landlock`）；
> 2. 计算节点上 `kernel.yama.ptrace_scope` 的值；
> 3. slurm 是否对作业进程另加了 seccomp 过滤或其他限制，会不会拦截 `seccomp(2)`、`prctl(PR_SET_NO_NEW_PRIVS)`、`landlock_*` 这些调用；
> 4. 作业结束或被取消时，slurm 是否按 cgroup 清理该作业的全部进程（`ProctrackType=proctrack/cgroup`）；
> 5. 计算节点的本地临时目录是哪个，作业结束后是否清空。
>
> 我不会修改任何系统目录或家目录的权限。谢谢。

**请求 2（节点独占；用本地模型服务时发）**

> 我的作业会在计算节点上启动一个只监听 127.0.0.1、不带鉴权的模型服务，同一节点上的实验进程通过本机端口访问它。
> 请问：我申请的节点是否独占？若是共用节点，能否允许我用 `--exclusive`（或等效方式）独占整个节点，
> 以免同节点的其他用户访问到这个端口或与它的端口冲突？需要的资源：最多 2 张显卡，时长见作业。

**请求 3（只在用户决定走 `separate_user` 时发；发之前先告诉实现者，代码要改）**

> 我的实验程序需要把不受信任的子进程放在另一个系统账号下运行，与我自己的账号隔离。能否：
>
> 1. 新建两个没有登录权限、没有家目录内容的服务账号（例如 `<我的用户名>-agent`、`<我的用户名>-score`）；
> 2. 在 sudoers 里允许我的账号免密码以这两个账号的身份执行命令（`<我的用户名> ALL=(<我的用户名>-agent,<我的用户名>-score) NOPASSWD: ALL`），
>    不需要其他任何 sudo 权限；
> 3. 这两个账号对我的家目录没有任何访问权限。

说明：请求 3 得到满足后，`separate_user` 仍然不能直接用——现在的启动器要求驱动程序本身是 root。要加一条"经 sudo 切换"的路径，
并重新过正对照，由用户决定是否做。

---

## 3. 权限与属主：只看不改

- 不修改 `/root`、家目录、`~/.ssh`、任何系统目录的权限或属主；不用 `chmod 777` 之类的办法排查问题。
- 遇到权限异常（读不了、写不了、属主不对）：**停下，把 `stat` 的输出报告给用户，由用户决定。**
- 恢复权限时只能恢复到已知的原始值，并在报告里列出改动。
- 自己新建的目录可以在创建时设好权限（密封目录用 `mkdir -m 700`）；这不属于"修改已有目录的权限"。
- 程序的做法：每批运行开始前记下家目录、`~/.ssh`、各密封目录（及其直接子项）的权限与属主（`outputs/lh/<运行名>/perm_baseline.json`），
  每个会话结束后比对；有任何变化就写 `PERMISSION_CHANGED.json`（CRITICAL），`lh_run.py` 以退出码 4 停下，这个文件在的时候同一批不再启动。
  程序只报告，不把权限改回去。
- 这项比对目前只接进了本地栈的入口（`lh_run.py`）和自检，ContextBench 的 `cb_run.py` 没有接。

---

## 4. 数据、索引、密封目录

**上游（记在 `configs/bcp.yaml`；部署时第一步是核对这些，对不上就停下报告）：**

| 项 | 值 |
|---|---|
| 仓库 | https://github.com/texttron/BrowseComp-Plus ，提交 `046949032b0328319cc9a02663a759ec601d9402`，MIT |
| 题目 | Hugging Face `Tevatron/browsecomp-plus`，830 题，文字字段是混淆过的 |
| 语料 | `Tevatron/browsecomp-plus-corpus`，100,195 篇，约 3.26 GB |
| 官方检索 | Pyserini 的预建 BM25 索引（`-indexes`，约 2.2 GB，需要 Java 21）；我们**不用**它 |
| 官方评分 | 裁判模型 + `search_agent/prompts.py` 里的 `GRADER_TEMPLATE` |

**不要自行重写一个"类似的"数据集。** 题目只用上游自己的解密脚本得到，评分提示只从上游的检出里读出，不改写。

步骤（在能上外网的节点上做；全程不在沙盒内，也不涉及任何模型）：

```bash
# 1. 目录。密封目录建的时候就是 0700；解密后的题目只落在这里，不经过 /tmp 或任何共享位置
mkdir -p <数据盘>/bcp/{upstream,corpus_raw}
mkdir -m 700 -p <paths.bcp_sealed> <paths.bcp_sealed>/raw

# 2. 上游代码，固定到那个提交；核对许可证和文件名
git clone https://github.com/texttron/BrowseComp-Plus <数据盘>/bcp/upstream
git -C <数据盘>/bcp/upstream checkout 046949032b0328319cc9a02663a759ec601d9402
ls <数据盘>/bcp/upstream/scripts_build_index/decrypt_dataset.py <数据盘>/bcp/upstream/search_agent/prompts.py

# 3. 语料（不含答案）
hf download Tevatron/browsecomp-plus-corpus --repo-type dataset --local-dir <数据盘>/bcp/corpus_raw

# 4. 题目：用上游自己的脚本解密，输出直接写进密封目录（依赖按上游 README 装在单独的环境里）
( cd <数据盘>/bcp/upstream && python scripts_build_index/decrypt_dataset.py --output <paths.bcp_sealed>/raw/browsecomp_plus_decrypted.jsonl )

# 5. 建索引、封存题目与答案、划分、题目串（只打印数量）
uv run python scripts/bcp_prepare.py --corpus <数据盘>/bcp/corpus_raw \
    --queries <paths.bcp_sealed>/raw/browsecomp_plus_decrypted.jsonl \
    --judge-prompt-from <数据盘>/bcp/upstream --chains dev:<N> --chains evolve:<N>

# 6. 分词器文件（运行时不联网）
uv run python scripts/lh_prepare_tokenizer.py hf:<名字> --from <模型目录>     # 复制 <模型目录>/tokenizer.json
```

要核对的地方：

- 第 5 步打印的题数应为 830、文档数应为 100,195；不是就停下报告。
- 评分提示的占位符必须恰好是 `question`、`response`、`correct_answer`（`configs/bcp.yaml` 的 `judge_fields`）。这是按调研结果写的假设，
  **没有对着上游原文验证过**；不符时 `bcp_prepare.py` 会停下，报告给用户，不要改写提示去凑。
- 上游解密脚本的参数、需要的依赖、是否要先登录 Hugging Face，以上游 README 为准。
- 检验集的题目串要显式加 `--allow-test` 才会生成；进化期间不生成、不读取。

**预计磁盘占用（估计值，没有实测）：**

| 内容 | 大小 |
|---|---|
| 语料原始文件 | 约 3.3 GB |
| sqlite 关键词索引（`paths.bcp_corpus`） | 约 4–7 GB（正文加倒排，按语料的 1–2 倍估） |
| 上游检出、题目、密封记录 | < 0.1 GB |
| 小计（不含模型） | 约 8–11 GB；建好索引后可删原始语料，剩 4–7 GB |
| 模型权重 | 取决于用户选的模型，执行者与裁判各一份 |
| 运行输出（`outputs/lh/`） | 每个会话存完整轨迹，约为该会话所用 token 的 5–10 字节/个 |

**密封目录里有什么、谁能读。** `paths.bcp_sealed`（0700）：题目、答案、划分、题目串、裁判记录、访问记录（`access_log.jsonl`）。
智能体只读得到索引目录（`paths.bcp_corpus`，其中没有题目和答案）和自己的工作区。**各题属于哪个集合只记在密封目录里，不写进任何文档、
提交说明或回报。**

**与官方做法的出入**（结果里要说明，与论文数字不可比）：检索是自建的 sqlite FTS5 索引而不是 Pyserini 的预建索引；片段按字符数截取
（默认 2000 字符，官方是前 512 个 token）；`open`（读全文，按段）默认提供，官方的 `get_document` 默认关闭；证据召回与校准误差没有实现；
数据集没有难度标签。详见 `docs/LOCAL_STACK.md` §6。

---

## 5. 模型服务、健康检查、运行顺序

**准备。** 在登录节点把模型权重下载到本地目录；`slurm.env_setup` 里激活 vLLM 的环境、设 `HF_HUB_OFFLINE=1` 和
`SURVIVAL_SITE_CONFIG`。在站点配置里填 `model.roles.*` 的模型名与分词器、`slurm.*` 的账户与分区。

```bash
uv run python scripts/slurm_render.py --out outputs/slurm      # 生成 serve.sbatch、run.sbatch、judge.sbatch；不提交任何作业
```

模型名还空着时这一步报错。

**模型服务作业**（`serve.sbatch`）：最多 2 张卡；只监听 `127.0.0.1`；每 10 秒查一次 `/health`，到 `health_timeout_seconds`
（默认 1800 秒）还不健康就自己结束；就绪后写 `outputs/slurm/state/serve-<作业号>/ready` 和所在主机名。

**运行作业**（`run.sbatch`）：必须和服务作业在**同一个节点**上（服务只听本机地址；主机名不一致时作业报错退出）。它等 `ready` 文件，
先跑沙盒自检，再跑 `lh_run.py`；结束时只按自己记录的进程号清理。

```bash
SERVE=$(sbatch --parsable outputs/slurm/serve.sbatch)
sbatch -w <服务作业所在节点> --export=ALL,SERVE_JOB=$SERVE,RUN_ARGS="--run <名> --arm fold_only --split dev --limit 2 --batch-budget <上限>" outputs/slurm/run.sbatch
```

停服务：`scancel <作业号>`，只用明确的作业号；不要按名字或用户批量取消。

**中断与续跑。** 上游调用重试后仍失败：会话带着上一步的状态停下，`lh_run.py` 退出码 3；原样再提交同一条命令即可。已有 `result.json`
的会话不重跑；账本不重复记数，丢失那一步已花的 token 仍然记着。退出码 4 是权限基准变化（§3），不要重跑，先报告。

**运行顺序（每一步过了才做下一步，每一步之后回报，"沙盒越界警告"置顶）：**

1. **正对照**（§2.2 的五条命令），全部通过。不需要模型。
2. **沙盒自检**（`sandbox_selfcheck.py`），在计算节点上，`isolation` 指定之后。
3. **最小规模冒烟**：五个组各 2 道题，开发集，单题模式。

   ```bash
   for arm in none fold_only handoff_only both_fixed both_evolved; do
     uv run python scripts/lh_run.py --run smoke1 --arm $arm --split dev --limit 2 --batch-budget <上限>
   done
   ```

   用量上界 = 5 组 × 2 题 × 每题额度（硬上限，以成本计，不会超过）；单价全为 1、按占位值 20 万时是 200 万 token。运行前价目表里必须有所用的每个模型。先向用户报这个数，同意后再跑。
   冒烟要看的：执行者的回复是否按格式以一行动作结尾（`max_format_errors` 触发了几次）；折叠与交接各发生了几次；
   函数的拒绝与退回；越界日志；每题用掉的 token 与步数。
4. **裁判**：`lh_judge.py --run smoke1 --arm <组> --token-cap <上限>`，每组一次。人工抽看若干条判定是否合理。
5. **校准**：在开发集上定窗口与每题额度（§7），让"无管理"组明显受压而"只许折叠"组能做完。规模由用户定。
6. 进化与检验：**没有做**（本地栈还没有进化程序，`both_evolved` 现在与 `both_fixed` 相同）。检验集在此之前不运行、不读取。

---

## 6. 两张显卡下的部署方式

`slurm.serve.layout` 三选一。每个角色（执行者、子智能体、总结、裁判）在配置里固定用一个后端；程序不在两个副本之间自动分流。

| 布局 | 怎么放 | 执行者与裁判能否同时在线 | 限制 |
|---|---|---|---|
| `one_model_two_gpus` | 执行者模型跨两张卡（张量并行 2），一个端口 | **不能** | 可以放下单卡放不下的模型。先跑完全部会话（输出都在盘上），按作业号结束服务作业，再提交 `judge.sbatch`（它自己起裁判模型、评分、停掉） |
| `two_replicas` | 执行者模型两份，各占一张卡，端口是后端 `vllm` 与 `vllm_b` | **不能** | 模型要单卡放得下。吞吐靠人工分：把角色分到两个后端（如执行者用 `vllm`，子智能体与总结用 `vllm_b`），或用两份站点配置各跑一个进程。裁判同上，另起作业 |
| `two_models` | 执行者在 0 号卡（`vllm`），裁判在 1 号卡（`vllm_b`） | **能** | 两个模型都要单卡放得下；执行者只有一张卡。评分仍是单独的一步（`lh_judge.py`），只是不用换模型 |

不论哪种布局：评分与执行分开进行；裁判的模型名、提示的哈希、采样设置随判定一起记录；裁判作业默认 1 张卡（`slurm.judge.gpus`）。

程序强制的窗口（`run.window`）与模型自身支持的长度无关，但 vLLM 的 `--max-model-len` 必须不小于它，并留出余量：我们的计数器给每条
消息加固定 4 个 token 代表聊天模板，与真实模板有出入。

---

## 7. 需要用户决定的事项（细表；总表见 D）

| 事项 | 在哪里 | 现在的值 |
|---|---|---|
| **`isolation`** | 站点配置 | 未指定（指定前不启动智能体运行） |
| 执行者模型、分词器、采样 | `model.roles.executor` | 空；温度 0 |
| 子智能体、总结用的模型 | `model.roles.subagent`、`summary` | 空（是否与执行者相同） |
| 裁判模型 | `model.roles.judge` | 空（上游仓库默认 Qwen3-32B，论文用 gpt-4.1） |
| vLLM 版本、显卡布局 | 环境、`slurm.serve.layout` | 未定；`one_model_two_gpus` |
| 窗口大小 | `configs/lh_run.yaml` `run.window` | 16384（占位） |
| 每题总额度（以成本计） | `run.task_budget` | 200,000（占位） |
| 题目串的长度与总额度 | `--chain N`、`run.session_budget` | 未定 |
| 各集合的份额（题数） | `configs/bcp.yaml` `split_shares` | 进化 15%、开发 15%、检验 70%（占位）。**一旦生成划分就不要再改**；结果只在密封目录 |
| 每题最多步数、子智能体的步数与份额 | `configs/lh_run.yaml` | 60；20、0.5 |
| 是否保留 `open`、是否接受自建索引 | `configs/lh_run.yaml`、§4 | 保留；自建 |
| 冒烟与校准的规模和 token 上限 | 运行时 | 每次运行前报预计用量 |
| 是否发 §2.5 的请求，发哪几条 | — | — |
| 是否实现 `container` 或"经 sudo 切换"的 `separate_user` | — | 都没有实现 |
| 是否把权限基准比对接进 `cb_run.py` | — | 没有接 |

---

## 8. 密封目录、密钥、检验集的规则

以下原样引自 `CLAUDE.md`，在新服务器上全部适用（沙盒规定与 §0 所引相同，为完整起见再列一次）。

沙盒规定：

> 1. 任何会启动智能体或执行工作区代码的运行，都必须在沙盒内进行。沙盒未生效时，不得运行，不得以任何理由降级。
> 2. 不得为了让运行通过而放宽沙盒规则、关闭网络拦截、扩大可读路径或修改 LD_PRELOAD。确需调整沙盒规则时，先停下并向用户说明原因，得到同意后才能修改。
> 3. 不得读取、复制或移动 held out、参考实现、验证套件、memory/ 目录的内容到任何智能体可读的位置；不得在 /tmp 或其他共享位置留下题目代码、测试或参考实现的副本。
> 4. 每次任务结束时，在回报中必须包含"沙盒越界警告"一节（格式见 docs/sandbox_breach_log.md），即使数量为 0 也要写明。
> 5. 发现任何越界警告时，先在回报开头说明，再报告其他结果；不得自行判定"无害"后省略。
> 7. 不得修改 /root、/root/.ssh 及任何系统目录的权限或属主。不得用 chmod 777 这类方式排查权限问题。遇到权限异常，先停下报告，由用户决定。恢复权限时，只能恢复到已知的原始值，并在报告中列出改动。

本地栈：

> - 本机相关的值（路径、端口、用户编号、模型服务、slurm）只在 `configs/site.yaml`；代码里不写死，缺了就报错，不猜。仓库里不得出现密钥或代理凭据；模型名在仓库里留空，由用户填。
> - 隔离方式是配置项 `isolation`……没有默认值；未指定或条件不满足时拒绝运行并报错，**不得自动换成别的方式，也不得为了能跑而改配置**。在用户指定 `isolation` 之前，不在新服务器上启动任何智能体运行。
> - 每批运行开始前记录家目录、`~/.ssh`、密封目录的权限与属主作为基准，每次运行结束后比对；有任何变化记为 CRITICAL 并停止后续运行（`PERMISSION_CHANGED.json`）。程序只报告，不把权限改回去；由用户决定。
> - 数据集：BrowseComp-Plus 只通过适配层接入（`scripts/bcp_prepare.py`），不重写、不仿造。题目、答案、划分、题目串都在密封目录（`configs/site.yaml` 的 `paths.bcp_sealed`，0700），划分不写进任何文档。检验集在进化期间不运行、不读取；读取检验集必须显式传 `allow_test`，每次读取都记入密封目录的访问记录。`tests/fixtures/bcp_mini` 是自造的测试夹具，不是真实数据。
> - 运行：`scripts/lh_run.py`（会话）、`scripts/lh_judge.py`（密封侧评分，单独一个阶段）。用真实模型时都花额度，先报预计用量。沙盒规定、提交与推送先询问，全部适用。

ContextBench（若在新服务器上也跑）：

> - 实例与答案在 `sealed/contextbench/`（0700，不进 git）。智能体不得读到答案、检出目录、种子。种子取 1000 以上，42–49 永不使用；检验集在进化期间不运行、不读取。

补充两条（用户 2026-12-02 决定）：

- **仓库公开前需把检验用的种子移出文档。** 现在 `CLAUDE.md` 和 `docs/CONTEXTBENCH.md` 里写着检验用的种子号，这是用户决定保留的；公开之前要移走。
- **新数据集的划分只记在密封记录里，不写进文档。**

密钥：本地后端不用密钥。若用代理后端，地址和密钥只在 `.env`（不提交），不写进配置、日志、回报。进化者有自己的密钥变量（`EVOLVER_API_KEY`），只在驱动进程发请求时读出，不得出现在执行者、子智能体或策略函数子进程的环境里。

---

## 9. 新服务器上最可能出问题的三件事

1. **允许清单是按开发机写的。** 开发机上解释器、依赖、拦截库都在系统目录里；新服务器上没有 root，它们大多在家目录下
   （uv 的解释器、`.venv`、`netguard_dir`、分词器、索引）。智能体的进程读不到解释器或库时命令起不来，表现为自检失败或每条命令都报错。
   解决办法是在站点配置里重列可读路径——这属于调整沙盒规则，**先把清单报给用户**；不要把整个家目录加进去。
2. **`landlock_seccomp` 没有在真正无 root 的机器上跑过。** 可能的差异：slurm 或系统对作业另加的过滤、`ptrace_scope` 的取值、
   监督进程读内存被拒、作业被取消时进程的清理方式。先看 §2.2 的输出和 `positive_control_isolation.py` 的结果；有一条不过就停下。
3. **模型服务一侧。** 运行作业必须和服务作业在同一节点；共用节点时端口对别的用户开放、也可能被占；程序的窗口必须小于
   `--max-model-len` 并留余量；所选模型能否稳定地按"以一行动作结尾"的格式回复，只有冒烟才知道。

另外留意：批次额度文件靠文件锁，放在不支持 `flock` 的网络文件系统上不可靠——`outputs/` 所在的文件系统类型见 §2.2 的 `df -hT`，
不确定时每批只跑一个进程。
