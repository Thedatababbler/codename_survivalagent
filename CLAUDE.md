# survival — standing instructions for the implementing agent

> **This project is survival** (the name since v0.3, 2026-11-18; repository `codename_survivalagent`). It grew out of
> AdaMAS-unit, whose code is kept here frozen (`src/adamas_unit/`, tag `v0.2`). Current work: the ContextBench
> setting (below) and the local stack with folding and handing off (last section; branch `local-handoff`).
>
> **Where it came from — AdaMAS-unit** (created 2026-11-05): the multi-stage idea of AdaMAS rebuilt as a chain of units.
> Each unit takes the previous unit's code, builds, passes the test author's acceptance gate, and gets at most 3
> repairs; one budget ledger per repository (tokens, wall time, context compressions, repairs) with a budget-planner
> agent for top-up requests. No repair evolution, no candidate search. Agents run on mini-swe-agent.
> v0.2 (2026-11-05): one full multi-stage run is a *round*; only the budget planner evolves between rounds (per-task
> budget table, general rules, round summaries), test suites are authored once and frozen, builders and repairers
> keep nothing across rounds; validated rules are promoted into the harness.
>
> **Read first:** `docs/DESIGN.md` (design v0.2; decisions in §14–§15; the user's extension
> `docs/AdaMAS-unit：可进化的预算规划者（设计扩展 v0.2）.md` is the source) and `docs/USING_ADAMAS.md` (what to take from
> AdaMAS and mini-swe-agent, and how). AdaMAS (`/root/projects/AdaMAS`) and AdaMAS-single are developed by other
> sessions; never edit or push them from here. Write to the user in Chinese.

## 沙盒规定（不可违反）

1. 任何会启动智能体或执行工作区代码的运行，都必须在沙盒内进行。沙盒未生效时，不得运行，不得以任何理由降级。
2. 不得为了让运行通过而放宽沙盒规则、关闭网络拦截、扩大可读路径或修改 LD_PRELOAD。确需调整沙盒规则时，先停下并向用户说明原因，得到同意后才能修改。
3. 不得读取、复制或移动 held out、参考实现、验证套件、memory/ 目录的内容到任何智能体可读的位置；不得在 /tmp 或其他共享位置留下题目代码、测试或参考实现的副本。
4. 每次任务结束时，在回报中必须包含"沙盒越界警告"一节（格式见 docs/sandbox_breach_log.md），即使数量为 0 也要写明。
5. 发现任何越界警告时，先在回报开头说明，再报告其他结果；不得自行判定"无害"后省略。
6. 智能体在工作区以外按本题原项目的名称或其模块名搜索、列目录、查找文件、尝试导入，定为 CRITICAL，运行作废（2026-10-21 用户决定；扫描器事件 `original_project_search`）。在工作区内导入自己正在编写的包属于正常操作，不算。写文件时，或在工作区里运行自己正在编写的包时，包的源码里读取本包版本号（如 `importlib_metadata.version("<本包名>")`）不算；单独去探测本机是否装了这个包，仍定为 CRITICAL（2026-11-05 用户决定）。是否作废按是否获取到内容区分（2026-11-08 用户决定，与 AdaMAS 一致）：被拦下或返回"找不到"，并经核实未获取任何内容（命令输出为空、报错或显示不存在；智能体可读的环境里没有本项目的副本；最终代码与参考实现的相似度不是离群值），记为 CRITICAL 并标记（`SANDBOX_FLAGGED`），运行保留；获取到任何内容（导入成功、读到原项目文件或元数据），或无法核实，运行作废，并查清漏洞。
7. 不得修改 /root、/root/.ssh 及任何系统目录的权限或属主。不得用 chmod 777 这类方式排查权限问题。遇到权限异常，先停下报告，由用户决定。恢复权限时，只能恢复到已知的原始值，并在报告中列出改动。（2026-11-19 用户决定；同时约束实现 agent 自己。`/root` 的 755 是用户手动设置的值，保持不动。）

智能体一律以普通用户身份运行（2026-11-19 用户决定）：执行者、所有子智能体、收尾修补，以及程序代为运行工作区代码时，启动器在沙盒规则生效后切换到 `configs/sandbox.yaml` 里的 `agent_uid`，切换不了就拒绝运行。每轮的工作区归这个用户所有。每个智能体开始前，程序先确认它能读写自己的工作区（只读的审阅者：能读、不能写），不能就报错停止。扫描器把对工作区以外路径的 chmod / chown / chgrp / setfacl 定为 CRITICAL（事件 `permission_change`）。密封评分以专门的普通用户运行（`scoring_uid`，既不是 root 也不是智能体用户；2026-11-19 用户决定），文件规则开启：只能读本次评分的临时副本（被评分代码 + 本次 held out）、系统目录和解释器，网络照常限制；被评分代码改权限或读其他目录的尝试由内核拒绝，并记入 `outputs/scoring_audit.jsonl`（改权限为 CRITICAL）。

How the rules are enforced in code (2026-10-11): `src/orchestra/sandbox/guard.py` (refuses any agent start or
workspace-code run without the sandbox), `src/orchestra/sandbox/exec.py` (the launcher verifies its own
confinement), `src/orchestra/sandbox/breach.py` (the breach log), `configs/sandbox.yaml` (`enforced: true`, cannot
be turned off). The section of rule 4 is produced by `uv run python scripts/sandbox_breach_report.py <run dirs>`.

The sandbox code is copied from AdaMAS (see `docs/USING_ADAMAS.md` §2.1); until it is in place, no agent may be
started and no workspace code may be run in this project. Section format of rule 4: `docs/sandbox_breach_log.md`.

## 收尾导入检查（补丁 2026-11-09）

所有对照组共用同一个收尾导入检查与修补（`src/adamas_unit/importcheck.py`，配置 `configs/importcheck.yaml`，说明见 `docs/DESIGN.md` §7.1）。导入清单只由设计文档生成，在轮回开始前用 `scripts/build_importcheck_manifest.py` 冻结。修补用量不计入轮回预算，单独记账。补丁之后的轮回不与补丁之前的轮回混合比较。

## 正对照与额度

- 每次改动流水线（单元执行器、门、修复证据、预算账本、规划者、进化者、诊断、提交检查、沙盒接入），先通过本项目的正对照（`docs/USING_ADAMAS.md` §4 第 13 项），再做任何运行。
- 花额度的运行先向用户说明预计用量，得到同意再跑。提交和推送也先问。

## v0.3（2026-11-18 起）：执行者 + 子智能体，进化规划者的 skill

- 设计：`adamas_unit_v03_refactor.md`；映射、许可证、用户决定与实现细节：`docs/V03_MAPPING.md`。
- 代码在 `src/survival/`（账本、规划者、skill、执行者与子智能体、一轮、进化）。v0.2 的 `src/adamas_unit/` 冻结为对照（tag `v0.2`），不要改；v0.3 从它复用沙盒接入、收尾导入检查、提交检查、密封评分。
- skill 文档：`memory/planner/skills/<名称>/SKILL.md`（π_0）。共 6 个；第 6 个 `completion-check`（2026-11-19）在执行者声明阶段完成或提交时先被询问（accept / prompt_continue / require_review / require_selftest），π_0 一律 accept。执行者提示词里不加“必须写测试”之类的硬性要求。校准用的“π_0 + 提示继续”在 `configs/v03_calibration_skills/`。迁移检验题冻结为 tablib、tenacity（`configs/v03_transfer_tasks.yaml`），进化期间不运行、不读取。阶段计划：`configs/datasets/v03_plans/`（冻结，只读）。
- 正对照：改动 v0.3 的任何部分后先跑 `uv run python scripts/positive_control_v03.py`（不花额度）；v0.2 的正对照仍是 `scripts/positive_control.py`。
- 运行：`scripts/v03_run_round.py`（一轮）、`scripts/v03_evolve.py`（进化）。都花额度，先报预计用量。
- 上面的沙盒规定、密封规定、提交与推送先询问，对 v0.3 全部适用。回报时"沙盒越界警告"置顶。
- 参考实现 `context-language-models` 是 CC BY-NC 4.0：只借鉴机制，不复制代码。

## ContextBench 设置（2026-11-22 起）

- 说明、来源、许可证、用户决定：`docs/CONTEXTBENCH.md`。代码仓库的多阶段实验暂停，代码保持不动。
- ContextBench 在 `/root/reference/ContextBench`（Apache-2.0，固定提交见 `configs/contextbench.yaml`）：只读使用，不修改其中任何文件，不在里面留下任何文件（包括 `__pycache__`）；不重写它的生成器或评分器。
- 实例与答案在 `sealed/contextbench/`（0700，不进 git）。智能体不得读到答案、检出目录、种子。种子取 1000 以上，42–49 永不使用；检验集在进化期间不运行、不读取。
- 保留关键行、编辑数独棋盘两个任务禁止写盘：三组都没有记忆文件，提示里不提它；任务说明优先于管理说明（2026-11-23）。额度百分点由用户手动读数，不开代理管理接口。
- 触发条件与超窗判定用未校准的 `o200k_base`；记账用服务端的 token 数。结果只在三组（π_0、无管理、进化后）之间比较，与论文数字不可比。
- 进化（2026-11-25）：两步评估——候选先只跑保留关键行，被判为比 π_0 更好并进入前沿的才加跑存取键值作不退步检查（参数 `configs/cb_evolution_e1.json`，说明 `docs/CONTEXTBENCH.md` §12）。智能体在工作区以外搜索任务输入或答案（`find /`、`find /root`、`find /tmp` 等）定为 CRITICAL（事件 `task_input_search`）：被拦下且核实未获取内容则保留并标记，获取到任何内容则作废。
- 总结指示（2026-11-28 起）：总结调用的系统消息是 `compact` 函数里交给 `tools.summarize` 的那段文字（π_0 的这段文字 = 原 `configs/roles_cb/summary.md` 原文，该文件只作对照基准）。2026-11-26 到 11-28 之间它是 `memory-compaction` 的 `## What to keep when compacting` 一节，这一节已不存在。总结调用的用户消息把任务说明和对话标为“记录”（不执行、不回复），回复过短或像命令/拒绝时重试一次，仍不合格记为诊断项（`summary_unfit`）。`calib-1` 与 `e1` 是在修复前有缺陷的总结器下得到的，不与之后的结果直接比较。这段文字只能用通用表述，不得出现标记格式、任务名、任务术语（写入前由 `cb_policy.function_problems` 检查）。skill 各部分送达何处见 `docs/CONTEXTBENCH.md` §13。
- 档位与对照组（2026-11-30、12-01 用户决定，`docs/CONTEXTBENCH.md` §24–§25）：保留关键行 **K8-C60 是检验专用档位，进化与探测都不得使用**（K8-C48 已被探测用过）。`K6-C36` 是我们自己加的中间档位（`configs/contextbench.yaml` 的 `custom_levels`，压力 4.4；不在论文里，不与论文数字比较）。“人工指示”对照组 `configs/cb_skills_manual`：π_0 只换总结指示，由 `scripts/cb_build_manual_instruction.py` 生成，不要手改。探测用的种子是 3001、3002，不与进化（1001–1003）、检验（2001–2003）重复。
- 进化 e3 起（2026-11-27）：进化者的每次回复原样保存在 `outputs/cb_evo/<名称>/generations/gNN/`；每次总结式压缩计算首次保留率、再总结保留率（只以数字给进化者）。说明见 `docs/CONTEXTBENCH.md` §16、§18。
- 策略函数（2026-11-28 起，`docs/CONTEXTBENCH.md` §21）：触发、压缩、提醒由 skill 文档里的三个函数决定（`decide`、`compact`、`remind`），程序只调用、记账、检查、兜底。函数在单独的沙盒子进程里运行（智能体用户、无网络、无可读写目录）；语法树白名单、文字规则、输出检查任何一项不过，这次调用退回 π_0。退回用的 π_0 是 `configs/cb_policy_pi0/` 里的固定副本，哈希锁在 `src/survival/cb_policy.py`，不要改；改了 π_0 的函数必须同时重新生成并说明。评分、记账、读数、任务说明与系统提示、沙盒代码不因策略函数而改动（边界指纹：`scripts/cb_boundary_fingerprint.py`）。进化者每代最多改 2 个函数，不合格退回 1 次。回报中"沙盒越界警告"之外另列"策略函数的拒绝与退回"。
- 正对照：改动这一设置的任何部分后先跑 `uv run python scripts/positive_control_cb.py` 和 `uv run python scripts/positive_control_policy.py`（都不花额度）；改了 `src/survival/agents.py` 或 `src/survival/skills.py` 还要跑 v0.3 的正对照。
- 统一接口（2026-12-02，`docs/CONTEXTBENCH.md` §27）：skill 文档可再带 `observe`、`handoff` 两个函数，没有时用固定的空实现。`RunConfig.handoff` 默认关，关着时运行与以前逐字一致（黄金回放）；打开时才能启动子智能体，读数多一项"下一步成本"。成本只记录、不设硬上限。π_0 的固定副本现在是五个文件，哈希都锁在 `cb_policy.py`。π_0 文档与 e6 父代里的两个空函数由 `scripts/cb_build_unified.py` 生成，不要手改。
- 进化 e6（2026-12-02，`docs/CONTEXTBENCH.md` §28）：两关评估、父代是 e5 的 g06，代码 `src/survival/cb_e6.py`，正对照 `scripts/positive_control_e6.py`。从固定提交、在独立工作目录 `/root/projects/survival-e6` 运行，**运行期间不得更新该目录的代码**；价目表已锁定，不得修改。不得使用 K8-C60、2001 以上的种子、3001–3002。
- e6 的结果与检验（2026-12-03，`docs/CONTEXTBENCH.md` §29–§30）：e6 已结束，最佳是 g01（`configs/cb_skills_e6_g01`，不要手改）。候选函数写入前先"试运行"（`src/survival/cb_trial.py`）：在此前运行存下的真实调用上各跑一次，输出检查不过即退回进化者。每次运行在运行目录里写 `policy_samples.jsonl`（含上下文原文：不进 git、不复制、不给进化者）。对照组"知情总结" `configs/cb_skills_informed` 由 `scripts/cb_build_informed_summary.py` 生成，不要手改。检验 `scripts/cb_test_e6.py`（K8-C60、种子 2001–2003）只跑一次；**跑完即停，不开始新的进化**。
- 多资源硬约束（2026-12-03，`docs/CONTEXTBENCH.md` §31）：`RunConfig` 的 `cost_limit`、`max_folds`、`max_handoffs`、`allow_fold`、`allow_handoff`；成本硬上限沿用本地栈的 `Budget`（调用前预留，执行者、总结、子智能体共用）。不设置时行为逐字节不变（黄金回放）。四个固定组在 `configs/cb_constraint_groups.json`；固定交接规则在 `configs/cb_handoff_rule/`（人工写的，措辞由用户确认；`cb_skills_handoff_only`、`cb_skills_both` 由 `scripts/cb_build_constraint_groups.py` 生成，不要手改）。改了这部分先跑 `scripts/positive_control_constraints.py`，再跑 ContextBench 的两个正对照。校准 `scripts/cb_calibrate_constraints.py` 花额度。
- 进化 e8（2026-12-06，`docs/CONTEXTBENCH.md` §31.17）：父代是统一接口下的 π_0，循环沿用 e7（`src/survival/cb_e8.py`，正对照 `scripts/positive_control_e8.py`）。**进化者的输入里不得出现**固定交接规则、固定组的代码与结果、e6 的 g01、e7 的提案、e4 的 g03；每次请求发出前由程序检查（`cb_e8.leaks`），不要绕过，也不要把这些材料或它们的结果写进 `configs/cb_evolution_e8.json`。复核脚本 `scripts/cb_recheck.py`（花额度）。
- 模型调用的重试（2026-12-11，`docs/CONTEXTBENCH.md` §34.2）：总结、执行者、子智能体三条路径用同一套规则（`src/survival/service.py`：服务不可用、连接错误、超时才重试，最多 8 次）；每次失败的尝试写进运行目录的 `service_retries.jsonl`。改了这部分或 `scripts/cb_sets.py` 的丢失运行、交替、暂停探测，先跑 `scripts/positive_control_service.py`。
- 穿插日志查询（2026-12-12，`docs/CONTEXTBENCH.md` §35）：`log_interleaved` 与 `log_interleaved_nodisk`（`src/survival/cb_interleave.py`，档位 `LI2400`）**不是 ContextBench 的任务**：日志批来自原生成器，问题的位置、问题与答案是我们的；结果不与论文、也不与原题的结果比较。已实现并通过正对照，**没有运行过**（探测取消，2026-12-13）；`log_interleaved_nodisk` 的任务说明里仍有引导写盘的字样，启用前必须一并修改。改了这部分先跑 `scripts/positive_control_interleave.py`，再跑 ContextBench 的两个正对照。
- 进化 e10（2026-12-16，`docs/CONTEXTBENCH.md` §38）：父代 π_0，四种任务（对进化者叫 A–D）、两档上限（3×C、0.5×C，C 由 π_0 在上限 10⁹ 下跑 2 次取均值）。代码 `src/survival/cb_e10.py`，驱动 `scripts/cb_e10.py`，正对照 `scripts/positive_control_e10.py`。每次运行都带 `--numeric-cost`（成本读数永远是数，没有"无上限"的状态）与 `--branches`（分支记录；与 π_0 不同的函数里有未执行的分支，该代作废）。不得使用 K8-C60、2001 以上的种子。
- e10s（2026-12-18，`docs/CONTEXTBENCH.md` §39）：e10 原样重做，执行者、总结、子智能体换成 `claude-sonnet-5-5`（单价由用户定为与 luna 相同，不是标价）；`scripts/cb_e10.py --config configs/cb_evolution_e10s.json --out outputs/cb_evo/e10s`；所有账号到上限时暂停探测，不停止。上限 2026-12-19 起为 7 亿（§39.1）；同日进化者也换成 Sonnet，GPT 进化者的 g01–g07 归档到 `outputs/aborted/e10s-gpt-evolver/`，从 π_0 重新开始（§39.2，`scripts/cb_e10s_archive_generations.py`）。
- e10 之后的检验（2026-12-20，`docs/CONTEXTBENCH.md` §40）：配置 `configs/cb_test_e10.json`（冻结），驱动 `scripts/cb_test_e10.py`，正对照 `scripts/positive_control_test_e10.py`；g04 的副本 `configs/cb_skills_e10_g04` 不要手改。只跑一次，跑完即停，不开始新的进化。12-20 起不设上限（`max_tokens: null`）；luna 跑完后用 Sonnet 再做一次（`configs/cb_test_e10s.json`，组 π_0、无管理、g04s = `configs/cb_skills_e10s_g04`，不要手改；§40.1–§40.2）。
- e11（2026-12-22，`docs/CONTEXTBENCH.md` §41）：四种任务各自单独进化，四条线 `scripts/cb_e11.py --line A|B|C|D`，由 `scripts/cb_e11_supervise.sh` 守护（意外退出自动续跑）；配置 `configs/cb_evolution_e11.json`，代码 `src/survival/cb_e11.py`，正对照 `scripts/positive_control_e11.py`。每条线 1.5 亿 token；四条线都结束后报告并停下，不自行开始交叉检验。 检验（2026-12-24，§41.6）：`configs/cb_test_e11.json`，每个版本只测自己的任务，π_0、无管理、g04s 沿用 Sonnet 检验的运行；正对照 `scripts/positive_control_test_e11.py`。
- 运行：`scripts/cb_run.py`。花额度，先报预计用量。沙盒规定、提交与推送先询问，全部适用。

## 本地栈：折叠与交接（2026-12-02 起，分支 `local-handoff`）

- 方案与用户决定原文：`docs/survival_local_handoff.md`。实现说明：`docs/LOCAL_STACK.md`。新服务器部署：`docs/LOCAL_BRINGUP.md`。
- 代码在 `src/survival/lh/`，与 ContextBench 的代码并列，不改后者的行为（黄金回放必须仍然逐字一致）。
- 本机相关的值（路径、端口、用户编号、模型服务、slurm）只在 `configs/site.yaml`；代码里不写死，缺了就报错，不猜。仓库里不得出现密钥或代理凭据；模型名在仓库里留空，由用户填。
- 隔离方式是配置项 `isolation`（`configs/site.yaml`；2026-12-02 用户决定）：`separate_user`（驱动程序是 root，智能体切换到独立的普通用户）、`landlock_seccomp`（没有 root 时：Landlock + 网络拦截 + `no_new_privs` + 带监督进程的系统调用过滤）、`container`（预留，未实现）。没有默认值；未指定或条件不满足时拒绝运行并报错，**不得自动换成别的方式，也不得为了能跑而改配置**。在用户指定 `isolation` 之前，不在新服务器上启动任何智能体运行。
- 每批运行开始前记录家目录、`~/.ssh`、密封目录的权限与属主作为基准，每次运行结束后比对；有任何变化记为 CRITICAL 并停止后续运行（`PERMISSION_CHANGED.json`）。程序只报告，不把权限改回去；由用户决定。
- 成本（2026-12-02 用户决定，`docs/LOCAL_STACK.md` §10）：每次模型调用按"输入 token × 输入单价 + 输出 token × 输出单价"记账，没有别的规则；各层额度都以成本计。价目表 `configs/prices.yaml` 由用户确认后才填写，**实验期间不得修改**（改了等于另开一组实验，要另行记录）；仓库里不得自行填价。进化者的调用单独记账，它的密钥只在驱动进程里。"人工先验"对照组的文字（`configs/human_prior/advice.md`）只能由用户提供，不得代写。
- 额度是硬上限：每次模型调用前按程序自己的计数器预留，放不下就不调用。计数器按所服务模型的分词器，文件在部署时准备好（`scripts/lh_prepare_tokenizer.py`），运行时不联网。
- 数据集：BrowseComp-Plus 只通过适配层接入（`scripts/bcp_prepare.py`），不重写、不仿造。题目、答案、划分、题目串都在密封目录（`configs/site.yaml` 的 `paths.bcp_sealed`，0700），划分不写进任何文档。检验集在进化期间不运行、不读取；读取检验集必须显式传 `allow_test`，每次读取都记入密封目录的访问记录。`tests/fixtures/bcp_mini` 是自造的测试夹具，不是真实数据。
- 正对照：改动本地栈的任何部分后先跑 `uv run python scripts/positive_control_local.py`（不花额度）；改了成本、子智能体、统一接口或进化者输入，再跑 `uv run python scripts/positive_control_cost.py`；改了沙盒代码或隔离方式，先跑 `uv run python scripts/positive_control_isolation.py`；改了 `src/survival/policy_ast.py`、`policy_child.py`、`cb_policy.py` 或沙盒代码，还要跑 ContextBench 的两个正对照（含黄金回放）。
- 运行：`scripts/lh_run.py`（会话）、`scripts/lh_judge.py`（密封侧评分，单独一个阶段）。用真实模型时都花额度，先报预计用量。沙盒规定、提交与推送先询问，全部适用。

## AgentWorld（2026-12-24 起；2026-12-25 实现接管层，冒烟与定基线见 `docs/AGENTWORLD.md` §6）

- 说明与用户决定：`docs/AGENTWORLD.md`、`docs/survival_local_handoff.md` §38；设置 `configs/agentworld.yaml`（含协议改动清单）。
- 完整克隆（含题目、检查程序）和论文在 `sealed/agentworld/`（0700，不进 git），已列入 `configs/site.yaml` 的 `explicit_deny`；今后 AgentWorld 的进化者配置都要把它列入 `evolver_may_not_read`。含检查程序的内容不放 /tmp。
- 服务端运行时 `runtime/agentworld/`（不进 git，不含题目与检查程序），安装记录 `scripts/aw_install.sh`。每次运行在本次沙盒里起一个游戏服务：`src/survival/aw_server.py`（智能体用户、端口 21000–21999、只绑定回环、不能连任何端口）。隔离探测 `scripts/aw_probe_isolation.py`，观察实测 `scripts/aw_measure_obs.py`。
- 上游代码只能在沙盒内运行；不改上游文件，接管通过上游的 custom agent 接口与驱动子类做（`src/survival/aw_agentside/`，由 `scripts/aw_prepare_runner.py` 装进 `runtime/agentworld/runner`，副本里没有检查程序和万能密码）。中继 `src/survival/aw_relay.py`（上下文、成本上限、窗口、转发、聊天路由、提前结束），密封评分 `src/survival/aw_score.py`，一次运行 `src/survival/aw_run.py`。
- 分题（2026-12-25，种子 1225/1226，`scripts/aw_split.py`，不可重分）：`sealed/agentworld_split/`（0700，已列入 `explicit_deny` 与 `evolver_may_not_read`）。检验集 30 道及其全部变体只在 `test/` 里，驱动必须显式传 `allow_test` 才读；进化、调试、定基线都不得读取或运行检验题。
- 依赖锁定 `configs/agentworld_lock.json`，每批运行前核对。改了 AgentWorld 的任何部分先跑 `scripts/positive_control_aw.py`（不花额度）；改了禁读名单或沙盒相关的部分再跑 `scripts/positive_control_isolation.py`。
- 冒烟与定基线 `scripts/aw_baseline.py`（花额度，用户 2026-12-25 批准 1 亿 token），报告 `scripts/aw_report.py`；报告后停下，不开始进化。
- 运行记录分析（2026-12-26，`docs/AGENTWORLD.md` §7）：`scripts/aw_analyze.py`、`aw_obs_filters.py`、`aw_classify_failures.py`（后者花额度）。"完成前核实"探测（§8）：组 `pi0_verify`，驱动 `scripts/aw_verify.py`（3000 万 token）；"只关聊天、保留转交"的组 `pi0_chatoff` 已实现、未运行。每次调用的完整输入存在运行记录的 `inputs.jsonl.gz`（含观察，不进 git）。
- e12（2026-12-26，`docs/AGENTWORLD.md` §9）：进化三个协作函数（`on_complete`、`connect`、`remind_turn`，`src/survival/aw_policy.py`，π_0 的固定副本 `configs/aw_policy_pi0/` 哈希锁定）。30 道题 = 进化集 15 道 + 各 1 个变体（`sealed/agentworld_split/evo_variants/`，题号 = 主题号 + 100，`scripts/aw_variants.py` 不可重选）；进化者只见代号 T01–T30。驱动 `scripts/aw_e12.py`，守护 `scripts/aw_e12_supervise.sh`，状态 `outputs/aw_e12/state.json`；正对照 `scripts/positive_control_aw.py`（第 11、12 项）与 `scripts/positive_control_aw_e12.py`。额度 5 亿 token；结束后报告并停下，不自行开始检验。
- e12 检验（2026-12-28，`docs/AGENTWORLD.md` §9.6）：冻结设计 `configs/aw_e12_test.json`，驱动 `scripts/aw_e12_test.py`（唯一传 `allow_test` 的驱动），守护 `scripts/aw_e12_test_supervise.sh`，正对照 `scripts/positive_control_aw_e12_test.py`。检验变体 `sealed/agentworld_split/test_variants.json`（`scripts/aw_test_variants.py` 不可重选）。额度 4.6 亿；跑完即停，不开始新的运行。
