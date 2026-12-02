# survival

在 token 额度和上下文窗口都受限的条件下，智能体怎样管理自己的上下文：什么时候折叠（压缩）、怎样折叠、什么时候把一段工作交接给子智能体。
管理策略写成几个小函数，由程序调用、检查、兜底，并可以被进化。

仓库里有三代代码，后两代是当前工作：

| 部分 | 状态 | 代码 | 说明 |
|---|---|---|---|
| 代码仓库多阶段实验（AdaMAS-unit v0.2、v0.3） | 冻结 / 暂停 | `src/adamas_unit/`、`src/survival/{agents,round,planner,…}.py` | `docs/DESIGN.md`、`docs/V03_MAPPING.md` |
| ContextBench 设置（四个合成任务；策略函数 `decide` / `compact` / `remind`；进化 e1–e5） | 结果见文档 | `src/survival/cb*.py`、`policy_*.py` | `docs/CONTEXTBENCH.md` |
| 本地栈（本地模型、硬额度、折叠与交接、题目串、BrowseComp-Plus 接入） | 已实现，只经过脚本模型的正对照，尚未用真实模型运行 | `src/survival/lh/` | `docs/LOCAL_STACK.md`、`docs/survival_local_handoff.md`、`docs/LOCAL_BRINGUP.md` |

## 状态（2026-12-02，分支 `local-handoff`）

- ContextBench：进化 e5 完成，最终选择 g06；之后的两次难度探测见 `docs/CONTEXTBENCH.md` §24–§25。检验（步骤 E）未做，e6 暂停。
- 本地栈：代码、五个对照组的配置、slurm 模板、数据集适配层写完；没有下载数据，没有用真实模型跑过。

## 规则（细则在 `CLAUDE.md`）

- 任何启动智能体或执行其命令的运行都在沙盒里。隔离方式由 `configs/site.yaml` 的 `isolation` 指定，没有默认值；条件不满足时拒绝运行，不会自动换方式。
- 题目、答案、划分在密封目录，不进仓库，智能体读不到。检验集在进化期间不运行、不读取。
- 本机的路径、端口、用户编号、模型服务只在 `configs/site.yaml`。仓库里没有密钥；模型名留空，由使用者填写。
- 花额度的运行先说明预计用量。

## 常用命令

    uv sync                                               # 环境（Python 3.11；依赖版本锁在 uv.lock）
    uv run python scripts/sandbox_selfcheck.py            # 沙盒自检（不存在的探测目标标为 SKIP）
    uv run pytest -q                                      # 单元测试

    # 正对照，都不花额度
    uv run python scripts/positive_control_local.py       # 本地栈
    uv run python scripts/positive_control_isolation.py   # 隔离方式（landlock_seccomp 的对抗用例）
    uv run python scripts/positive_control_policy.py      # 策略函数（含 ContextBench 黄金回放）
    uv run python scripts/positive_control_cb.py          # ContextBench 设置
    uv run python scripts/positive_control_v03.py         # v0.3（没有代码仓库实验的数据时整体标为跳过）
    uv run python scripts/positive_control.py             # v0.2（同上）

    # 本地栈（真实模型时花额度）
    uv run python scripts/lh_prepare_tokenizer.py <分词器>   # 部署时准备计数器的文件
    uv run python scripts/bcp_prepare.py ...                # 建索引、密封题目、划分、题目串
    uv run python scripts/lh_run.py --run <名> --arm <组> --split dev --batch-budget <上限，以成本计>
    uv run python scripts/lh_judge.py --run <名> --arm <组> --token-cap <上限>
    uv run python scripts/slurm_render.py                   # 由配置生成 slurm 提交脚本

    # ContextBench（花额度）
    uv run python scripts/cb_run.py ...        uv run python scripts/cb_evolve.py ...

## 目录

    configs/      site.yaml（本机设置）、sandbox.yaml、contextbench.yaml、bcp.yaml、lh_*（本地栈）、cb_*（ContextBench）
    src/orchestra/    沙盒（Landlock、网络拦截、越界扫描），复制自 AdaMAS
    src/adamas_unit/  v0.2，冻结
    src/survival/     v0.3、ContextBench 设置、lh/（本地栈）
    scripts/      入口与正对照
    deploy/slurm/ 提交脚本模板
    tests/        单元测试；fixtures/bcp_mini 是自造的测试夹具，不是真实数据
    docs/         设计、结果、方案原文
    sealed/、outputs/   不进仓库
