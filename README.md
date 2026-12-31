# Scheme C · 双探针过渡态搜索

**1.2.0**　固定晶胞下的一阶鞍点局部搜索工具。给定一个接近反应区的初猜、两条独立化学位移和一份正定先验，Scheme C 从能量和原子力构造局部 Hessian 模型。可以直接从单个初猜启动，也可以精修已有的路径峰图像。无需预先计算整条 NEB 路径。

[运行指南](docs/RUNNING.md) · [数学推导](docs/DERIVATION.md) · [物理模型](docs/PHYSICS.md) · **[前人工作与引用](docs/REFERENCES.md)** · [O50 / O74 回放](docs/CASES.md) · [版本变更](CHANGELOG.md)

常驻接口已支持混合出现的 `trl` 电子步。要在新搜索中试用自适应探针和优化恢复，在原 `controls` 中加入 `"extra_probe_pairs": 2, "recovery_calls": 4`。两项默认关闭，可独立开启。先读[适用范围、成本和反例](docs/RECOVERY.md)。

## 快速运行

在仓库根目录使用 Python 3.10+。依赖见 [pyproject.toml](pyproject.toml)。已安装 NumPy、SciPy 和 ASE 时可直接从源码运行。需要安装命令行入口时，在选定的 Python 环境下执行以下命令。

~~~sh
python -m pip install .
~~~

安装后 `scheme-c` 与 `python -m scheme_c` 等价。下列示例只在本机计算解析双阱势，两个标记原子用来表示三个去平移坐标。首次运行请使用新的输出目录。

~~~sh
python -m scheme_c check examples/demo.json
python -m scheme_c run examples/demo.json runs/demo
python -m scheme_c status runs/demo
~~~

预期 `reason` 为 `candidate_unverified`，`pending` 为 0，最大原子力低于 10⁻⁷ eV/Å。**候选需要独立定阶和双向下坡验证。** 搜索历史只反映优化顺序，不能用作最小能量路径。

## 用历史数据复算

~~~sh
python examples/replay_full.py
python examples/compare_updates.py
python -m unittest discover -s tests -v
~~~

第一条命令逐点核对提议坐标与归档值，成功时给出 `verification: PASS` 和 `new_DFT_calls: 0`。加上 `--adaptive` 可核对两项扩展同时开启的结果。第二条在同一份数据上检验两种 Hessian 更新的差异。第三条运行离线测试。以上命令均不调用真实 VASP 或调度器。

| 初猜 | 历史求力次数 | 末中心最大力 (eV/Å) | 复测曲率 (eV/Å²) |
|---|---:|---:|---:|
| O50 共吸附 | 35，含 5 个复用点、23 个新提议和 7 个精修点 | 0.018200 | −3.77733 |
| O74 NO-first | 27，含初始化和复测 | 0.019851 | −3.37593 |

两例采用 0.020 eV/Å 的最终阈值。可下载后打开 [Structure Atelier 离线对照](docs/structures/index.html) 查看四个历史末结构。成本口径、Dimer 对照和局限见[案例报告](docs/CASES.md)，单元测试与实机证据见[验证记录](docs/VALIDATION.md)。

## 方法概览

1. **测量。** 先算中心，再分别沿两个探针做正、负位移，合计五次求力。以全体系的力差构造两列响应。对称化后，二维投影应有可分辨的一负一正两个根。初始方向可能遗漏负模时，可在新搜索中试用[残差补测（第 5 节）](docs/RUNNING.md)，默认关闭。
2. **补全。** 将负 Ritz 方向及其整列响应保存下来，利用正定先验和正 Ritz 列补全其余块。锁定的方向可以与模型最低模不同。
3. **试步。** 用分区有理函数优化（P-RFO）沿模型负模上升，在其余方向下降。用真实与预测能量变化的差异验收并调整步长。
4. **更新与复测。** 接受后仅在锁轴正交补上做阻尼 BFGS 更新。默认每 8 个接受步及力达标时沿模型最低模复测，用新测列替换旧列。

逐式推导和反例见[数学方法](docs/DERIVATION.md)。骨架刚度、配体谱带和电子态假设见[物理依据](docs/PHYSICS.md)。与已有工作的联系见[来源说明](docs/REFERENCES.md)和[Sella 公式对照](docs/SELLA.md)。

## 选求力接口

| 已有条件 | 建议入口 | 计算进程 |
|---|---|---|
| 在 Python 里已有 `evaluate(x)` | [通用回调](docs/RUNNING.md) | 调用方可保持同一求力会话 |
| 已有 ASE 计算器或常驻接口 | [可执行 ASE 示例](examples/demo_ase.py) | 同一计算器对象跨步复用，进程寿命由计算器决定 |
| 有自选版本 VASP 和单点输入 | [配置样例](examples/o50/vasp.json)与[模板说明](docs/VASP.md) | 每个点单独启动用户命令，原样复制 INCAR |
| 有经核验的 VASP 交互程序与 stdin 启动器 | [配置样例](examples/o50/interactive.json)与[常驻交互](docs/INTERACTIVE.md) | 同一次运行的新增点复用一个会话，续算新开会话 |
| 其他软件可从目录读取一次请求 | [命令配置](examples/demo_command.json)与[示范脚本](examples/json_point.py) | 每个点同步运行一次脚本 |
| 已有外部调度或需要先人工核验 | [按请求导出和导入](docs/RUNNING.md) | 只写请求，等待核验后的结果，不自行提交 |

**计时要区分调用方式。** 历史 O50-C1 和 O50-C2 各在一个 VASP 会话内传递坐标，可能继承上一帧的电子态。文件式 VASP 后端每点独立启动，电子迭代次数、启动开销甚至电子分支都可能不同。

两个 VASP 样例共用一份带元素行的 POSCAR。运行下列命令可检查几何和探针。完整电子设置、K 点、POTCAR、实际命令与预算仍须另行核验。仓库未提供 VASP、赝势或站点提交环境。跨段运行见[会话和接力](docs/SESSIONS.md)。

~~~sh
python -m scheme_c check examples/o50/vasp.json --geometry-only
python -m scheme_c check examples/o50/interactive.json --geometry-only
~~~

## 换一个反应

从[初猜设计指南](AI_TS_GUESS.md)开始。可选的 [AI 助手操作说明](skill/scheme-c/SKILL.md) 与优化器分开，搜索循环本身无需大模型或 API 密钥。

1. 准备按原编号排列的固定晶胞初猜，确认转移原子、供受体和第二个成断键方向。按[几何指南](docs/GEOMETRY.md)配置两个探针。原子编号从 1 开始。
2. 选取先验。可以从 `isotropic` 起步，按明确保持的键角用 `internal`，为四配位完整分子筛指定 `zeolite`，或给出 `matrix`。探针和先验都是初始模型信息，不给真实原子增加弹簧或冻结约束。
3. 选择电子程序或势函数。只通过对应接口提供计算器设置。核心不读取 INCAR、版本号、赝势、分区或目录约定。
4. 用 `check` 核对原始距离、两个方向的键长导数、投影列条件数、先验行数和预算。检查几何只能说明方向与输入相符，两个方向是否能测得一负一正要在真实求力后判断。

~~~sh
python -m scheme_c check examples/o50/case.json
python -m scheme_c check examples/o74/case.json
~~~

| 已有案例 | 供体 → 受体 | 转移原子 | 另一探针 | 保留的 N–H |
|---|---|---|---|---|
| [共吸附 O50](examples/o50/case.json) | N112 → O50 | H114 | N111–N112 缩短 | H113、H115 |
| [NO-first / O74](examples/o74/case.json) | N112 → O74 | H113 | N111–N112 缩短 | H114、H115 |

这两份配置演示外部接口。可只运行 `check`。若执行 `run`，会生成外部请求并停止等待结果。实际工作中请将 `backend.identity` 改为包含真实方法和输入版本的唯一标识，或替换为其他后端。新体系应重新核对全部化学角色。O74 的编号不能直接移给 NH₃-first。

## 查看一次运行

| 输出 | 用途 |
|---|---|
| `summary.json` | 停止原因、阶段新增及累计力请求、未决数、SCF、时间和终点最大力 |
| `center.extxyz`、`centers.extxyz` | 最后有效中心、初猜与接受中心序列。搜索序列不能解释为反应路径 |
| `mode.txt` | 当前归一化模型负模，每个原子一行。不是独立频率分析的振型 |
| `events.csv`、`run.json` | 各点的能量、受力、拒步、复测和诊断。完整精度的中心、原始力和模型诊断在 JSON 中 |
| `plan.json`、`basis.npz`、`points.json` | 计算身份、初始列与先验、每次请求与返回。重启保留整个运行目录 |
| `model.npz` | 只在候选通过末次复测时保存。精修同时读取父目录的运行和身份记录 |

**科学边界。** 适用于固定晶胞、原子全部可动、整体平移不改变能量的搜索。未实现选择性冻结、变胞优化或孤立分子的转动投影。当前使用稠密矩阵。`candidate_unverified` 表示接受中心原始最大原子力满足阈值且末次方向有负曲率。独立定阶、电子态、目标振型与双向连接仍需核验。


## 源码导航

| 任务 | 入口 |
|---|---|
| 读入配置、启动和恢复 | [cli.py](scheme_c/cli.py) · [workflow.py](scheme_c/workflow.py) · [journal.py](scheme_c/journal.py) |
| 生成探针与先验、检查模板 | [geometry.py](scheme_c/geometry.py) · [geometry_check.py](scheme_c/geometry_check.py) |
| 补全矩阵、搜索、复测 | [core.py](scheme_c/core.py) · [optimizer.py](scheme_c/optimizer.py) |
| 连接求力器 | [通用后端](scheme_c/backends.py) · [VASP 单点](scheme_c/vasp.py) · [常驻会话](scheme_c/interactive.py) |
| 核对实现 | [测试集](tests/) · [案例和脚本](examples/) · [验证情况](docs/VALIDATION.md) |
