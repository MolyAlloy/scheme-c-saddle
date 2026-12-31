# 运行、迁移与恢复

[总览](../README.md) · [数学推导](DERIVATION.md) · [几何](GEOMETRY.md) · [VASP 单点](VASP.md) · [VASP 常驻交互](INTERACTIVE.md)

命令在工具根目录执行。配置文件内部相对路径以配置文件所在目录为基准，输出目录以当前工作目录为基准。运行目录只允许一个写入进程。集群上在分配的计算资源内启动一个 Python 驱动，由求力后端组织并行程序。不要为每个 MPI 进程各启动一个搜索器。

## 1　计算器只需要提供什么

给出固定原子顺序的笛卡尔坐标数组 `x`，形状 `(N,3)`，Å。返回标量能量 eV 与同形原始笛卡尔力 eV/Å。满足 $F=-\partial E/\partial x$。优化器内部负责符号转换和去平移。计算器不得擅自松弛坐标、重排同种原子、把上一帧结果当作本帧，或替换成投影力。有限温度或展宽下要核对力和哪种能量一致。

**Python 回调。** 下例可直接替换已有计算器的求力函数。函数与绑定方法均可用。外部程序的启动、超时、正常结束和异常清理由计算器负责。若使用常驻会话，可在 `search` 调用外管理该会话的上下文。

~~~python
from scheme_c import Controls
from scheme_c.workflow import search

def optimize(atoms, probes, prior, evaluator, workdir, calculation_id):
    return search(
        atoms, probes, prior, evaluator, workdir,
        identity=calculation_id,
        controls=Controls(ftol=0.02, h=0.010, max_calls=100, interval=8),
    )
~~~

`atoms` 为 ASE Atoms。`probes` 和 `prior` 直接使用[几何规范](GEOMETRY.md)的列表和字典。`evaluator(x)` 要同步返回 `energy, forces`。底层 [run](../scheme_c/optimizer.py) 可只用 NumPy、SciPy 和原始数组。它不负责上层锁、汇总、结构导出或程序管理。最小例子如下。

~~~python
import numpy as np
from scheme_c import run, Controls, core
T = core.basis(2)
H = np.array([[-2., .6, 1.1], [.6, 4., -.9], [1.1, -.9, 6.]])
def evaluate(x):
    u = T.T @ x.ravel()
    g = H @ u
    return 0.5 * (u @ g), -(T @ g).reshape(x.shape)

out = run((T @ [.16, -.29, .09]).reshape(2,3),
          T[:, :2], evaluate, prior=5*np.eye(3),
          controls=Controls(ftol=1e-7))
print(out["reason"], out["search_calls"], out["max_force_eVA"])
~~~

**ASE 接口。** 可运行 `python examples/demo_ase.py` 查看完整实例。对于已有的 `calculator` 可这样连接。

~~~python
from scheme_c.backends import ASEEvaluator
from scheme_c.workflow import search
from scheme_c import Controls

def run_ase(atoms, calculator, probes, prior, directory, calculation_id):
    evaluator = ASEEvaluator(atoms, calculator, identity=calculation_id,
                             force_consistent=True)
    return search(atoms, probes, prior, evaluator, directory,
                  controls=Controls(ftol=0.02, max_calls=100))
~~~

默认要求 ASE 的 `force_consistent=True`。只有确认普通能量与力一致时才改为 `False`。检查计算器是否在同一次底层计算中缓存力和能量。若计算器内部会多次求值，另据其原始日志统计实际成本。ASE 只复用一个对象，常驻进程、电子初值继承和输出检查取决于所选实现。

**逐次证据。** 回调可在自身或绑定实例的 `last_info` 中逐次更新可 JSON 序列化的元数据。ASE 可传 `metadata=函数`，该函数接收当前 ASE calculator 并返回字典。将 `require_info` 设为 `true` 后，每个新增点都须提供 `scf_converged=true`、`electronic_ok=true`、正整数 `scf` 与非负 `elapsed_s`。脚本须从原始输出获得真实证据。未提供电子元数据的解析势或非 SCF 计算器可用默认的 `false`。无论是否开启严格模式，已报告的电子失败都会阻止优化器继续使用该点。

## 2　不依赖软件版本的文件交换

**同步命令。** 运行 `python -m scheme_c run examples/demo_command.json runs/command` 即可用外部 Python 脚本完成解析势搜索。[示范脚本](../examples/json_point.py)只依赖标准库。将其中势函数替换成实际程序的输入生成、调用、结果解析和电子检查即可。命令配置为参数数组，支持 `{python}` 与 `{config_dir}`。每点工作目录为 `calls/00001` 等。命令正常返回后从同目录读取 `result.json`。脚本要等待真实计算完成，不能只返回排队编号。标准输出和错误保存在该点目录。

**外部独立执行。** 适合已有的集群调度器或需在另一台机器上完成单点的情形。以 O50 的 `case.json` 为原型，配置 `backend.type=external` 并指定准确的 `identity`。执行以下操作的第一条命令只发出首个请求，然后退出，进程不会轮询。

~~~sh
python -m scheme_c run job.json work
python -m scheme_c status work
~~~

查阅 `summary.json` 的 `pending_request`，取对应文件。下面用两原子的示意数值展示格式。实际使用中需要原样保留完整请求 ID。

~~~json
{
  "id":"illustration-only",
  "kind":"center",
  "unit":"angstrom",
  "symbols":["H","H"],
  "x":[[1,0,0],[2,0,0]],
  "cell_A":[[10,0,0],[0,10,0],[0,0,10]],
  "pbc":[true,true,true],
  "identity":"calculation-fingerprint"
}
~~~

求力程序使用请求中的 `x`，不得读取旧中心代替。返回文件格式如下。示意 SCF 与计时不可用于真实作业。对命令和外部文件协议，状态字段都须明确为真。若程序不涉及 SCF，可用 Python 回调或 ASE。

~~~json
{
  "id":"illustration-only",
  "energy_eV":-1.0,
  "forces_eVA":[[0.1,0,0],[-0.1,0,0]],
  "info":{"scf_converged":true,"electronic_ok":true,"scf":12,"elapsed_s":45.0}
}
~~~

`confirm` 只导入已独立核实的最后一个未决请求。工具检查请求 ID、状态、能量与力的形状和有限性。ID 不能替代输出中晶胞、坐标、原子顺序、能量定义和电子态的核对。核实后执行

~~~sh
python -m scheme_c confirm work work/calls/00001/result.json
python -m scheme_c run job.json work --resume
~~~

恢复时重放已有返回，只发出下一个需要的新点。直至得到停止判据。命令式、VASP 或自定义回调中断后也适用同一对账流程。若未写出 `request.json`，在 `points.json` 中查最后的 `pending` 项。无法确定外部进程是否已经求值时，先找原始输出，避免重复运行。未决请求不会自动重试。

## 3　分段、恢复与精修

以下命令全用解析势，可用来练习。

~~~sh
python -m scheme_c run examples/demo.json runs/staged --pause-after 8
python -m scheme_c run examples/demo.json runs/staged --resume --no-pause
python -m scheme_c run examples/demo.json runs/loose --ftol 0.05
python -m scheme_c refine examples/demo.json runs/loose runs/tight --ftol 1e-7
~~~

- **同阶段续算**用 `--resume`，恢复原有的中心、半径和模型。`--max-calls` 是该阶段从开始算起的请求上限，拒步、偏移点和未决请求均占位。预算 5 只够完成一次新的五点初始化，续到 100 时仍写 100。原先从命令行覆盖的 `--ftol` 必须保持一致。`--pause-after` 使用累计接受步，且须为复测间隔的正整数倍。
- **提高精度**用 `refine` 另开目录。父目录须是本工具写出的 `candidate_unverified`，具有完整模型，且所需力阈值低于父中心实测最大力。恢复的是复测后的模型和接受中心。新阶段直接提出试步，不再付五点初始化成本。复测间隔从精修开始重新计数。精修的 `max_calls` 仅限本阶段。如果整个实验预算为 100、前段已计 28，应显式传 `--max-calls 72`。精修中断后使用相同 `refine` 命令加 `--resume`。保留父目录。
- **迁移或复制**保留整个结果目录、输入和环境记录。模板、命令、原子身份、初猜和先验、算法参数共同约束续算。工具保存原始数值矩阵并在重放前核对。重放每一步的坐标绝对容差为 $10^{-11}$ Å。跨系统重新对角化或求解的数值差异可能导致拒绝重放。建议保留相同软件版本和 BLAS 线程设置。改变电子方法或初猜后另起一次新搜索，不拼接旧力。
- **历史缓存**由 [O50 回放](../examples/replay_o50.py) 示范。仅在五个点的坐标、电子定义、原子序号和收敛性已独立核验后构造 `Seed`。`S` 和 `Y` 的缩放须配对。旧工程的运行目录不直接作为新包的 `--resume` 或 `refine` 输入。

## 4　停止和计费

| CLI 返回码 | 含义 |
|---:|---|
| 0 | 命令成功。搜索运行时表示候选通过中心力和末次复测，仍需科学验证 |
| 2 | 参数、目录、配置或状态校验失败，查标准错误 |
| 3 | `budget` 或 `pilot_pause`，可以按同阶段规则继续 |
| 4 | `needs_reconciliation`，含外部模式下主动导出的待答请求 |
| 5 | 优化器因其他科学或数值判据停止，查 `reason` 和 `detail` |

查询 `status` 成功只说明本地状态可读。若作业正在进行或 `confirm` 后还没重放，可能显示 `interrupted_or_updated`，不据此判断调度器终态。搜索返回 `candidate_unverified` 后，在 `center.extxyz` 核实反应结构。不要把最后一个偏移点当作鞍点。

`issued_this_invocation` 为本次命令新发出的请求。`issued_in_stage` 和 `confirmed` 表示本阶段发出数和已返回数。`search_calls` 还包括复用点或父阶段累计费用。只有 `pending=0` 且已核实每次求力成功时，才可把该成本作为完整求力次数。`stage_scf` 和 `stage_eval_s` 按已确认记录求和，相应的 `cumulative_*` 含父阶段或五点历史费用。缺失任一计时或 SCF 则该项为空。`invocation_wall_s` 是本次搜索调用的墙时，含重放，不等于整个分段实验的用时。VASP 的原始时间和控制器墙时有重叠，不相加。

## 5　残差补测（实验功能）

新搜索可在原有 `controls` 对象中加入 `"extra_probe_pairs": 2`。值为非负整数，默认 0。仍需提供两个起始方向。设为 2 时，首次初始化通常用 5、7 或 9 次求力。若已满足判据，立即按原流程建模。补测与试步、复测共用 `max_calls`，预算不足时可以停在一对位移中间，续算只补剩余点。不得在旧阶段的 `--resume` 中更改补测上限。已核验的五点 `Seed` 可用于新阶段。精修直接恢复已有模型，跳过初始化。

每轮先检查电子回执及所有实测列的互易性。只有最低根尚未达到负曲率判据且第二根已明确为正时才考虑补测。设 Q 为当前探针的正交基，A 为对应的完整响应，v 为最低投影根的单位特征向量。取残差 r = (I − QQᵀ)Av。在 Q 的正交补中求使 ½uᵀMu + rᵀu 最小的方向，归一化后在原中心重测正负两点。`conditional` 用输入先验 M，`schur` 用单位阵。若该根没有可分辨的横向响应，按特征值顺序检查下一根。没有信号就停止。每轮均从原始列重新求解，保留原来的曲率和互易性阈值。

在 `run.json` 中查看中心事件的 `initial_subspaces`。每轮记录列数、投影谱、修正量、最低方向在原始二维空间内的投影长度 `original_overlap` 和 `track` 对应的键长导数。若提出补测，另记来源根（从 0 起）、残差模长和探针几何。`summary.json` 的 `extra_probe_calls` 单列补测请求数，含未决点。`probes` 保留原先的方向复测计数。

出现负根只表明找到了局部下弯方向。竞争负模可能先被捕获，需核对目标成断键、实际模式和最终连接。若初始子空间与负模没有耦合，残差补测也可能失败。对受力不一致、错误自旋分支或错误初猜，先检查输入和求力记录。

## 6　优化中的负模恢复和拒步重试（实验功能）

在新搜索的 `controls` 中加 `"recovery_calls": 4` 可试用。它与第 5 节独立。默认 0 表示沿用旧流程，正整数限制本阶段恢复专用求力的总次数。所有请求仍受 `max_calls` 限制。`--resume` 继承原预算及已用次数，不能中途换开关。新建精修阶段重新计数。

旧方向在复测时失去负曲率，可在当前中心最多补两列单侧力差。首次拒步后可临时修正缩步方向。连续拒步后至多再复测并试走一步。候选与计划暂停的最后复测必须直接通过，常驻进程不额外发送坐标。

`summary.json` 的 `recovery_calls` 统计已发出的专用请求，含未决请求。`recoveries` 只计通过检查的负模重建。`events.csv` 和 `run.json` 记录触发原因、方向重叠和临时模型。`probes` 含已用作复测及重建的方向，`recovery_trial` 计入接受或拒绝步，两种统计存在交集。总成本看 `search_calls`。完整计数口径、判据和回放见[优化恢复说明](RECOVERY.md)。
