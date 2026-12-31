# Scheme C 参考了哪些前人工作

[项目首页](../README.md) · [数学推导](DERIVATION.md) · [物理参数](PHYSICS.md) · [Sella 逐式对照](SELLA.md) · [1.2.0 优化恢复与验证](RECOVERY.md)

Scheme C 从两条化学位移测得整列力响应。在两次复测之间，保留一条允许带有横向耦合的负曲率列，继续学习与锁轴正交的环境响应。1.2.0 在此基础上增加了可选的初始补测、负模恢复和拒步重试。下面区分**设计时采用的方程与参数**、**推导时找到的数学先例**、**实验和公式对照**。代数对应本身不能证明历史上的直接借鉴，也不能确定优先权。

## 1　哪些工作进入了计算

### 基础搜索方法

| 环节 | 来源及定位 | 1.1.0 与 1.2.0 共用的实现 |
|---|---|---|
| 沿一模上升，沿其余模式下降 | Banerjee、Adams、Simons、Shepard，1985，[Search for stationary points on surfaces](https://doi.org/10.1021/j100247a015)。实现时参考 [geomeTRIC 的 RS-P-RFO 方程](https://geometric.readthedocs.io/en/latest/transition.html)，从式 (2) 起 | [`core.step`](../scheme_c/core.py) 在去平移笛卡尔空间分区，解两个标量方程，共用一个步长参数。曲率分母设下限，接受与拒绝由本项目能量预测误差控制。未照搬内坐标步进。 |
| 正交补上的拟牛顿更新 | BFGS 的正曲率更新和 Powell 阻尼，公式可对照 Nocedal & Wright，[Numerical Optimization，第 2 版](https://doi.org/10.1007/978-0-387-40065-5)，§6.1、§18.3 的 damped BFGS | [`core.update`](../scheme_c/core.py) 先扣除锁轴的响应，再把阻尼限制在正交补。使用 0.2 曲率比例。负向整列保持不变。 |
| 初始骨架刚度的相对分配 | Lindh 等，1995，[模型 Hessian](https://doi.org/10.1016/0009-2614%2895%2900646-L)。实现数字取自 [JCP 117, 9160 (2002)，表 I](https://www.trygvehelgaker.no/Publications/JChemPhys_117_09160_2002.pdf#page=6) | [`geometry._internal`](../scheme_c/geometry.py) 为 Si/Al–O 使用 0.28、3.40、0.45、0.15，保留伸缩和弯曲，按投影迹整体缩放。`isotropic` 不使用这些参数。 |
| 骨架刚度的总尺度 | Nicholas 等，1991，[原始工作](https://doi.org/10.1021/ja00013a012)。具体数值来自 [García Sánchez 学位论文，附录 A.1.1](https://www.upo.es/raspa/media/archives/Thesis_AlmudenaGarcia_13Jan2012.pdf#page=202)，全硅部分可对照 [Caro-Ortiz 等，表 S4](https://pure.uva.nl/ws/files/55146375/jp0c06096_si_002.pdf#page=5) | 只取 T–O、O–T–O、T–O–T 三组局部二阶系数作迹的基准。忽略完整力场的其他项。将 Al 和 Si 等权是案例近似。 |
| 示例中的保留配体 | Greenaway 等，[Cu-SSZ-13 上的瞬态中间体](https://doi.org/10.1039/C9SC04905C)，图 3 及对照。Isapour 等，[氨储存位点](https://doi.org/10.1039/D6RA03025D)，§3.2 | [O50](../examples/o50/case.json) 与 [O74](../examples/o74/case.json) 取 1812 和 3272 cm⁻¹ 粗估 N–O 和保留 N–H 的二体刚度。谱带提供量级，不能当作该鞍点 Hessian 的实测元素。 |

初猜中选哪两个方向、哪些键保持、正则项、互易性容差、验收分段、复测间隔和模式重合阈值，属于当前输入或实现选择。具体数值见[推导第 3、5–9 节](DERIVATION.md)和[控制参数](../scheme_c/optimizer.py)。

### 1.2.0 的自适应探针与优化恢复

`extra_probe_pairs` 控制初始化时增加的双侧探针对数，`recovery_calls` 限制优化中用于恢复的额外求力次数。两项默认均为 0。

#### 初始探针没有测到负曲率，下一条方向怎么选？

Hermes、Sargsyan、Najm 和 Zádor 的 [Sella 论文](https://doi.org/10.1021/acs.jctc.2c00395)（2022，式 (14) 与算法 1）给出了用 Ritz 残差扩展探测空间的方法。原始双探针方案与 Sella 的比较见[逐式对照第 3、4 节](SELLA.md)。

Scheme C 保留起始五点。若最低根尚不够负、第二根明确为正且响应通过互易性检查，[`residual_probe`](../scheme_c/core.py#L108-L136) 用已测子空间以外的残差构造新探针。默认的 `conditional` 方法用正定先验预处理残差，在原中心补测正负两个位移。每轮重新检查投影谱，满足建模判据即停止扩展。

#### 优化途中何时提前复测？

Paul W. Ayers 和 Sandra Rabi，[A gradient-based trust radius update suitable for saddle point and transition state optimization](https://nopr.niscpr.res.in/handle/123456789/29237)，*Indian Journal of Chemistry A* **53A**, 1036–1042 (2014)，第 1038–1039 页，式 (5) 与算法 3。

原文比较预测与实际梯度变化的大小和方向，据此调整信赖半径。Scheme C 在接受一步后检查预测误差沿模型最低模的分量。设 $s$ 为位移，$y$ 为实际梯度差，$B$ 为当前模型，$n$ 为其单位最低模，本项目定义

$$
\eta_\parallel = \frac{|n^\mathsf{T}(y-Bs)|}{\max(\|y\|,\|Bs\|)}.
$$

分母超过噪声下限、恢复预算有余量且 $\eta_\parallel>0.5$ 时，程序在新中心[安排方向复测](../scheme_c/optimizer.py#L398-L428)。[试步验收和半径调整](../scheme_c/optimizer.py#L70-L93)仍依据能量预测误差。这个投影指标和 0.5 的触发阈值是本项目的设计选择。

#### 复测时原方向失去负曲率，如何寻找附近的负模？

Jing Leng、Weiguo Gao、Cheng Shang 和 Zhi-Pan Liu，[Efficient softest mode finding in transition states calculations](https://doi.org/10.1063/1.4792644)，*Journal of Chemical Physics* **138**, 094110 (2013)，第 094110-4 页，算法 I。

原文的局部最优旋转法（LOR）固定几何结构，先在当前方向及其正交残差张成的平面内寻找最低曲率方向，后续迭代还利用上一次的旋转信息。Scheme C 借鉴固定中心、在小子空间中求解的思路。[`recover`](../scheme_c/optimizer.py#L244-L282) 从本次复测列出发，每轮沿新方向做一次单侧力差，最多补两列。重建模型须通过互易性、曲率符号和模式连续性检查。候选末次复测仍须直接测得负曲率。

#### 试步被拒后，已计算的梯度还能怎么用？

Richard H. Byrd、Humaid Fayez Khalfan 和 Robert B. Schnabel，[Analysis of a Symmetric Rank-One Trust Region Method](https://doi.org/10.1137/S1052623493252985)，*SIAM Journal on Optimization* **6**(4), 1025–1039 (1996)，第 1027–1029 页，算法 2.1 第 4、6 步及假设 A1。

原文在拒步后保持中心不动，仍可用该次梯度差做对称秩一（SR1）更新。其收敛分析要求解处的 Hessian 正定，不能直接推广到一阶鞍点。Scheme C 首次拒步后只在锁轴正交补上试做阻尼 BFGS。[`_retry_model`](../scheme_c/optimizer.py#L104-L125) 在梯度差信号可分辨、割线误差下降、最低模绝对重叠至少为 0.65 时，才让临时模型提出下一次缩步。接受新步后，程序从原持久模型更新。

连续两次拒步后的复测条件、重试上限和求力预算由 Scheme C 设定。具体判据、历史回放和退化案例见[优化恢复与验证](RECOVERY.md)，配置与计数见[运行指南第 5、6 节](RUNNING.md)。

## 2　数学推导与哪些工作相接

以下对应关系用于检查公式的来源和适用条件。把极小化算法的局部公式用于鞍点搜索，需要重新检查惯性和约束。

| 问题 | 可以核对的先例 | 本项目的处理 |
|---|---|---|
| 带误差的多列能否来自同一个对称矩阵 | Scieur、Liu、Pumir、Boumal，2021，[Robust Symmetric Multisecant Updates](https://proceedings.mlr.press/v130/scieur21a.html)，§3 式 (12–13) | 1.2.0 的 `projected` 在 QR 后只对称化实测子空间内的投影块，保留正交方向响应。初始块为二维，补测后维数随实测列数增加。整体正则化最小二乘是另一种处理。 |
| 正曲率块怎样满足整列约束 | Gao & Goldfarb，2018，[Block BFGS Methods](https://doi.org/10.1137/16M1092106)，[作者稿](https://arxiv.org/abs/1609.00318) §3 式 (3.2) | `initialize` 的 `conditional` 将先验压缩到锁轴正交补，再对正 Ritz 列作块 BFGS。负列单独装回。块更新保留先验的条件刚度。 |
| 怎样尽量保留已有响应 | Gower & Gondzio，[Action constrained quasi-Newton methods](https://arxiv.org/abs/1412.8045)，§2 及命题 2.1 | 已有方向的 Hessian 作用可以作为约束。此处用显式投影和每步检查保护一列，不能把一般 BFGS 的遗传性直接外推到变化中的真实 Hessian。 |
| 怎样扣除另一个子空间的贡献 | Biegler、Nocedal、Schmid，1995，[A Reduced Hessian Method for Large-Scale Constrained Optimization](https://doi.org/10.1137/0805017)，[技术报告](https://ftp.mcs.anl.gov/pub/tech_reports/reports/P364.pdf#page=5) 式 (1.21–1.24) | `update` 用 $P[y-(q^\top s)h_q]$ 为环境提供约化割线。文献研究等式约束，这里固定的是响应列，原子自由度依然开放。 |
| 怎样换掉一列 | Powell 对称 Broyden 更新（PSB）。多条割线的硬、软约束对照见 [Boutet、Haelterman、Degroote](https://doi.org/10.1007/s10589-019-00164-z) | `refresh` 先翻正旧负根，再作对称秩二修正。在线复测沿旧模型负模时，可化简为单列 PSB，见[逐式对照 §5.2](SELLA.md)。 |
| 早期绝对值补全 | Gubarev，2026，[A Multi-Secant Limited-Memory BFGS Method](https://optimization-online.org/wp-content/uploads/2026/03/ms-lbfgs.pdf#page=4)，预印本 §2.1 | 可比较绝对值重叠矩阵形成的正定项。`schur` 是保留的历史对照，默认 `conditional` 的依据见上文。 |

## 3　谁是最直接的比较对象

**Sella。** Hermes、Sargsyan、Najm、Zádor 在 [2019 年论文](https://doi.org/10.1021/acs.jctc.9b00869)中已经将部分对角化的试方向及其响应纳入模型，见 pp. 6540–6543。其 [2022 年论文](https://doi.org/10.1021/acs.jctc.2c00395)给出内坐标、部分对角化、几何步和更新的完整流程。利用整列响应、通过模型负模决定上坡方向、使用 P-RFO 都有明确先例。

Scheme C 预先指定两条化学方向，允许锁轴尚有较大本征残差，保留它的响应列直到复测。对照时把两种更新放到相同的存档点和相同的初始信息下。[复算脚本](../examples/compare_updates.py)给出的 38 次下一步预测中，各有 19 次误差较小。样本来自两条相关轨迹，未运行完整 Sella，也未测到两者的相对搜索成本。[逐式比较与三维反例](SELLA.md)

**Dimer 和 CI-NEB。** Henkelman & Jónsson 的 [Dimer 方法](https://doi.org/10.1063/1.480097)通过力差寻找低曲率方向。历史成本对照采用 [VASP 原生改进 Dimer](https://vasp.at/wiki/Improved_dimer_method)，见[案例条件](CASES.md)。Henkelman、Uberuaga、Jónsson 的 [CI-NEB](https://doi.org/10.1063/1.1329672)提供路径和爬坡图像的参照。这里的局部搜索不生成图像链，也无法用一次命中证明目标两端连通。

**早期迭代。** 早期原型比较过 [Bofill 1994 更新](https://doi.org/10.1002/jcc.540150102)。1.1.0 和 1.2.0 的普通步采用约化阻尼 BFGS。关于指定过渡向量的 [Bofill 1996](https://doi.org/10.1016/0009-2614%2896%2900876-7) 仅按摘要列为相关工作，尚不足以判断与整列锁定的等价性。

## 4　程序接口参考了什么

- **运行依赖。** [NumPy](https://numpy.org/)、[SciPy](https://scipy.org/) 负责数组与数值线性代数，[ASE](https://doi.org/10.1088/1361-648X/aa680e) 提供结构、最小镜像、物理常数、读写和计算器接口。版本要求见 [pyproject.toml](../pyproject.toml)。
- **协议。** [VASP 的 INTERACTIVE](https://vasp.at/wiki/INTERACTIVE)、[IBRION](https://vasp.at/wiki/IBRION)、[IWAVPR](https://vasp.at/wiki/IWAVPR) 和 [STOPCAR](https://vasp.at/wiki/STOPCAR) 是配置参考。实际可用性还取决于构建、启动器和输出刷新。
- **已有实现。** 设计时查阅 [ASE 3.28.0 交互计算器](https://gitlab.com/ase/ase/-/blob/3.28.0/ase/calculators/vasp/interactive.py)、[Ulissi 组 vasp-interactive](https://github.com/ulissigroup/vasp-interactive) 和 [Musielewicz 等的 FINETUNA](https://doi.org/10.1088/2632-2153/ac8fe0) §3.3。仓库的 [interactive.py](../scheme_c/interactive.py) 自行管理请求编号、输出匹配和会话收尾，无需安装独立的 vasp-interactive 包。未把其他体系的速度收益作为本项目结果。

## 5　引用本项目时记录什么

建议写出 Scheme C 版本、实际使用的提交号、求力程序和电子方法、两条探针、先验、力阈值、复测策略，以及验证过的反应归属。使用 1.2.0 时还应记录 `extra_probe_pairs` 和 `recovery_calls` 的设置，区分允许的预算与实际发生的补测、重建和重试。使用示例权重时引用相应参数来源。使用外部电子程序时另按实际计算方法引用。本文只整理与本实现有明确关系的材料，未做穷尽性查新，也不据此宣称该组合首创。
