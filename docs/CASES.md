# Scheme C 1.1.0 · 复核两组 0.02 eV/Å 搜索

[返回使用说明](../README.md) · [四个达标结构对比](structures/index.html) · [A 与 C 对照数据](comparison.csv) · [O50 分段计时](cost_o50.csv)

下载后可直接用浏览器打开上方离线 HTML。内嵌结构也单独存为 [O50 A](structures/o50-a.vasp)、[O50 C](structures/o50-c.vasp)、[O74 A](structures/o74-a.vasp)、[O74 C](structures/o74-c.vasp)。A 文件保留原生 Dimer 的附加块，仅用于对照。

## 在本机复核

下载或克隆后在包含 `pyproject.toml` 的目录运行。使用 Python 3.10 或更新版本。如果已安装 NumPy、SciPy 和 ASE，可省去安装命令。使用 pip 安装时可能需要联网获取构建工具和依赖。

~~~sh
python -m pip install .
python examples/replay_full.py
~~~

输出末尾应有 `"verification": "PASS"` 和 `"new_DFT_calls": 0`。想保留搜索过程时，运行下面的命令并指定一个尚不存在的输出目录。

~~~sh
python examples/replay_full.py --keep runs/review
python -m scheme_c status runs/review/o50_002
python -m scheme_c status runs/review/o74_002
~~~

在 `o50_005`、`o50_002` 和 `o74_002` 中查看每段的 `events.csv`、`run.json`、`center.extxyz` 与 `mode.txt`。初猜和接受中心序列记录优化过程，不能作为反应路径。回放只验证已有点，不会执行外部命令或调用 VASP。请用单独的工作目录测试新反应。

## 预期结果

| 搜索 | 取用的数据 | 累计求力 | 累计 SCF | 末中心最大力 eV/Å | 方向曲率 eV/Å² |
|---|---|---:|---:|---:|---:|
| O50 共吸附，先到 0.05 | 历史 5 点 + 23 个新提议 | 28 | 628 | 0.049391 | −4.06155 |
| O50 续到 0.02 | 从上一段保存的模型再提议 7 点 | 35 | 761 | 0.018200 | −3.77733 |
| O74 NO-first，直接到 0.02 | 独立提出 27 点，包括初始化 | 27 | 496 | 0.019851 | −3.37593 |

[回放程序](../examples/replay_full.py)只在坐标与相应历史点一致后返回能量与力，允许的最大笛卡尔分量误差为 10⁻⁹ Å。程序核对求力顺序、费用计数、最终模型方向、曲率、受力和保存的中心。O50 用第 34 次求力的中心，O74 用第 26 次。两者的最后一次求力均沿模型方向偏移 0.010 Å，属于曲率复测。

- **O50** 的前五点复用已核验的中心和 H、N–N 正负位移对。[前段数据](../examples/o50/reference.npz)与[精修数据](../examples/o50/reference_002.npz)共同覆盖 35 点。早期单氢位移在去平移后长度约为 0.009956 Å，原样保留该量与力差的配对。新搜索先去平移再将方向归一化。直接用新配置从零开始并将阈值设为 0.02，可能产生不同的轨迹。
- **O74** 的[完整数据](../examples/o74/reference_002.npz)从初猜开始。转移原子是 H113，受体是 O74。化学探针请见[输入配置](../examples/o74/case.json)。
- 两个新增的 NPZ 都能用 `numpy.load(path, allow_pickle=False)` 读取。`x` 是按原子顺序的请求坐标（Å），`forces` 是原始力（eV/Å），`energy` 是 TOTEN（eV），`kind` 标记请求类型，`scf` 和 `seconds` 是逐帧 SCF 轮数与 LOOP+ 秒数。`mode` 是去平移坐标中的末模型方向，`k` 和 `fmax` 是复测曲率和末中心最大力。逐帧核对表见 [O50 精修](o50_refine.csv)和 [O74](o74_c.csv)。

## 真实计算对照

两组各有 115 个原子，固定晶胞，原子全部可动。同一组 A 与 C 沿用相同初猜坐标。A 为带初始轴的 VASP 原生 Dimer，C 为两方向初始化的 Scheme C。四项都达到最大原子力 0.020 eV/Å 阈值。

| 体系 | 方法 | MPI 进程 | 求力 | SCF | 累计 VASP 用时 | 节点小时 |
|---|---|---:|---:|---:|---:|---:|
| O50 | A | 32 | 557 | 7,974 | 20:50:13 | 20.84 |
| O50 | C | 32 | 35 | 761 | 约 02:05:26 | 约 2.09 |
| O74 | A | 64 | 384 | 5,261 | 07:21:39 | 14.72 |
| O74 | C | 32 | 27 | 496 | 01:22:05 | 1.37 |

CSV 与结构文件使用案例标签替代调度作业号。历史计算使用 VASP 5.4.4 Gamma，每节点 32 个进程。VASP 总用时取 Elapsed time，O50 复用的中心用首帧 LOOP+ 分摊。表中包含初始化和复测，排队与段间停顿不计。回放中的 `cumulative_eval_s` 统一取逐帧 LOOP+，O50 合计 7,482.3957 秒，O74 合计 4,918.9458 秒，和表中的整次进程用时口径不同。

两组 A 合计 941 次求力，C 合计 62 次。O74 A 用两个节点，自动 NBANDS 为 368，C 用一个节点，NBANDS 为 364。历史 C 在一段内复用 VASP 会话，工具自带的文件后端则每点单独启动。两组数据可以比较这次实际成本。Dimer 的记录为汇总值，回放脚本只复核 C。两例无法预测其他后端的提速或跨反应成功率。

A 与 C 的末结构按相同原子身份、周期最近镜像计算，全体系 RMSD 分别为 0.0141 和 0.0202 Å，方向绝对内积分别为 0.99874 和 0.99726。以上证据支持每组到达同一目标鞍点附近。`candidate_unverified` 表示中心力达标且末次方向有负曲率。一阶鞍点和反应归属还要用频率、振型与两侧松弛独立检验。

## 换用自己的输入

1. 从[几何指南](GEOMETRY.md)确定两个探针、原子编号和先验。先核对 `check` 输出的原始距离和键长导数。固定原子和变胞暂不支持。
2. [ASE、回调或外部请求](RUNNING.md)均可用。要接真实 VASP，按[单点](VASP.md)或[常驻交互](INTERACTIVE.md)说明准备自有模板和同步命令。工具不包含电子程序、赝势或登录配置。`case.json` 的 external 模式会等待人工提供结果，回放请使用上面的脚本。
3. 可先用 `python -m scheme_c run job.json runs/test --max-calls 5` 检查五点初始化。若返回 `budget`（退出码 3），查看 `run.json` 中的初始投影曲率和电子记录，再用 `python -m scheme_c run job.json runs/test --resume --max-calls 100` 接着跑。若返回 `needs_reconciliation`（退出码 4），先核实未决请求，勿重复求力。
4. 建议试用时记录计算器、初猜、探针、停止原因、求力总次数和独立验证结果。对未命中目标或中途停止的情况也保留原始记录。
