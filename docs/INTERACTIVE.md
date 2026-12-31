# 常驻 VASP 求力

适用于已经验证支持标准输入握手的 VASP 和 MPI 启动器。一个 Python 控制器驱动一个同步启动的 VASP 会话，逐次传入新坐标。新启动器或新编译版本先做授权范围内的小规模协议和电子态比对。未经验证时可选[独立单点](VASP.md)。两种后端使用同一套几何、探针和优化器。它们的电子初猜、迭代次数和可达电子分支可能不同。

[O50 完整 JSON 示例](../examples/o50/interactive.json)仅配有几何文件。实机证据与分段限制见[会话和接力](SESSIONS.md)。

## 配置

在 `job.json` 里保留本体系的 `probes`、`prior`、`track`、`controls`，删除顶层 `structure` 和 `format`，将求力部分设为以下形式。命令仅示意。替换为已核实、能将 stdin 送达主进程并原样输出提示的同步命令。不得填入异步调度命令。

~~~json
{
  "backend": {
    "type": "vasp_interactive",
    "template": "template",
    "command": ["mpirun", "-np", "8", "-s", "0", "/path/to/vasp_gam"],
    "timeout": 3600
  },
  "controls": {"ftol": 0.02, "max_calls": 100, "require_info": true}
}
~~~

`timeout` 是每帧的结果等待秒数，默认 3600。输入目录沿用 [VASP 单点模板](VASP.md) 的元素、晶胞、POTCAR、KPOINTS 和 `extra_files` 约定。原始文件不改动。POSCAR 只放初猜，含方向块、选择性动力学、非零或 NaN 速度的原件须先核实，另存纯坐标副本后读回逐原子比较。不要丢掉物理上需要的约束。

### 交互控制

在经审查的电子设置副本中明确交互控制。以下示例沿用历史 5.4.4 的控制方式，按目标构建实测调整。`NSW` 至少覆盖本次调用可能发出的新请求。它不代表授权预算。

~~~text
INTERACTIVE = .TRUE.
IBRION = -1
NSW = 100
EDIFFG = 0
POTIM = 0
ISIF = 2
IWAVPR = 11
~~~

`IBRION` 在此接口可为 −1 或 11，实际 OUTCAR 也会核对。只支持固定晶胞，`ISIF` 限 0、1、2。不要在同一输入开启原生 Dimer、NEB、离子优化、非自洽求力等。`ISPIN`、`MAGMOM`、`NUPDOWN`、电荷、方法、核数和命令按本次体系选择。程序不会替你改写 INCAR 或自动从旧案例推断电子态。

- 支持 `ISPIN=1` 或共线 `ISPIN=2`。可固定或不固定总磁矩。显式 `MAGMOM` 按原子数核对，允许 `n*值` 和单个数混合。暂不支持 SOC、非共线和复杂的多行磁矩语法。
- 每帧核对 OUTCAR 的实际设置与 OSZICAR 总磁矩。共线计算保留打印的局域磁矩，若需要，可在 `backend` 添加 `"moment_ranges": {"3": [0.3, 1.2], "8": [-1.2, -0.3]}`。键为从 1 开始的原子编号，区间对应投影磁矩表的 tot 列，单位为 μB。范围应来自已确认的本体系电子分支。启用时必须输出对应表格，缺表或越界则停止。未配置时不强加局域磁矩阈值。
- `electronic_ok` 只涵盖基础电子收敛、已声明的检查和数据一致性。总磁矩不变仍可能有局域翻转。旧实验中仅适于裸 Cu 的带边序号、零局域磁矩、网格和漂移阈值没有推广为普遍判据。按任务另外核查带占据、电子分支、力噪声和具体可执行文件。

## 检查和执行

在工具根目录使用带绝对路径的案例配置。新建分段示例为五点，后续上限为本阶段累计 100 次。`run` 和 `refine` 会真的启动求力，须有相应计算授权和已分配资源。调度只启动一个 Python 控制器。

~~~sh
python -B -m scheme_c check job.json --geometry-only
python -B -m scheme_c check job.json
python -B -m scheme_c run job.json run-01 --max-calls 5
python -B -m scheme_c status run-01
python -B -m scheme_c run job.json run-01 --resume --max-calls 100
~~~

带元素行的 POSCAR 可在缺 POTCAR 时先做几何检查。完整 `check` 读取模板和控制参数，但不测试可执行文件、环境、MPI 握手或计算收敛。检查拟执行命令的实际预算与 `NSW`。`--resume` 只重放已确认记录，在首次新增请求启动新会话，用该请求的坐标写 POSCAR。同阶段不替换模板、方法或执行命令。`refine` 的首个新点可能是试步。细节见[恢复与精修](RUNNING.md)。

## 逐帧与收尾证据

1.2.0 可识别 OSZICAR 中与 `DAV:`、`SDA:`、`CGA:` 混排的无冒号 `trl` 记录。仅在行首标签后有整数步号及合法数值能量时计入。帧内步号须从 1 连续递增，且与 OUTCAR 相符。跳号、重复和帧结束后多出的记录仍会导致核验失败。此修复不改 INCAR、波函数继承或已存的未决记录。[离线核验](RECOVERY.md)覆盖了实际首帧和模拟多帧。

每个会话使用 `calls/session-*/`。首帧读取 POSCAR，以后每次只发送按原顺序排列的 N 行分数坐标和空行。要求 stdout 出现 `POSITIONS: reading from stdin` 和下一帧的 `POSITIONS: read from stdin`。OUTCAR、OSZICAR 和 stdout 均须在等待输入时可见。检查 SCF 顺序、末轮 EDIFF、离子 TOTEN、元素与计数、晶胞及每个原子的周期位置。回传 eV 与 eV/Å 原始力。

预算用尽、计划暂停或候选末次复测时，若未达 NSW，在该帧电子迭代开始后请求 LSTOP。末帧核实后关闭输入，不补发坐标。核验退出码、计时、力块、电子迭代和 LOOP+ 数量后才确认末帧。若优化器因实测曲率等事先无法预知的原因停止，终止本次启动器，保留科学停止原因并将会话标为未正常收尾。核查 MPI 子进程和调度器终态后再决定下一步。

查看 `summary.json`、`points.json` 和会话目录内的 `session.json`、`vasp.log`、`mpi.err`、OUTCAR、OSZICAR。异常返回的 `needs_reconciliation` 对应未决请求。先查原回执和进程，不自动重试或转用单点。`complete=true` 只表示该求力会话完成。候选仍要独立定阶、检查振型和双向连接。

[实现](../scheme_c/interactive.py) · [模拟进程测试](../tests/test_interactive.py) · [验证记录](VALIDATION.md)
