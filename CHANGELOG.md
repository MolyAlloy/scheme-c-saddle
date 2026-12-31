# 版本记录

## 1.2.0 · 2026-12-31

- 常驻接口识别 OSZICAR 中无冒号的 `trl` 电子步。保留 OUTCAR 逐步比对、电子收敛、磁矩、几何和末帧检查。
- `extra_probe_pairs` 控制初始化时的双侧残差补测。`recovery_calls` 控制优化中的提前复测、固定中心的负模恢复与连续拒步后的有限重试。两者默认均为 0。
- 增加诊断、计数和中断续算测试。新增 `examples/replay_full.py --adaptive` 和 `examples/recovery_benchmark.py --stress`，详见[验证结果与反例](docs/RECOVERY.md)。

## 1.1.0 · 2026-12-29

与 1.0.0 源码逐文件比较，`core.py` 和 `geometry.py` 保持一致。变更集中在 VASP 接口、输入检查、请求记录与会话生命周期。

- 新增 [`vasp_interactive`](docs/INTERACTIVE.md)。同次调用内复用进程，逐帧核实请求、元素顺序、晶胞、坐标、电子收敛、磁矩、能量和力。预算、暂停和末次复测可触发计划收尾。
- 新增 `check --geometry-only`。允许在没有 POTCAR 时从带元素行的 POSCAR 检查几何、探针和先验，并列出未检查的项目。
- 调整 POSCAR 头部与尾部检查。独立单点拒绝 `IBRION=11`，避免把交互模式当作单点。两种后端共用模板与部分解析逻辑。
- 请求记录支持交互帧编号与末帧标记。重放已确认点时不启动或推进电子程序。汇总增加会话状态。
- 增加交互子进程与纯几何测试。离线测试从 45 项增至 57 项。

### 仓库整理 · 2026-12-30

核心 Python 包与 1.1.0 wheel 中的 12 个模块保持一致。整理工作没有改变数值算法或版本号。

- 将 1.0.0 完整案例包的 O50 精修和 O74 历史数据、回放器、成本表与结构对照接入 1.1.0，并重跑[离线验证](docs/VALIDATION.md)。
- 增加[物理参数说明](docs/PHYSICS.md)、[前人工作与引用](docs/REFERENCES.md)、[Sella 逐式比较](docs/SELLA.md)和[可执行的公式对照](examples/compare_updates.py)。
- 增加常驻交互 JSON 和两种 VASP 配置共用的纯几何模板。历史作业编号替换为案例标签，结构坐标保持不变。
- [分段实测记录](docs/SESSIONS.md)来自另有收尾补丁的站点副本。站点特定调度、登录配置和原始作业目录不属于本版 Python 包。

## 1.0.0

双探针初始化、条件刚度补全、整列锁定、约化阻尼 BFGS、P-RFO、定期复测、续算与精修。支持 Python 回调、ASE、命令、外部回执与 VASP 独立单点。
