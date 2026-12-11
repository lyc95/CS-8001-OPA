# 测试与验证计划（Testing & Verification Plan）

> 本文件定义**怎样确认代码是对的、实验是可信的**。每项检查都有编号，方便在报告和提交前逐项勾选。
>
> 相关文档：[implementation_plan.md](implementation_plan.md) · [output_data_plan.md](output_data_plan.md)

总原则：**先证明流程正确，再花算力。** 正式实验之前的检查（T1–T3）全部通过后，才能启动 9 次正式实验。

## T1. 环境检查（安装后立即做）

> T1.1–T1.3 和 T1.6 已包含在 [environment_setup.md](environment_setup.md) 的 E3–E7 中，那里通过了就算通过。T1.4 和 T1.5 在 E7 之后做。

| 编号 | 检查 | 命令 / 方法 | 通过标准 |
|---|---|---|---|
| T1.1 | GPU 可用 | `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"` | `True` 且显示 RTX 4070 SUPER |
| T1.2 | LeRobot 可用 | `lerobot-train --help`、`lerobot-eval --help` | 能打印帮助信息 |
| T1.3 | PushT 环境可创建 | `python -c "import gymnasium as gym, gym_pusht; e=gym.make('gym_pusht/PushT-v0'); print(e.reset(seed=0)[0].keys() if isinstance(e.reset(seed=0)[0], dict) else 'ok')"` | 无报错 |
| T1.4 | CLI 参数存在 | 在 `--help` 输出里逐个查找实现计划 4.2 节命令模板中的参数（`dataset.episodes`、`policy.n_action_steps`、`env_eval_freq`、`log_freq`、`save_freq`、`num_workers`、`eval.n_episodes`、`eval.batch_size`、`seed` 等） | 全部存在；不存在的参数在实现计划里改正，并记入变更记录。（已根据源码改正 `eval_freq` → `env_eval_freq`、删除 `wandb.enable`） |
| T1.5 | ACT 默认值核对 | 查看 `--help` 或源码中的 ACTConfig | 记录 `chunk_size`、`n_action_steps`、学习率、`kl_weight` 等默认值到 `outputs/env_info.json`（方法部分的超参数表从这里取） |
| T1.6 | 版本记录 | `python scripts/collect_env.py` | 生成 `env_info.json` 和 `pip_freeze.txt` |

## T2. 组件检查（写完脚本后）

| 编号 | 检查 | 方法 | 通过标准 |
|---|---|---|---|
| T2.1 | 子集数量正确 | `python scripts/check_subset.py` | 对每个 (N, 种子)，加载到的 episode 数 = N |
| T2.2 | 子集来自随机排列 | 同上 | 每个 (N, s) 的编号 = `perm_s[:N]`；独立重算两次结果相同（固定 rng 种子） |
| T2.3 | 同一种子内嵌套 | 同上 | 对每个种子：子集 10 ⊂ 25 ⊂ 50 ⊂ 100 ⊂ 196 |
| T2.3b | 不同种子抽到不同示范 | 同上 | N < 196 时，3 个种子的子集两两不同；打印两两重叠数（N=10 时预期很小） |
| T2.4 | N 不超过训练池大小 | 同上 | 最大的 N ≤ 196；否则报错，不静默截断 |
| T2.5 | 命令生成正确 | `python scripts/run_experiments.py --dry-run` | 共 9 组（或 15 组）；每组 1 条训练命令 + 6 条评估命令；episode 列表与 `subset_info` 一致；评估种子为 1000（test）/ 2000（select），回合数 200 / 50，checkpoint 为 10k / 20k / 40k |
| T2.6 | 训练确实只用了子集 | 冒烟测试后查看 `train.log` | 日志中的 episode 数 / 帧数与 `subset_info.csv` 中该 (N, 种子) 一致 |
| T2.7 | 留出集不相交 | `check_subset.py` | 10 条留出示范不出现在任何训练子集中；`offline_val.py` 用的留出集编号与 `manifest.json` 相同 |
| T2.8 | 日志解析正确 | 对冒烟测试的 `train.log` 运行 `parse_logs.py` | 行数 = `steps / log_freq`（±1）；step 单调递增；loss 无 NaN；随机抽 2 行与原始日志手工核对 |
| T2.9 | 汇总可重建、幂等 | 删除汇总表后运行两次 `aggregate.py` | 两次输出逐字节相同；`episodes.csv` 行数 = 每 run 的评估回合总数（正式实验 750）× 完成的 run 数 |
| T2.10 | 逐回合与汇总一致 | 对每个 run × checkpoint × 评估集，用 `episodes.csv` 重算成功率和平均最大奖励 | 与对应 `eval_info.json` 的 `overall` 完全相同；`results.csv` 主结果列 = `checkpoint_results.csv` 中 40k / test 那一行 |
| T2.11 | 最佳 checkpoint 选择正确 | 手算一个 run 的 `best_step` | 只用选择集决定，平局规则与预注册 5.3 一致 |

## T3. 端到端冒烟测试（决策门 G1）

`python scripts/run_experiments.py --smoke`（N=10、200 步；checkpoint 100、200 各评估测试集 5 回合、选择集 3 回合）

| 编号 | 检查 | 通过标准 |
|---|---|---|
| T3.1 | 流程跑通 | `outputs/smoke_test/results.csv`（由 aggregate 生成）有 1 行，`status = ok` |
| T3.2 | 产物齐全 | 有 `manifest.json`、`train.log`、`train_curve.csv`、`eval.log`、`eval_info.json`、`val_curve.csv`、`metrics.json`、`DONE`；checkpoint 在预期的每个保存步数都存在 |
| T3.2b | 评估视频 | `eval/videos/` 中有渲染的回合视频，能打开 | 能看到策略在推积木 |
| T3.2c | checkpoint 大小 | 记录单个 checkpoint 的大小，乘以 4 × 15 估算总占用 | 总占用 < D 盘可用空间的一半 |
| T3.2d | GPU 确实在用 | 训练时另开终端运行 `nvidia-smi` | GPU 利用率明显 > 0，显存被 python 进程占用 |
| T3.3 | 数值合理 | `pc_success` 在 [0, 100]，`avg_max_reward` 在 [0, 1]，评估回合数 = 5 |
| T3.4 | 断点续跑 | 再运行一次同样的命令 → 立即跳过，csv 仍然只有 1 行 |
| T3.5 | 中断恢复 | 训练中途手动 Ctrl+C，再运行 → 该 run 被清理并重跑，csv 无重复行 |
| T3.6 | 失败不中断循环 | 用 `--only` 故意传一个错误参数（如不存在的 checkpoint 路径）→ 产生 `ERROR.txt`，脚本正常退出并列出失败的 run |
| T3.7 | 观测类型 | 查看 `train_config.json` 里的 `obs_type` 并记录 | 已记录 |
| T3.8 | 计时 | 记录 200 步的训练时间和 5 回合的评估时间，按比例推算单次 20k 步 + 50 回合的时间 T | T 已写入实现计划的变更记录（决策门 G2/G3） |
| T3.9 | 只重做评估 | 冒烟 run 完成后删除 `DONE` 和一次评估的输出，再运行 | 不重新训练（`train_raw.log` 的修改时间不变）；评估结果与之前逐字节相同 |
| T3.10 | 评估失败不丢训练 | 评估阶段中途强制结束 → 再运行 | 有 `TRAINED` 的 run 只重做评估；没有 `TRAINED` 的 run 重新训练 |
| T3.11 | 并行不影响结果 | 用 `--smoke` 跑两个 run（并行）和 `--serial` 各一次 | 两种方式的 `episodes.csv`、`val_curves.csv` 逐字节相同 |
| T3.12 | 并行开销 | 并行时（训练第 2 个 run、同时评估第 1 个）记录训练每步耗时和评估每回合耗时，与单独运行比较 | 记录两项的变慢比例；按实测值重算 15 个 run 的总时间，写入变更记录（决策门 G3b） |

## T4. 评估可信度检查（第一个正式 run 完成后）

| 编号 | 检查 | 方法 | 通过标准 |
|---|---|---|---|
| T4.1 | 训练收敛 | 查看 `n10_s1/train.log` 的 loss | 整体下降，没有 NaN |
| T4.2 | 评估是确定的 | 对 `n10_s1` 的 checkpoint 用种子 1000 再评估一次（输出到临时目录） | 两次的 `pc_success` 和 `avg_max_reward` 完全相同（如果不同，记录差异大小，写进局限性） |
| T4.3 | 评估起始状态相同 | `eval_info.json` 不保存每回合种子（只有按回合顺序的列表），所以对比两个不同 run 的前 10 个评估视频的首帧 | 首帧逐一相同（源码 `lerobot_eval.py` 第 583 行：第 i 回合 = `start_seed + i`） |
| T4.3b | 离线误差合理 | 查看 `n10_s1/val_curve.csv` | 8 行（5k…40k）；数值有限；`train_l1` ≤ `val_l1`（通常如此）。注意：不要与训练日志的 `l1_loss` 比较（口径不同，见实现计划 4.4） |
| T4.4 | 训练种子确实起作用 | 等 `n10_s2` 完成后对比 `n10_s1` | 两者的 loss 曲线不完全相同 |
| T4.5 | 回合数正确 | 各 `eval_info.json` 中逐回合记录的条数 | 测试集 = 200，选择集 = 50，每个 run 6 个评估目录 |
| T4.6 | 机会水平基线 | `python scripts/chance_baseline.py`：用与 `lerobot-eval` **相同的种子方式**，对测试集的 200 个起始位置分别跑"随机动作"和"原地不动"两种策略 | 得到两种基线的成功率和 `avg_max_reward`，写入 `outputs/chance_baseline.csv`；报告的图中画为参考线 |
| T4.7 | 测试集与选择集不重叠 | 比较两组起始状态的初始奖励 | 环境种子 1000–1199 与 2000–2049 不相交（由构造保证）；记录两组初始奖励分布 |

**如何判断"学到了东西"：** 不能只看成功率是否大于 0。要满足两条：(1) 指标**明显高于机会水平基线**，即 3 个种子的均值减去标准差仍高于基线；(2) 成功率在 200 回合中只有个位数次成功（< 5%）时，只能说"偶尔成功"，不能说"学会了"。

> **E6 后的预测量结果（2026-12-10，种子方式为第 i 回合用 1000 + i，已在 LeRobot 源码中确认，与 `lerobot-eval` 一致）：** 随机动作成功率 0%，`avg_max_reward` = 0.093（单回合最高 0.55）；原地不动成功率 0%，`avg_max_reward` = 0.049；50 个起始位置的初始奖励均值 0.047，最高 0.46，没有一个起始位置接近成功。结论：**成功率的机会水平是 0，但 `avg_max_reward` 的机会水平约为 0.05–0.09，不是 0。**

## T5. 异常处理流程（成功率全为 0 或结果可疑时）

按以下顺序排查，**每个问题最多 2 小时**：

1. 打开评估视频（如有），看策略是在乱动、不动，还是推了但没推到位。
2. 检查动作尺度：策略输出的动作范围与数据集中的动作范围是否一致。
3. 检查评估和训练使用的观测预处理是否相同（`obs_type`、图像尺寸、归一化）。
4. 看 `avg_max_reward`：如果覆盖率明显大于 0 且随 N 上升，说明流程没问题，只是门槛太高 → 以覆盖率为主要分析对象，如实写进报告。
5. 如果覆盖率也接近 0：检查 loss 是否已经下降。loss 正常但覆盖率为 0，说明是评估配置问题，不是策略问题。

**禁止：** 看到结果后再修改 `n_action_steps`、训练步数等固定设置去"救"结果。如果确实发现配置错误，必须修正后**全部重跑**，并在实现计划的变更记录里写明。

## T6. 结果完整性检查（画图前）

| 编号 | 检查 | 通过标准 |
|---|---|---|
| T6.1 | 覆盖完整 | 每个 N 都有 3 个 `status = ok` 的种子 |
| T6.2 | 无重复 | `results.csv` 中 `run_id` 唯一 |
| T6.3 | 设置一致 | 所有行的 `steps`、`batch_size`、`eval_episodes`、`eval_seed`、`n_action_steps`、`lerobot_version` 都相同；每个 run 在 `checkpoint_results.csv` 中都有 6 行 |
| T6.4 | 与原始文件一致 | 随机抽 2 行，与对应的 `eval_info.json` 手工核对 |
| T6.5 | 统计正确 | 对一个 N 手算均值和样本标准差，与 `summary.csv` 一致 |
| T6.6 | 代码版本一致 | 所有行的 `git_commit` 相同且 `git_dirty = false` |
| T6.7 | 配对前提成立 | `episodes.csv` 中每个 run 每个 checkpoint 的测试集 `env_seed` 集合都是 1000–1199，选择集都是 2000–2049 |
| T6.10 | 预注册先于结果 | `git log docs/preregistration.md` 的提交早于所有 run 的 `started_at`，且所有 run 的 `git_commit` 包含该提交；偏离记录已填写（如有） |
| T6.8 | bootstrap 稳定 | 用两个不同的 bootstrap 随机种子运行 `analyze.py` | 95% 区间端点相差 < 1 个百分点 |
| T6.9 | 覆盖检查表 | 对照 output_data_plan.md 第 1 节，逐行确认每个报告问题都有对应的数据和图表 | 全部有 |

## T7. 可复现性检查（提交前）

| 编号 | 检查 | 方法 | 通过标准 |
|---|---|---|---|
| T7.1 | 全新克隆能跑 | 在新目录 `git clone` 仓库，**只照着 README** 建新的 conda 环境并运行 `--smoke` | 冒烟测试通过 |
| T7.2 | 只用日志就能重建报告数据 | 在新克隆中（没有 checkpoint 和视频）删除 `outputs/` 下所有派生文件，只保留 `runs/*/` 的日志和 json，依次运行 `aggregate.py → analyze.py → plot_results.py` | `report_numbers.json`、`summary.*` 与提交的版本逐字节相同；图表内容相同 |
| T7.3 | 版本一致 | 新环境的 `pip show torch lerobot` 与 `env_info.json` 一致 | 一致，或在 README 中注明差异 |
| T7.4 | 报告数字与数据一致 | 报告正文和表格中的每个数字都能在 `report_numbers.json` 或 `summary.csv` 中找到 | 全部一致 |

## 检查结果记录

> **2026-12-10 设计修订后需要重做的检查**（见实现计划变更记录第一行）：T2.1–T2.7（子集改为随机排列）、T2.9–T2.11、T3.1–T3.4 和 T3.9–T3.12（流程改为两阶段并行）、T4.6（基线改为 200 个起始状态）、可复现性。下表中这些编号在修订前的"通过"记录只对旧设计有效，修订后的结果追加在表末。仍然有效的：T1 全部、T2.8、T3.2b–T3.2d、T3.5–T3.8、T4.2、T4.3、offline_val 的公式核对。

| 编号 | 日期 | 结果 | 备注 |
|---|---|---|---|
| T1.1–T1.3、T1.6 | 2026-12-10 | 通过 | 见 environment_setup.md E3–E7（T1.6 的 `collect_env.py` 待写代码时完成） |
| T1.4 | 2026-12-10 | 通过 | `lerobot-train`：`dataset.repo_id`、`dataset.episodes`（`list[int]`）、`dataset.video_backend`、`policy.type`、`env.type`、`seed`、`steps`、`batch_size`、`num_workers`（默认 4）、`log_freq`（默认 200）、`save_freq`、`env_eval_freq`（默认 20000）、`output_dir`、`trackio.enable` 均存在；加 `--policy.type=act` 后 `policy.n_action_steps`、`policy.device`、`policy.push_to_hub` 均存在。`lerobot-eval`：`env.type`、`eval.n_episodes`、`eval.batch_size`、`seed`、`output_dir` 存在；`policy.path` 由解析器的 path 机制处理（`configs/eval.py` 第 49 行），不出现在 help 中 |
| T1.5 | 2026-12-10 | 通过 | 默认值已记入实现计划 2.1 节。要点：`chunk_size` = `n_action_steps` = 100；`push_to_hub` 默认 True；AdamW 学习率 1e-5 恒定、无调度器 |
| T1.6 | 2026-12-10 | 通过 | `collect_env.py` 生成 `outputs/env_info.json`（含 ACT 全部默认值）和 `pip_freeze.txt`。正式实验前要在提交代码后重新运行一次，让其中的 git 状态为干净 |
| T2.1–T2.4、T2.7 | 2026-12-10 | 通过 | `check_subset.py`：N = 10/25/50/100/200 的 episode 数、编号 0..N-1、帧数（1347/3172/6235/11844/24892）、嵌套关系都正确；留出集 200–205（758 帧）与所有子集不相交 |
| T2.5 | 2026-12-10 | 通过 | `--dry-run`：核心 9 个、加扩展 15 个，按种子优先排序；命令中种子、episode 列表、评估种子 1000 正确 |
| T2.8 | 2026-12-10 | 部分通过 | 用模拟日志测试：30 行正确解析、列名正确、行数不符时报错。**真实日志格式待冒烟测试确认** |
| T2.9 | 2026-12-10 | 部分通过 | 空目录上运行 `aggregate.py` 正常输出表头；有数据时的幂等性待冒烟测试后确认 |
| T4.6 | 2026-12-10 | 通过 | `chance_baseline.py`：随机动作 0% / 0.0934，原地不动 0% / 0.0486，与预测量一致 |
| T2.8 | 2026-12-10 | 通过 | 真实日志：每行格式为 `step:20 smpl:160 ep:1 epch:0.12 loss:… grdn:… lr:… data_s:… prep_s:… updt_s:… step_s:… smp/s:… mem_gb:… l1_loss:… kld_loss:…`，10 行全部解析，行数校验通过 |
| T2.9、T2.10 | 2026-12-10 | 通过 | 删除汇总表后重建两次，哈希相同；由 `episodes.csv` 重算的成功率和平均最大奖励与 `eval_info.json` 完全一致 |
| T3.1–T3.3 | 2026-12-10 | 通过 | 冒烟测试（N=10、200 步、评估 5 回合）成功；产物齐全；checkpoint 000100、000200 都在；数值在合理范围（成功率 0%，平均最大奖励 0.085，与 10 条示范、200 步的预期一致） |
| T3.2b | 2026-12-10 | 通过 | 5 个评估视频（约 19 KB/个）已生成，路径写入 `episodes.csv` |
| T3.2c | 2026-12-10 | 通过 | 单个 checkpoint 590.8 MB；40k 步时 15 个 run × 8 个 ≈ 69 GB < D 盘可用空间的一半 |
| T3.2d | 2026-12-10 | 通过 | 训练期间 `nvidia-smi` 最高利用率 66%、显存 2.25 GB；日志中 `mem_gb` 约 0.95–0.99 |
| T3.4 | 2026-12-10 | 通过 | 再次运行直接跳过，`results.csv` 仍为 1 行 |
| T3.5 | 2026-12-10 | 通过 | 训练 25 秒后强制结束整个进程树 → 无 `DONE`；再次运行自动删除并重跑，结果 1 行、无重复 |
| T3.6 | 2026-12-10 | 通过 | 第一次冒烟测试评估失败（forkserver）：生成 `ERROR.txt`，循环正常结束，`aggregate` 把它记为 `failed` |
| T3.7 | 2026-12-10 | 通过 | `obs_type = pixels_agent_pos`（来自 `train_config.json`） |
| T3.8 | 2026-12-10 | 通过 | 见实现计划变更记录中的计时与 G2/G3 结论 |
| T4.2 | 2026-12-10 | 通过（提前完成） | GPU 评估不可复现；改为 CPU 评估后，同一模型两次评估逐位相同 |
| T4.3 | 2026-12-10 | 通过（提前完成） | 评估第 0–4 回合的初始状态与 `chance_baseline_episodes.csv` 中种子 1000–1004 的初始奖励完全一致（如 0.016161…、0、…），确认第 i 回合 = 种子 1000 + i |
| 可复现性 | 2026-12-10 | 通过 | 两次完整冒烟测试：模型权重哈希、训练 loss、`episodes.csv` 逐字节相同 |
| offline_val | 2026-12-10 | 通过 | 冒烟测试模型：留出集 758 帧、训练帧 1,347 帧；手算误差与 `ACTPolicy.forward` 的 `l1_loss` 一致（0.845609）；重跑 `val_curve.csv` 逐字节相同；接入流程后 `offline_val_ok = true`，`aggregate` 正确生成 `val_curves.csv` |
| T2.6 | 2026-12-10 | 通过 | 训练日志打印 `dataset.num_frames=1347`、`dataset.num_episodes=10`，与 `subset_info.csv` 一致 |
| 数据评审 | 2026-12-10 | 已修复 | ① 配置文件只在 git 忽略的 `checkpoints/` 中 → 复制到 `runs/*/config/`；② LeRobot 不理会 `TQDM_DISABLE`，进度条使日志膨胀（40k 步约 4 MB）→ 另存去掉进度条的日志，原始日志只留本地；③ 新增 `dataset_episodes.csv`；④ 后台运行时主脚本输出写入 `outputs/run_all.log`。重跑冒烟测试：清理后日志 0 个进度条片段、10 行指标全保留，从原始日志和清理后日志解析出的训练曲线逐字节相同；结果与之前相同（0.085） |
| G1 | 2026-12-10 | 通过 | "训练 → 解析日志 → 评估 → 离线误差 → metrics.json → aggregate" 全流程跑通 |
| **设计修订后** | | | 以下为 2026-12-10 设计修订（随机子集、200 回合、中途评估、并行）之后的结果 |
| T2.1–T2.4、T2.3b、T2.7 | 2026-12-11 | 通过 | `check_subset.py`：留出集 = episode 3、8、15、35、53、61、101、126、167、205（1,310 帧），分散在整个录制顺序上；训练池 196 条。15 个 (N, 种子) 子集的编号、帧数全部正确，同一种子内嵌套，与留出集不相交，重算结果相同。种子间重叠：N=10 时 0–1 条，N=25 时 2–3 条，N=50 时 9–11 条，N=100 时 47–48 条，N=196 时全部相同（按设计）。帧数随种子变化，例如 N=10：1,215 / 1,191 / 1,268 |
| T2.5 | 2026-12-11 | 通过 | `--dry-run --include-extension`：15 个 run，每个 1 条训练命令 + 6 条评估命令（40k→20k→10k，各 test 200 回合种子 1000、select 50 回合种子 2000，`--num-threads 6`）；episode 列表与 `subset_info.csv` 一致 |
| T4.6 | 2026-12-11 | 通过 | 200 个测试起始状态：随机动作成功率 0%、`avg_max_reward` 0.1007；原地不动 0%、0.0738；初始奖励均值 0.073、最高 0.49。机会水平约为 0.07–0.10（比 50 个起始状态时的 0.05–0.09 略高，因为起始状态不同） |
| T3.1–T3.3 | 2026-12-11 | 通过 | 两个 run 的冒烟测试（n10_s1、n10_s2，各 200 步，checkpoint 100、200 各评估 test 5 回合 + select 3 回合）：n10_s1 的评估与 n10_s2 的训练同时进行；产物齐全（`TRAINED`、4 个评估目录与日志、`val_curve.csv`、`config/`、`metrics.json`、`DONE`）；`checkpoint_results.csv` 8 行、`episodes.csv` 32 行 |
| T3.9 | 2026-12-11 | 通过 | 删除 n10_s1 的 `DONE` 和一个评估目录后重跑：只重做评估（训练日志未改动），n10_s2 被跳过；`episodes.csv` 与之前逐字节相同 |
| T3.11 | 2026-12-11 | 通过 | 并行与 `--serial` 两次完整运行：`episodes.csv`、`val_curves.csv`、模型权重逐字节相同 |
| T2.11 | 2026-12-11 | 通过 | n10_s1：两个 checkpoint 选择集成功率都是 0%，按平局规则比较选择集 `avg_max_reward`（100 步 0.142 > 200 步 0.089）→ `best_step = 100`，`pc_success_best` 取 100 步的测试集结果；与手算一致 |
| T3.12 | 2026-12-11 | 通过 | 训练 4,000 步与 200 回合评估同时运行：正常状态下，训练 0.0442 → 0.0512 s/步（×1.16），评估 1.047 → 1.215 s/回合（×1.16，含启动，6 线程）。另外观察到一段约 20 分钟的整机变慢（约 23:45–00:05，单独训练 0.082 s/步、单独评估 1.9 s/回合，重叠时仍是 ×1.16），之后自行恢复；不是电池或电源计划导致（台式机，高性能计划），用户空闲本身也不会触发，原因不明，最可能是同时有其他程序在用 CPU / GPU。评估 6 线程比默认 10 线程慢约 1.3 倍，但评估远短于训练，不影响总时间 |
| 节流修复 | 2026-12-11 | 通过 | 第一次正式启动的训练 0.078 s/步；对该进程关闭 EcoQoS 后立即变为 0.045 s/步，与 T3.12 正常状态一致。修复后的代码在后台重启后的步速见下一行 |
| **正式实验** | 2026-12-11 | | 00:22 启动、08:24 结束，15/15 ok，0 失败、0 重跑；全部在 commit `3caa468`、`git_dirty = false` |
| G4、T4.1、T4.3b、T4.5 | 2026-12-11 | 通过 | n10_s1（01:05 完成）：loss 1.76（1k）→ 0.067（40k），无 NaN；`val_curve.csv` 8 行；6 次评估回合数正确（200 / 50）；`offline_val_ok = true`；与评估并行时 n50_s1 训练 0.052 s/步（与 T3.12 一致） |
| T4.4 | 2026-12-11 | 通过 | n10_s2 的 loss 曲线与 n10_s1 不同（1k 步 1.792 vs 1.764） |
| 计时 | 2026-12-11 | 通过 | 每个 run 训练 30.1–31.7 分钟（第一个无重叠 30.1），评估阶段 11.6–12.8 分钟；总计 8.0 小时（估计 8.8） |
| T6.1–T6.4、T6.6、T6.7 | 2026-12-11 | 通过 | 每个 N 有种子 1、2、3 且全部 ok；`run_id` 唯一；`steps`、`batch_size`、`eval_episodes`、`eval_seed`、`n_action_steps`、`lerobot_version` 全部一致，每个 run 6 行评估；随机抽 n50_s1、n196_s2 与 `eval_info.json` 完全一致；commit 唯一且干净；每个 run × checkpoint 的测试集种子正好 1000–1199、选择集 2000–2049（11,250 行） |
| T6.5 | 2026-12-11 | 通过 | N=50 的三个种子 2.5 / 3.0 / 5.5% → 手算均值 3.6667、样本标准差 1.6073，与 `summary.csv` 一致 |
| T6.8 | 2026-12-11 | 通过 | bootstrap 种子 0 与 1：95% 区间端点最大相差 0.17 个百分点（< 1）；种子 0 重跑 `summary.csv` 逐字节相同 |
| T6.10 | 2026-12-11 | 通过 | `preregistration.md` 于 00:16 提交（`a760ca5`），是实验 commit `3caa468` 的祖先；最早的 run 于 00:22 开始；偏离记录已填写 |
| 图表检查 | 2026-12-11 | 通过 | 11 张图逐张目视检查；修正了 5 处版面问题（端点标签重叠、机会水平标签与数据点重叠、脚注压住坐标轴标题、标题压住 y 轴标签）；按 N 着色用单色序数蓝色梯度（validator 全部通过） |
| **补充实验 S1** | 2026-12-11 | 通过 | 冒烟 n10_s1 从 100 步续训到 200 步：120–200 步的 loss / grad norm / l1_loss 与连续训练逐行相同，200 步权重逐字节相同 → 续训到 80k 等同于连续训练 80k |
| 补充实验流程冒烟 | 2026-12-11 | 通过 | `run_supplement.py` 以冒烟规模（100→200 步）跑完整流程：manifest、续训、`parse_logs --start-step`（步数 120 起）、offline_val、2 次评估、DONE、aggregate 全部正常；200 步测试结果与原冒烟 run 完全相同（0.0% / 0.094767）；`parse_logs.py` 对主实验日志的输出不变 |
| 补充实验 S2、S3 | 2026-12-11 | 通过 | 3/3 ok（19:49–21:30，每个种子续训 30.9–31.1 分钟）；每个 run 8 个 checkpoint、训练日志 400 行从 40,100 步开始、`val_curve.csv` 8 行、4 次评估、种子范围正确（1,500 行）；续训首条 loss 与主实验 40k 衔接；三个 manifest 均为 `89786d7`、`git_dirty = false`；分析 bootstrap 种子 0 / 1 区间端点相差 ≤ 0.2 个百分点 |
