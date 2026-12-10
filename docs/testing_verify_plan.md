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
| T2.1 | 子集数量正确 | `python scripts/check_subset.py` | 对每个 N，加载到的 episode 数 = N |
| T2.2 | 子集是前 N 条 | 同上 | episode index 正好是 `0..N-1` |
| T2.3 | 嵌套成立 | 同上 | 子集 10 ⊂ 子集 50 ⊂ 子集 100（扩展实验时包括 25 和 200） |
| T2.4 | N 不超过数据集大小 | 同上 | 最大的 N ≤ 数据集总 episode 数；否则报错，不静默截断 |
| T2.5 | 命令生成正确 | `python scripts/run_experiments.py --dry-run` | 共打印 9 组（或 15 组）命令；run_id、种子、episode 列表逐个核对；评估种子全部为 1000 |
| T2.6 | 训练确实只用了子集 | 冒烟测试后查看 `train.log` 或 `train_config.json` | 日志中的 episode 数 / 帧数与 `subset_info.csv` 一致 |
| T2.7 | 留出集不相交 | `check_subset.py` | episode 200–205 不出现在任何训练子集中 |
| T2.8 | 日志解析正确 | 对冒烟测试的 `train.log` 运行 `parse_logs.py` | 行数 = `steps / log_freq`（±1）；step 单调递增；loss 无 NaN；随机抽 2 行与原始日志手工核对 |
| T2.9 | 汇总可重建、幂等 | 删除 `results.csv`、`episodes.csv` 后运行两次 `aggregate.py` | 两次输出逐字节相同；`episodes.csv` 行数 = 50 × 完成的 run 数 |
| T2.10 | 逐回合与汇总一致 | 对每个 run，用 `episodes.csv` 重算成功率和平均最大奖励 | 与 `eval_info.json` 的 `aggregated` 完全相同 |

## T3. 端到端冒烟测试（决策门 G1）

`python scripts/run_experiments.py --smoke`（N=10、200 步、评估 5 回合）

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

## T4. 评估可信度检查（第一个正式 run 完成后）

| 编号 | 检查 | 方法 | 通过标准 |
|---|---|---|---|
| T4.1 | 训练收敛 | 查看 `n10_s1/train.log` 的 loss | 整体下降，没有 NaN |
| T4.2 | 评估是确定的 | 对 `n10_s1` 的 checkpoint 用种子 1000 再评估一次（输出到临时目录） | 两次的 `pc_success` 和 `avg_max_reward` 完全相同（如果不同，记录差异大小，写进局限性） |
| T4.3 | 评估起始状态相同 | `eval_info.json` 不保存每回合种子（只有按回合顺序的列表），所以对比两个不同 run 的前 10 个评估视频的首帧 | 首帧逐一相同（源码 `lerobot_eval.py` 第 583 行：第 i 回合 = `start_seed + i`） |
| T4.3b | 离线误差合理 | 查看 `n10_s1/val_curve.csv` | 8 行（5k…40k）；数值有限；`train_l1` ≤ `val_l1`（通常如此）。注意：不要与训练日志的 `l1_loss` 比较（口径不同，见实现计划 4.4） |
| T4.4 | 训练种子确实起作用 | 等 `n10_s2` 完成后对比 `n10_s1` | 两者的 loss 曲线不完全相同 |
| T4.5 | 回合数正确 | `eval_info.json` 中逐回合记录的条数 | = 50 |
| T4.6 | 机会水平基线 | `python scripts/chance_baseline.py`：用与 `lerobot-eval` **相同的种子方式**，对 50 个评估起始位置分别跑"随机动作"和"原地不动"两种策略 | 得到两种基线的成功率和 `avg_max_reward`，写入 `outputs/chance_baseline.csv`；报告的图中画为参考线 |

**如何判断"学到了东西"：** 不能只看成功率是否大于 0。要满足两条：(1) 指标**明显高于机会水平基线**，即 3 个种子的均值减去标准差仍高于基线；(2) 成功率在 50 回合中只有 1–2 次成功（2–4%）时，只能说"偶尔成功"，不能说"学会了"。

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
| T6.3 | 设置一致 | 所有行的 `steps`、`batch_size`、`eval_episodes`、`eval_seed`、`n_action_steps`、`lerobot_version` 都相同 |
| T6.4 | 与原始文件一致 | 随机抽 2 行，与对应的 `eval_info.json` 手工核对 |
| T6.5 | 统计正确 | 对一个 N 手算均值和样本标准差，与 `summary.csv` 一致 |
| T6.6 | 代码版本一致 | 所有行的 `git_commit` 相同且 `git_dirty = false` |
| T6.7 | 配对前提成立 | `episodes.csv` 中每个 run 的 `env_seed` 集合都是 1000–1049 |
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
