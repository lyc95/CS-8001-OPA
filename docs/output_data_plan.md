# 输出数据计划（Output Data Plan）

> 本文件定义**实验产生哪些文件、放在哪里、每列是什么意思、哪些进 git，以及报告里每个结论用哪份数据支撑**。脚本必须严格按这里的格式输出；画图和写报告只从这些文件读数据。
>
> 相关文档：[implementation_plan.md](implementation_plan.md) · [testing_verify_plan.md](testing_verify_plan.md)

**目标：只看 `outputs/` 就能写出整份报告。** 第 1 节说明报告的每个问题由哪份数据回答；其余各节定义这些数据。

## 1. 报告问题 → 数据 → 图表（覆盖检查表）

| 报告里要回答的问题 | 需要的数据 | 产出 |
|---|---|---|
| Q1：示范从 10 → 50 → 100 条，成功率提高多少？（预注册 H1） | `episodes.csv` 中 `step = 40000`、`eval_set = test` 的回合 | 图 1 主曲线；表 1；`report_numbers.json` 中相邻 N 的配对差值与 95% 区间 |
| Q2：曲线在哪里变平？ | 同上（扩展实验时 5 个 N） | 图 1；相邻 N 差值区间是否包含 0 |
| Q3：数据少时种子间差别是否更大？ | `results.csv`（每 run 一行） | 图 2 种子间标准差 vs N；表 1 |
| 结果是否高于机会水平？ | `chance_baseline.csv` | 图 1 的虚线；`report_numbers.json` 中的判断 |
| 成功率全为 0 时，策略有没有进步？ | `episodes.csv` 的 `max_reward` | 图 1 右栏；图 4 失败模式 |
| 策略失败在哪里？ | `episodes.csv` 的 `max_reward` 分档 + 评估视频 | 图 4 失败模式堆叠条形图；图 6 定性截图 |
| 哪些起始状态更难？ | `episodes.csv`（同一起始状态跨 run）+ `chance_baseline_episodes.csv`（初始奖励） | 图 5 起始状态难度热图 |
| 固定步数是否让小 N 过拟合？（H3） | `train_curves.csv`、`val_curves.csv`、`subset_info.csv` | 图 3 训练/留出误差 vs 步数（按 N 分色）；表 2 等效轮数 |
| 训练步数对成功率的影响（E1） | `checkpoint_results.csv`、`episodes.csv` 中 `step` ∈ {10k, 20k, 40k} 的测试集回合 | 图 7 成功率 vs 步数（按 N 分色） |
| 允许提前停止时能到多少（预注册 5.3） | `checkpoint_results.csv` 的选择集结果 + 测试集结果 | `results.csv` 的 `best_step`、`pc_success_best`；表 1 一列 |
| 离线误差能否预测成功率（E2） | `val_curves.csv` + `checkpoint_results.csv` | 图 8 散点图；Spearman 相关 |
| 需要多少条示范（E3：N₅₀ / N₉₀） | `episodes.csv`（40k、test） | 图 9；`report_numbers.json` 中的 N₅₀、N₉₀ 及区间 |
| 结论是否依赖 0.95 的成功门槛（E4） | `episodes.csv` 的 `max_reward` | 图 10；各门槛下 H1 的配对差值 |
| 采到哪些示范带来多大差异 | `results.csv`（种子间差异已包含子集抽样）、`subset_info.csv`（各种子子集的帧数） | 讨论；图 2 |
| 训练是否正常收敛？ | `train_curves.csv` | 附录图 A1 loss 曲线 |
| 训练成本（时间） | `results.csv` 的 `train_minutes` | 表 1 一列；可复现性说明 |
| 方法部分的所有超参数 | `runs/*/config/train_config.json`、`config.json`、`env_info.json` | 方法表；附录超参数表 |
| 模型参数量 | `runs/*/train.log` 中 LeRobot 打印的 `num_learnable_params` / `num_total_params` | 方法部分 |
| 留出集和各子集是否有代表性 | `dataset_episodes.csv` | 留出集 / 各子集与全体的长度分布对比（附录） |
| 分析方案是否预先确定 | `docs/preregistration.md` 的提交时间、各 run `manifest.json` 的 `git_commit` | 方法部分一句话 + 偏离记录 |
| 可复现性说明 | `env_info.json`、`pip_freeze.txt`、`results.csv` | 见第 8 节 |

## 2. 目录结构

```
outputs/
├── env_info.json                 # 环境、版本、硬件、ACT 默认超参数（collect_env.py）
├── pip_freeze.txt
├── subset_info.csv               # 每个 (N, 种子) 的帧数、等效轮数；留出集信息（check_subset.py）
├── dataset_episodes.csv          # 全部 206 条示范的长度、是否留出、在各种子排列中的位置（check_subset.py）
├── run_all.log                   # 正式实验主脚本的输出（后台运行时）
├── chance_baseline.csv           # 两种基线的汇总（chance_baseline.py）
├── chance_baseline_episodes.csv  # 基线逐回合 + 每个起始状态的初始奖励
├── results.csv                   # ★ 每 run 一行（aggregate.py 派生）
├── episodes.csv                  # ★ 每 run × checkpoint × 评估集 × 回合一行（aggregate.py 派生）
├── checkpoint_results.csv        # 每 run × checkpoint × 评估集一行（aggregate.py 派生）
├── train_curves.csv              # 所有 run 的训练曲线（aggregate.py 派生）
├── val_curves.csv                # 所有 run 各 checkpoint 的留出集误差（aggregate.py 派生）
├── summary.csv / summary.tex     # 按 N 汇总（analyze.py）
├── report_numbers.json           # ★ 报告正文引用的所有数字（analyze.py）
├── analysis/                     # analyze.py 写给 plot_results.py 的小表：efficiency_fit.csv（E3 曲线与区间带）、
│                                 #   threshold_sensitivity.csv（E4）、success_vs_steps.csv（E1）、outcomes.csv、
│                                 #   start_states.csv（每个起始状态的初始奖励与各 N 的成功率 / 奖励）、val_l1_vs_success.csv（E2）
├── figures/                      # plot_results.py，每张图 PDF + PNG
├── smoke_test/                   # 冒烟测试，结构与下面相同，不进入分析
└── runs/
    └── n{N}_s{seed}/             # 例如 n50_s2；目录自成一体
        ├── manifest.json         # 开始时写：配置快照、命令、episode 列表、git 状态
        ├── train.log             # lerobot-train 输出，已去掉进度条（进 git）
        ├── train_raw.log         # 原始输出（含进度条，约 4 MB，只留在本地）
        ├── train_curve.csv       # 解析后的训练曲线
        ├── TRAINED               # 空文件：训练阶段完成（断点续跑时只重做评估）
        ├── eval_{step:06d}_{set}.log / _raw.log   # 每次评估一个日志，如 eval_040000_test.log
        ├── offline_val.log / offline_val_raw.log
        ├── val_curve.csv         # 各 checkpoint 的留出集误差
        ├── metrics.json          # 结束时写：run 级指标与耗时
        ├── config/               # 从最后一个 checkpoint 复制：train_config.json、config.json、
        │                         #   预/后处理器配置和归一化统计量（约 21 KB；checkpoints/ 不进 git）
        ├── train/                # lerobot-train 输出：checkpoints/005000 … 040000
        ├── eval/{step:06d}_{set}/  # 6 个：010000_test、010000_select、…、040000_select；
        │                           #   每个含 eval_info.json、videos/（前 10 回合）
        ├── DONE                  # 空文件：完整完成
        └── ERROR.txt             # 仅在失败时存在
```

## 3. run 级文件

### `manifest.json`（运行开始时写）

```json
{
  "run_id": "n50_s2",
  "n_demos": 50,
  "n_frames": 6187,
  "train_episodes": [3, 8, 11, "...（排好序的 50 个编号）"],
  "holdout_episodes": ["...（10 个编号）"],
  "train_seed": 2,
  "subset_rng_seed": 2,
  "eval_checkpoints": [10000, 20000, 40000],
  "eval_sets": {"test": {"n_episodes": 200, "seed": 1000}, "select": {"n_episodes": 50, "seed": 2000}},
  "config_snapshot": { "...": "configs/experiment.yaml 的完整内容" },
  "train_command": "python scripts/lerobot_train_win.py ...",
  "eval_commands": {"040000_test": "python scripts/lerobot_eval_det.py ...", "...": "..."},
  "dataset_repo_id": "lerobot/pusht",
  "dataset_revision": "b1c3ecbae7f244acc039a3dbc255a00dad1372b9",
  "git_commit": "a1b2c3d",
  "git_dirty": false,
  "lerobot_version": "0.7.0",
  "started_at": "2026-12-10T21:50:11"
}
```

### `metrics.json`（运行结束时写）

```json
{
  "run_id": "n50_s2",
  "status": "ok",
  "train_minutes": 30.6,
  "eval_minutes": 13.9,
  "offline_val_minutes": 1.2,
  "trained_at": "2026-12-10T22:21:40",
  "final_loss": 0.042,
  "final_l1_loss": 0.038,
  "obs_type": "pixels_agent_pos",
  "checkpoint_steps": [5000, 10000, "...", 40000],
  "checkpoint_size_mb": 591,
  "offline_val_ok": true,
  "evals": {"040000_test": { "...": "eval_info.json 中 overall 的拷贝（不含视频路径）" }, "...": "共 6 项"},
  "finished_at": "2026-12-10T22:15:03"
}
```

### `train_curve.csv`

`step, loss, l1_loss, kld_loss, grad_norm, lr, update_s, data_s, epoch`
（列名以冒烟测试中 LeRobot 实际打印的字段为准；缺失字段留空，不删列。）

### `val_curve.csv`

`step, val_l1, val_l1_first, train_l1, train_l1_first, n_val_frames, n_train_frames_sampled`

全部在 eval 模式下计算（零隐变量、无 dropout，与部署一致），与训练日志里 train 模式的 `l1_loss` 不可直接比较。

## 4. 汇总文件（aggregate.py 派生，覆盖重写）

### `results.csv`（每 run 一行；评估类的列都指 **40k checkpoint 的测试集**，即主结果）

| 列名 | 类型 | 示例 | 含义 / 来源 |
|---|---|---|---|
| `run_id` | str | `n50_s2` | 唯一标识 |
| `n_demos` | int | 50 | 自变量 |
| `n_frames` | int | 6187 | 该 run 训练子集的总帧数（每个种子不同；来自 `manifest.json`） |
| `train_seed` | int | 2 | 也是子集排列的种子 |
| `eval_seed` | int | 1000 | 测试集的评估种子 |
| `steps` | int | 40000 | |
| `batch_size` | int | 8 | |
| `epochs_equiv` | float | 51.7 | `steps × batch_size / n_frames` |
| `n_action_steps` | int | 10 | |
| `eval_episodes` | int | 200 | `eval_info.json` 的 `n_episodes`（实际值，不从配置抄） |
| `n_success` | int | 68 | 成功回合数 |
| `pc_success` | float | 34.0 | **主指标**：成功率（%） |
| `pc_success_ci95_lo` / `_hi` | float | 21.9 / 48.3 | LeRobot 给出的单 run 二项 95% 区间 |
| `avg_max_reward` | float | 0.812 | **辅助指标**：每回合最大奖励的平均值（0–1）。奖励 = `clip(覆盖率 / 0.95, 0, 1)`，即"归一化覆盖率"：1.0 表示达到成功门槛，不是原始覆盖率 |
| `avg_sum_reward` | float | 95.3 | 平均累计奖励 |
| `final_loss` / `final_l1_loss` | float | 0.042 | 最后 100 步的平均训练 loss |
| `val_l1_final` | float | 0.21 | 40k checkpoint 的留出集误差 |
| `val_l1_best_step` | int | 10000 | 留出集误差最低的 checkpoint 步数 |
| `best_step` | int | 20000 | 按**选择集**选出的最佳 checkpoint（预注册 5.3 的规则） |
| `pc_success_best` / `avg_max_reward_best` | float | 38.5 / 0.83 | `best_step` 在**测试集**上的结果（上限参考，不是主结果） |
| `train_minutes` / `eval_minutes` | float | 30.6 / 13.9 | 墙钟时间（`eval_minutes` 为 6 次评估之和） |
| `lerobot_version` | str | `0.7.0` | |
| `git_commit` / `git_dirty` | str / bool | `a1b2c3d` / false | |
| `finished_at` | str | `2026-12-10T22:15:03` | ISO 8601 |
| `status` | str | `ok` | `ok` 或 `failed` |
| `error` | str | | 失败时 `ERROR.txt` 的第一行 |

### `episodes.csv`（每 run × checkpoint × 评估集 × 回合一行；分析的主要原始数据）

每个 run 有 3 × (200 + 50) = 750 行，15 个 run 共 11,250 行。**主分析只用 `step = 40000` 且 `eval_set = test` 的行**。

| 列名 | 含义 / 来源 |
|---|---|
| `run_id`、`n_demos`、`train_seed` | |
| `step` | 被评估的 checkpoint：10000、20000 或 40000 |
| `eval_set` | `test`（种子 1000+）或 `select`（种子 2000+） |
| `episode_ix` | 测试集 0–199，选择集 0–49 |
| `env_seed` | 该评估集的种子 + `episode_ix`（`eval_info.json` 不保存每回合种子，由源码中的规则推出）。**同一 `env_seed` = 同一起始状态**，用于跨 run、跨 checkpoint 配对 |
| `success` | 0/1 |
| `max_reward` | 该回合最大归一化覆盖率 |
| `sum_reward` | 该回合累计奖励 |
| `outcome_bin` | 由 `max_reward` 派生：`none`（< 0.1）、`partial`（0.1–0.5）、`close`（0.5–1.0 且未成功）、`success` |
| `video_path` | 若该回合有渲染视频，则为相对路径，否则留空 |

### `checkpoint_results.csv`（每 run × checkpoint × 评估集一行）

`run_id, n_demos, train_seed, step, eval_set, eval_seed, n_episodes, n_success, pc_success, avg_max_reward, avg_sum_reward, eval_minutes`

由各次评估的 `eval_info.json` 派生；`results.csv` 的主结果列与其中 `step = 40000, eval_set = test` 的行相同（T2.10 核对）。

### `train_curves.csv` / `val_curves.csv`

各 run 的 `train_curve.csv` / `val_curve.csv` 纵向拼接，前面加 `run_id, n_demos, train_seed` 三列。

### `chance_baseline.csv` / `chance_baseline_episodes.csv`

- 汇总：`policy`（`random` / `stay`）、`n_episodes`（200）、`pc_success`、`avg_max_reward`、`avg_sum_reward`。
- 逐回合：`policy, episode_ix, env_seed, success, max_reward, sum_reward, initial_reward`；`env_seed` 为 1000–1199，与测试集相同。

### `subset_info.csv`

每个 (N, 种子) 一行：`n_demos, train_seed, n_episodes, n_frames, mean_episode_len, epochs_equiv, disjoint_from_holdout, nested_in_next_n`，另加一行 `holdout`（10 条留出示范的帧数）。

### `dataset_episodes.csv`

全部 206 条示范一行：`episode_index, length, is_holdout, perm_pos_s1, perm_pos_s2, perm_pos_s3`。`perm_pos_s{k}` 是该示范在种子 k 排列中的位置（0 开始，留出示范为空）；示范被 (N, k) 使用当且仅当 `perm_pos_s{k} < N`。

**格式约定：** UTF-8（无 BOM）、逗号分隔、有表头；小数不做四舍五入；缺失值留空。

## 5. 分析产物（analyze.py）

### `summary.csv` / `summary.tex`（每个 N 一行）

`n_demos, n_seeds, n_frames_mean, epochs_equiv_mean, success_mean, success_std, success_ci95_lo, success_ci95_hi, success_pooled_wilson_lo, success_pooled_wilson_hi, reward_mean, reward_std, reward_ci95_lo, reward_ci95_hi, above_chance, success_10k_mean, success_20k_mean, success_best_mean, val_l1_final_mean, train_minutes_mean`

- 标准差用样本标准差（ddof = 1）；95% 区间用分层 bootstrap（方法见实现计划 4.6）。
- 表格中：成功率保留 1 位小数，奖励和误差保留 3 位小数。

### `report_numbers.json`

报告正文要引用的每个数字都放在这里，带上它的计算方法。示例：

```json
{
  "success_mean_n10": {"value": 12.7, "unit": "%", "method": "mean over 3 seeds"},
  "delta_success_n50_vs_n10": {"value": 18.0, "ci95": [11.2, 24.9], "method": "paired bootstrap over 200 start states", "hypothesis": "H1"},
  "seed_std_ratio_n10_over_nmax": {"value": 2.4},
  "chance_reward_random": {"value": 0.093},
  "total_train_hours": {"value": 3.5}
}
```

写报告时只从这个文件取数字（T7.4 会逐个核对）。另外有一个键 `hypotheses`，按预注册第 4 节给出 H1–H4 各自的判定（`supported` / `not_supported`）和依据的数字。

## 6. 图表清单（plot_results.py）

| 编号 | 文件 | 内容 | 用在 |
|---|---|---|---|
| 图 1 | `curve.pdf` | 两栏：成功率、`avg_max_reward` vs N（对数 x 轴）；每个种子为浅色点，均值 ± 标准差为折线加误差条，阴影为 bootstrap 95% 区间；两种机会水平为水平虚线 | 结果（主图） |
| 图 2 | `seed_variance.pdf` | 种子间标准差 vs N（成功率与奖励各一条） | 结果，回答 Q3 |
| 图 3 | `overfitting.pdf` | 留出集误差与训练子集误差 vs 训练步数，按 N 分色，3 个种子取均值 ± 标准差 | 讨论（步数混杂） |
| 图 4 | `outcomes.pdf` | 每个 N 的失败模式堆叠条形图（none / partial / close / success 的回合比例） | 结果 / 讨论 |
| 图 5 | `start_state_difficulty.pdf` | 热图：行 = 200 个起始状态（按初始奖励排序），列 = N，颜色 = 3 个种子的平均成功率 | 讨论 |
| 图 6 | `qualitative.pdf` | 从评估视频中截取 2–3 个典型回合（成功、接近、没推动）的关键帧 | 结果（定性） |
| 图 7 | `success_vs_steps.pdf` | 测试集成功率 vs checkpoint 步数（10k / 20k / 40k），按 N 分色，均值 ± 标准差 | 讨论（步数混杂，E1） |
| 图 8 | `val_l1_vs_success.pdf` | 散点：`val_l1` vs 测试集成功率，所有 run × 3 个 checkpoint，按 N 分色，标注 Spearman 系数 | 讨论（E2） |
| 图 9 | `efficiency_fit.pdf` | 图 1 的成功率点加 E3 的逻辑函数拟合曲线及 bootstrap 区间带，标出 N₅₀ / N₉₀ | 结果（E3） |
| 图 10 | `threshold_sensitivity.pdf` | 成功门槛 τ = 0.70 / 0.80 / 0.90 / 0.95 下的成功率 vs N 曲线族 | 讨论 / 附录（E4） |
| 图 A1 | `train_loss.pdf` | 所有 run 的训练 loss 曲线 | 附录（收敛检查） |

图注必须写明：种子数、每点评估回合数、评估种子、误差条与阴影的含义。

## 7. 版本控制：什么进 git

| 进 git | 不进 git（写入 `.gitignore`） |
|---|---|
| `configs/`、`scripts/`、`docs/`、`README.md`、锁定文件 | `outputs/runs/*/train/checkpoints/`（模型权重，约 69 GB） |
| `outputs/` 下所有 csv、json、tex、log、`figures/` | `outputs/runs/*/eval/*/videos/`（图 6 用到的截图已在 `figures/` 中） |
| `outputs/runs/*/` 下的 `manifest.json`、`metrics.json`、`train.log`、`eval_*.log`、`offline_val.log`、`train_curve.csv`、`val_curve.csv`、`config/`、`eval/*/eval_info.json`、`TRAINED`、`DONE`、`ERROR.txt` | `outputs/runs/*/*_raw.log`（含进度条的原始日志）、`outputs/smoke_test/`、数据集缓存 |

这样，**只用 git 仓库**（不需要 checkpoint 和视频）就能重新运行 `aggregate.py → analyze.py → plot_results.py`，得到与报告完全相同的数字和图（T7.2）。重新生成 checkpoint 需要重跑 `run_experiments.py`，所需时间约为 `train_minutes` 之和。

## 8. 可复现性说明需要的数据从哪里来

| 可复现性说明里的条目 | 数据来源 |
|---|---|
| 环境、包版本 | `env_info.json`、`pip_freeze.txt`、`requirements-lock.txt` |
| 硬件 | `env_info.json`（GPU、驱动、CPU、内存） |
| 数据集版本 | `manifest.json` 的 `dataset_revision` |
| 随机种子 | `results.csv` 的 `train_seed`、`eval_seed`；`episodes.csv` 的 `env_seed` |
| 评估回合数 | `results.csv` 的 `eval_episodes`；`checkpoint_results.csv` 的 `n_episodes` |
| 训练子集 | `manifest.json` 的 `train_episodes`、`dataset_episodes.csv` |
| 训练墙钟时间 | `results.csv` 的 `train_minutes`（每个 N 的均值与总和，见 `report_numbers.json`） |
| 代码版本 | `results.csv` 的 `git_commit`、`git_dirty`（所有 run 应为同一 commit 且 `git_dirty = false`） |
| AI 协助 | 手写：哪些脚本和文档由 AI 协助生成，以及如何核对 |
