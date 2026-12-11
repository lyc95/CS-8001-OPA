# 实现计划（Implementation Plan）

> 本文件定义**要写哪些代码、每段代码做什么、怎么调用 LeRobot**。写代码前以本文件为准；实现中如有偏离，先改本文件再改代码。
>
> 相关文档：[preregistration.md](preregistration.md)（假设与分析方案，正式实验前写定）· [environment_setup.md](environment_setup.md) · [testing_verify_plan.md](testing_verify_plan.md) · [output_data_plan.md](output_data_plan.md)

## 0. 设计原则：只看日志就能写报告

1. **每个 run 的目录自成一体**：里面有它的配置、命令、原始日志、解析后的指标。即使删掉所有汇总文件，也能从 `outputs/runs/` 重新生成一切。
2. **汇总文件都是"派生"的**：`results.csv`、`episodes.csv` 等由 `aggregate.py` 扫描 run 目录生成，不由训练脚本追加。重复运行 `aggregate.py` 结果完全相同。
3. **报告里的每个数字都来自 `report_numbers.json`**（由 `analyze.py` 生成），不手抄。
4. **保留逐回合、逐步的原始数据**，不只保留平均值。平均值可以从原始数据算出来，反过来不行。

## 1. 目标与范围

- **研究问题：** ACT 策略学会 PushT 需要多少条示范？
- **唯一自变量：** 训练用示范数量 N。
- **核心实验（必做）：** N ∈ {10, 50, 100} × 训练种子 ∈ {1, 2, 3} = 9 次"训练 → 评估"。
- **扩展实验（由第 5 节的决策门决定）：** 增加 N ∈ {25, 196}，共 15 次。196 = 全部非留出示范。
- **种子的含义：** 训练种子 s 同时决定模型初始化和**抽到哪 N 条示范**，所以种子间差异包含"采到哪些示范"这一实际采集中最主要的随机性。
- **辅助测量（不是第二个自变量）：** 每 5k 步保存 checkpoint，计算留出集误差曲线；并对 10k、20k、40k 三个 checkpoint 做闭环评估，直接测量"训练步数"对成功率的影响，以分析固定步数带来的过拟合 / 训练不足混杂。
- **假设和分析方案**在 [preregistration.md](preregistration.md) 中预先写定。
- **不做：** 调参、换策略、换任务、上传模型到 Hugging Face Hub。

## 2. 固定设置（所有实验相同）

| 设置 | 取值 | 备注 |
|---|---|---|
| 数据集 | `lerobot/pusht` | E5 实测：206 条示范，25,650 帧，10 fps，格式 v3.0；每条 49–246 帧（平均 124.5） |
| **留出集** | 从全部 206 条中随机抽 **10 条**：`sorted(numpy.random.default_rng(0).choice(206, 10, replace=False))` | 所有 run 共用，任何 run 都不用它训练。具体编号由 `check_subset.py` 写入 `dataset_episodes.csv` |
| **训练池** | 其余 196 条 | |
| **子集取法** | 每个训练种子 s 一个随机排列：`perm_s = numpy.random.default_rng(s).permutation(训练池)`；(N, s) 的训练示范 = `perm_s[:N]` | **同一种子内嵌套**（N 的子集是 N' > N 的子集的前缀），**不同种子抽到不同示范**。N = 196 时三个种子的示范集合相同，只有顺序和初始化不同。每个 run 的帧数不同，记录在 `manifest.json` 的 `n_frames` |
| 环境 | `pusht`，`obs_type` 用 LeRobot 默认（预期 `pixels_agent_pos`） | 以训练输出的 `train_config.json` 为准并写入 manifest |
| 策略 | ACT，LeRobot 默认配置 | 唯一的修改见下面的 `n_action_steps` |
| `n_action_steps` | **10**（预先决定，不根据结果调） | 默认值 100 接近 PushT 一条示范的长度（约 125 步），几乎是开环执行。10 步 ≈ 1 秒（10 fps）。`chunk_size` 保持默认 |
| 训练步数 | **40,000**（决策门 G2 按冒烟测试计时决定，见变更记录） | 所有 N 相同 |
| 批大小 | 8 | |
| 训练日志频率 | 每 100 步（`--log_freq=100`） | 每个 run 得到 200 个点的训练曲线 |
| checkpoint | 每 5,000 步（5k、10k、…、40k，共 8 个） | 全部用于离线留出集误差；10k、20k、40k 做闭环评估 |
| 训练种子 | 1, 2, 3 | 同时用于子集排列（见上） |
| **测试集** | **200 回合**，评估种子 1000（环境种子 1000–1199） | 第 i 回合用种子 1000 + i（已在 `lerobot_eval.py` 第 583 行确认），所有模型面对同一批起始状态。**主结果 = 40k checkpoint 的测试集成功率** |
| **选择集** | 50 回合，评估种子 2000（环境种子 2000–2049） | 只用于选"最佳 checkpoint"（预注册 5.3），避免用测试集既选模型又报告结果 |
| 闭环评估的 checkpoint | 10k、20k、40k，测试集和选择集都评 | 每个 run 共 3 × (200 + 50) = 750 回合 |
| 评估 CPU 线程数 | **6**（`torch.set_num_threads(6)`，所有评估相同，包括冒烟测试） | CPU 上的结果与线程数有关（浮点求和顺序），固定后才逐位可复现；留出其余核给并行训练的数据加载 |
| 评估视频 | 每次评估渲染前 10 回合（LeRobot 默认） | 用于定性分析失败模式 |
| 归一化统计量 | 状态和动作用数据集自带的 stats（基于完整数据集）；图像用 ImageNet 统计量（LeRobot 默认 `--dataset.use_imagenet_stats=true`，与预训练 ResNet18 配套） | 不重新计算；"状态/动作 stats 来自完整数据集"作为局限性写入报告 |
| 硬件 | 本地 RTX 4070 SUPER（16 逻辑核 CPU），Windows；训练在 GPU 上，评估在 CPU 上 | 评估放在 CPU 是为了逐位可复现（见变更记录） |
| 调度 | **训练与评估并行**：GPU 训练第 k+1 个 run 时，后台在 CPU 上评估第 k 个 run | 见 4.2 节 |
| 确定性 | 训练 `--cudnn_deterministic=true`；评估用 `lerobot_eval_det.py` 在 CPU 上运行 | 同一种子 → 相同的模型和相同的评估结果 |
| 日志 | trackio 关闭（默认即关闭），不上传 Hub | LeRobot 0.7 已用 trackio 取代 wandb |

### 2.1 ACT 默认超参数（T1.5，2026-12-10 从 LeRobot 0.7.0 的 `ACTConfig` 读出）

除 `n_action_steps` 外全部保持默认，报告方法部分的超参数表直接用这张表：

| 超参数 | 默认值 | 本项目 |
|---|---|---|
| `chunk_size`（每次预测的动作数） | 100 | 100 |
| `n_action_steps`（每次实际执行的动作数） | **100** | **10** |
| `n_obs_steps` | 1 | 1 |
| `temporal_ensemble_coeff` | None（不做时间集成） | None |
| 视觉骨干 | ResNet18，ImageNet 预训练权重 | 同 |
| `dim_model` / `n_heads` / `dim_feedforward` | 512 / 8 / 3200 | 同 |
| 编码器层数 / 解码器层数 | 4 / 1 | 同 |
| VAE | 启用，`latent_dim` 32，VAE 编码器 4 层，`kl_weight` 10.0 | 同 |
| `dropout` | 0.1 | 同 |
| 优化器 | AdamW，学习率 1e-5（骨干也是 1e-5），weight decay 1e-4 | 同 |
| 学习率调度 | 无（恒定学习率） | 同 |
| 归一化 | 图像、状态、动作都用 MEAN_STD | 同 |
| AMP | 关闭 | 同 |
| `push_to_hub` | **True** | **false**（必须显式关闭，否则训练结束时会尝试上传） |

**由此得出的两点注意：**
1. `n_action_steps` 默认确实是 100，等于 `chunk_size`，修改为 10 的理由成立。
2. 学习率只有 1e-5 且恒定不变。40k 步 × 批大小 8 时，N=100 约过数据 27 遍、N=196 约 13 遍，**大 N 可能训练不足**（与小 N 过拟合是同一个混杂的另一面）。应对：留出集误差曲线显示 40k 步时误差是否还在下降；10k / 20k / 40k 的闭环评估直接显示成功率是否还在随步数上升。

**决策记录：** 以上任何一项在正式实验开始后都**不得修改**。如必须修改，需作废已完成的全部实验重跑，并在第 8 节的变更记录里写明原因。

## 3. 代码结构

```
Demonstration-Efficiency-Curve-project/
├── configs/
│   └── experiment.yaml        # 第 2 节的所有设置，唯一的参数来源
├── scripts/
│   ├── collect_env.py         # 记录环境与版本 → outputs/env_info.json
│   ├── subsets.py             # 留出集和每个种子的子集排列（唯一定义处，其他脚本都从这里取）
│   ├── check_subset.py        # 验证子集与留出集 → outputs/subset_info.csv、dataset_episodes.csv
│   ├── chance_baseline.py     # 随机动作 / 原地不动的机会水平 → outputs/chance_baseline*.csv
│   ├── run_experiments.py     # 主脚本：逐个 run 训练 + 评估 + 写 run 级 metrics.json
│   ├── parse_logs.py          # 解析 train.log → train_curve.csv（被 run_experiments 和 aggregate 调用）
│   ├── offline_val.py         # 对每个 checkpoint 计算留出集动作误差 → val_curve.csv
│   ├── aggregate.py           # 扫描 runs/ → results.csv、episodes.csv、train_curves.csv、val_curves.csv
│   ├── analyze.py             # 统计分析 → summary.csv、summary.tex、report_numbers.json
│   └── plot_results.py        # 画所有图 → outputs/figures/
├── outputs/                   # 见 output_data_plan.md（大文件不进 git）
├── docs/
├── requirements-lock.txt
├── environment.yml
├── README.md
└── .gitignore
```

## 4. 各脚本规格

### 4.1 `configs/experiment.yaml`

只列出本次重新设计涉及的键（其余键见文件本身）：

```yaml
core_n_demos: [10, 50, 100]
extension_n_demos: [25, 196]
holdout: {n_episodes: 10, rng_seed: 0}      # 从 206 条中抽；编号由 subsets.py 计算
train_seeds: [1, 2, 3]                      # 同时作为子集排列的 rng 种子
steps: 40000
eval_checkpoints: [10000, 20000, 40000]
eval_sets:
  test:   {n_episodes: 200, seed: 1000}     # 主结果
  select: {n_episodes: 50,  seed: 2000}     # 只用于选最佳 checkpoint
eval_batch_size: 10
eval_threads: 6
parallel_eval: true
smoke:
  n_demos: 10
  seed: 1
  steps: 200
  save_freq: 100
  eval_checkpoints: [100, 200]
  eval_sets: {test: {n_episodes: 5, seed: 1000}, select: {n_episodes: 3, seed: 2000}}
```

### 4.2 `scripts/run_experiments.py`

**命令行：**

| 参数 | 作用 |
|---|---|
| `--smoke` | 只跑 `smoke` 配置，输出到 `outputs/smoke_test/` |
| `--include-extension` | 在核心 9 次之后追加扩展实验 |
| `--dry-run` | 只打印将要执行的命令，不运行 |
| `--only n10_s1` | 只跑指定 run（调试用） |
| `--serial` | 关闭并行，训练完一个 run 立即评估它（调试用；结果必须与并行时逐字节相同，见 T3.11） |

**运行顺序（按种子优先）：**
`n10_s1 → n50_s1 → n100_s1 → n10_s2 → … → n100_s3`，然后（如启用）扩展实验 `n25_s* , n196_s*`。
这样任何时候中断，已完成的部分都是若干条"完整的曲线"，而不是某个 N 缺种子。

**两个阶段，并行执行：**

- **训练阶段**（主线程，GPU，逐个 run 顺序执行）：
  1. `run_id = f"n{N}_s{seed}"`，`run_dir = outputs/runs/{run_id}/`；训练示范由 `subsets.py` 给出。
  2. 写 `manifest.json`（开始时间、完整命令、配置快照、训练 episode 列表、留出集、git commit 及是否有未提交修改）。
  3. 训练（`lerobot_train_win.py`），日志见 output_data_plan.md；检查 8 个 checkpoint 都存在；解析训练日志；复制配置到 `config/`。
  4. 写空文件 `TRAINED`，把该 run 放入评估队列，立即开始训练下一个 run。
- **评估阶段**（一个后台线程，一次只评估一个 run，按队列顺序）：
  1. 离线留出集误差 `offline_val.py`（GPU，约 1 分钟；失败不影响 run 的 `status`，只标记 `offline_val_ok: false`）。
  2. 对 40k、20k、10k（先评 40k，主结果最早可用）依次跑测试集和选择集，共 6 次 `lerobot_eval_det.py`（CPU，6 线程），输出到 `eval/{step:06d}_{set}/`。
  3. 写 `metrics.json`，然后写空文件 `DONE`；调用 `aggregate.py`。
- 主线程训练完全部 run 后，等待评估队列清空再退出。

**断点续跑：**

| 启动时 run 目录的状态 | 处理 |
|---|---|
| 有 `DONE` | 跳过 |
| 有 `TRAINED`、无 `DONE` | 删除评估产物（`eval/`、`eval_*.log`、`val_curve.csv`、`metrics.json`、`ERROR.txt`），**只重做评估阶段**，不重新训练 |
| 没有 `TRAINED` | 删除整个 run 目录，重新训练 |

**失败处理：** 任何一步失败都把阶段名和日志末尾写进 `ERROR.txt`，**继续下一个 run**，最后打印失败列表。评估失败时保留 `TRAINED`，重新运行脚本只会重做评估。按 Ctrl+C 时终止所有子进程。

**时间估计（冒烟测试计时，并行开销待 T3.12 实测）：** 训练 40k 步约 30.5 分钟；评估阶段约 15 分钟（750 回合 × 1.05 s + 6 次启动 + 离线误差）。评估比训练短，所以并行时总时间 ≈ 15 × 30.5 分钟 + 最后一个 run 的评估 ≈ **8 小时**（串行则约 11.5 小时）。

**命令模板（最初的版本；实际命令以 `run_experiments.py --dry-run` 的输出为准。现在训练用 `lerobot_train_win.py`、评估用 `lerobot_eval_det.py` 启动，checkpoint、步数、回合数、设备见第 2 节）：**

```bash
lerobot-train \
  --dataset.repo_id=lerobot/pusht \
  --dataset.episodes="[0,1,...,N-1]" \
  --policy.type=act \
  --policy.n_action_steps=10 \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --env.type=pusht \
  --seed=SEED \
  --steps=20000 \
  --batch_size=8 \
  --num_workers=4 \
  --log_freq=100 \
  --save_freq=5000 \
  --env_eval_freq=0 \
  --output_dir=outputs/runs/{run_id}/train

lerobot-eval \
  --policy.path=outputs/runs/{run_id}/train/checkpoints/020000/pretrained_model \
  --env.type=pusht \
  --eval.n_episodes=50 \
  --eval.batch_size=10 \
  --seed=1000 \
  --policy.device=cuda \
  --output_dir=outputs/runs/{run_id}/eval
```

- 0.7.0 中训练时的仿真评估参数是 `--env_eval_freq`（不是 `--eval_freq`），默认 20,000，**必须显式设为 0**，否则训练结束时会额外跑一次评估。
- 0.7.0 已没有 `--wandb.*` 参数；trackio 默认关闭，不需要传参。
- 不使用 LeRobot 自带的 `--dataset.eval_split`：它从**已选的 N 条里**按比例留出，会减少训练数据，且每个 N 的留出集不同。我们用固定的 10 条留出示范自己算。
- `--dataset.episodes` 传入排好序的编号列表（集合与 `perm_s[:N]` 相同；顺序不影响训练，因为训练时随机打乱帧）。

### 4.3 `scripts/parse_logs.py`

- 输入 `train.log`，用正则解析 LeRobot 每 `log_freq` 步打印的一行指标（格式在冒烟测试时确认，预期含 `step`、`loss`、`l1_loss`、`kld_loss`、`grdn`、`lr`、`updt_s`、`data_s`）。
- 输出 `train_curve.csv`，列见 output_data_plan.md。
- 解析到的行数必须等于 `steps / log_freq`（±1），否则报错，不静默接受。

### 4.4 `scripts/offline_val.py`

- 对 run 的每个 checkpoint，加载策略（含保存下来的预处理器），在 10 条留出示范的全部帧上，以 `policy.eval()` 和 `torch.no_grad()` 计算：
  - `val_l1`：预测动作块与真实动作块的 L1 误差（归一化空间，忽略填充步，与 `ACTPolicy.forward` 的 `l1_loss` 公式相同——已在一个批次上核对到 1e-6）；
  - `val_l1_first`：动作块第 1 步的 L1 误差（与实际执行最相关）；
  - 同时在**训练子集**上最多抽 2,000 帧（N=10 时为全部 1,347 帧）算 `train_l1`、`train_l1_first`，用来与 `val_l1` 对比，判断过拟合。
- **口径说明：** eval 模式下 ACT 用零向量作为 VAE 隐变量、关闭 dropout，与部署时一致；而训练日志里的 `l1_loss` 是 train 模式（用 VAE 后验隐变量、开 dropout）算的，两者不可直接比较。所以过拟合判断只比较本脚本算出的 `train_l1` 与 `val_l1`。
- 固定随机种子 0 选帧，批大小 64，在 GPU 上运行，开启 cuDNN 确定性；帧只解码一次，所有 checkpoint 用完全相同的批次。重跑结果逐字节相同。
- 冒烟测试：2 个 checkpoint 用时约 17 秒；40k 步时 8 个 checkpoint 预计约 1 分钟。

### 4.5 `scripts/aggregate.py`

扫描 `outputs/runs/*/`（跳过没有 `DONE` 的目录，但把有 `ERROR.txt` 的列入 `results.csv` 并标记 `status=failed`），生成：
`results.csv`（每 run 一行）、`episodes.csv`（每 run × 评估回合一行）、`train_curves.csv`、`val_curves.csv`。全部覆盖重写，不追加。

### 4.6 `scripts/analyze.py`

读汇总文件，输出 `summary.csv`、`summary.tex` 和 `report_numbers.json`。**主要分析和假设判定严格按 [preregistration.md](preregistration.md)**；下表是实现细节。除特别说明外，都只用 40k checkpoint 的测试集回合。

| 量 | 方法 |
|---|---|
| 每个 N 的成功率 / `avg_max_reward` | 3 个种子的均值 ± 样本标准差（ddof = 1）——主报告方式 |
| 95% 置信区间 | **分层 bootstrap**：先有放回地抽种子，再在每个种子内有放回地抽 200 个回合，重复 10,000 次（随机种子 0） |
| 汇总成功率的二项区间 | 把 3 个种子的 600 回合合在一起，算 Wilson 95% 区间（作为补充，会低估种子间差异，报告中说明） |
| 相邻 N 之间的差异 | 配对比较：所有模型面对同样的 200 个起始状态，对每个起始状态平均 3 个种子后，做配对 bootstrap 求差值的 95% 区间 |
| 成功率 vs 训练步数（E1） | 每个 N 在 10k / 20k / 40k 的测试集成功率（均值 ± 标准差）；10k、20k 与 40k 的配对差值区间 |
| 最佳 checkpoint（预注册 5.3） | 每个 run 按选择集成功率选 checkpoint，报告其测试集成功率；只作上限参考 |
| 离线误差与成功率（E2） | 所有 run × {10k, 20k, 40k} 的 `val_l1` 与测试集成功率的 Spearman 相关 |
| 种子间方差随 N 的变化 | 每个 N 的种子间标准差，以及 N=10 与 N=最大 的比值 |
| 是否高于机会水平 | 均值 − 标准差 是否高于 `chance_baseline.csv` 中两种基线的较大者 |
| 起始状态难度 | 每个起始状态在所有 run 中的平均成功率；与该状态的初始奖励做 Spearman 相关 |
| 失败模式 | 按每回合 `max_reward` 分档：< 0.1 没推动、0.1–0.5 推了一点、0.5–1.0 接近、成功 |
| 过拟合 | 每个 N 在各 checkpoint 的 `val_l1` 与 `train_l1` 之差；`val_l1` 最低点所在步数 |

### 4.7 `scripts/plot_results.py`

只读汇总文件，生成 output_data_plan.md 第 6 节列出的全部图（PDF + PNG）。如果某个 N 的有效种子数少于 3，在图上标注，不静默丢弃。

### 4.8 `scripts/collect_env.py`、`check_subset.py`、`chance_baseline.py`

- `collect_env.py`：OS、CPU、内存、Python、主要包版本、CUDA、cuDNN、GPU 型号与驱动、`pip freeze`、数据集 revision、git commit 与是否有未提交修改、ACT 的全部默认超参数。
- `subsets.py`：`holdout_episodes(cfg)`、`train_episodes(cfg, n, seed)`，是留出集和子集的唯一定义处；`run_experiments.py`、`check_subset.py`、`offline_val.py` 都调用它，不各自计算。
- `check_subset.py`：对每个 (N, 种子) 加载子集，检查 episode 数、帧数、同一种子内的嵌套关系、不同种子的子集确实不同（N < 196 时）、留出集与所有子集不相交；输出每个 (N, 种子) 一行的 `subset_info.csv` 和 `dataset_episodes.csv`。
- `chance_baseline.py`：用测试集的 200 个起始状态（种子 1000 + i），输出汇总 `chance_baseline.csv` 和逐回合 `chance_baseline_episodes.csv`（含每个起始状态的初始奖励）。

## 5. 决策门（Decision Gates）

| 时间点 | 判断 | 动作 |
|---|---|---|
| G1：冒烟测试完成 | 是否跑通"训练 → 解析日志 → 评估 → 离线误差 → metrics.json → aggregate" | 否 → 每个问题最多花 2 小时排查；仍不通 → 切换到选项 3。`offline_val.py` 不通时可单独降级（见 4.4） |
| G2：测出单次时间 T（训练 20k 步 + 评估 + 离线误差） | 9 × T ≤ 10 小时？ | 否 → **统一**降低步数。是 → 若 9 × T(40k) ≤ 10 小时，改用 40k 步（ACT 学习率低，大 N 在 20k 步时可能训练不足），否则保持 20k。**只依据计时决定，不看任何评估结果** |
| G3：同上 | 15 × T ≤ 12 小时？ | 是 → 加 `--include-extension`；否 → 只跑核心 9 次 |
| G3b：重新设计后的冒烟测试（T3.12） | 用并行开销实测值重算：15 个 run 的总时间 ≤ 12 小时？ | 否 → 按以下顺序削减，直到满足（**只看计时**）：① 去掉选择集；② 去掉 10k checkpoint 的评估；③ 测试集降到 100 回合。削减写入变更记录和预注册的偏离记录 |
| G4：第一个正式 run（n10_s1）完成 | loss 是否正常下降、各评估是否合理、`train_curve.csv` 行数正确 | 异常 → 停止，按 testing_verify_plan.md T5 排查 |
| G5 | 已取消：中途 checkpoint 的闭环评估改为必做（第 2 节） | |

T 的估计和各决策门的决定要写入第 8 节的变更记录。

## 7. 已知风险与对应设计

| 风险 | 设计上的应对 |
|---|---|
| ACT 默认的长动作块导致成功率为 0 | `n_action_steps=10`（预先固定）；用 `avg_max_reward` 作辅助指标，并与机会水平比较 |
| 固定步数让小数据组训练很多轮（可能过拟合） | 中途 checkpoint + 固定留出集误差曲线 + 10k / 20k 的闭环评估 |
| 示范按录制顺序编号，前 N 条可能系统性地不同（如操作者早期不熟练） | 每个种子随机抽取子集，留出集也随机抽取 |
| 用测试集选 checkpoint 会高估成功率 | 单独的选择集（种子 2000+）；主结果固定用 40k |
| 并行时训练和评估争抢 CPU / GPU，拖慢训练或破坏可复现性 | 评估固定 6 线程；T3.11 验证并行与串行结果逐字节相同；T3.12 测量并行开销 |
| 看了结果再挑分析方法 | 预注册（preregistration.md），在第一个正式 run 之前提交 |
| 长时间运行被睡眠或崩溃打断 | 断点续跑（`DONE` 标记）+ 按种子优先的运行顺序 |
| CLI 参数随 LeRobot 版本变化 | 已锁定 0.7.0；参数名已对照源码；T1.4 再核对 |
| 日志格式变化导致解析失败 | `parse_logs.py` 检查行数，冒烟测试中验证 |
| ACT 学习率低（1e-5 恒定），大 N 训练不足 | 留出集误差曲线检测；G2 在时间允许时用 40k 步 |
| 首次训练要下载 ResNet18 ImageNet 权重（约 45 MB，存到 `%USERPROFILE%\.cache\torch`） | 冒烟测试时自动下载一次；正式实验前确认已缓存 |
| 硬盘 | 每个 run 8 个 checkpoint × 591 MB，15 个 run 约 69 GB，放在 D 盘（约 340 GB 可用）；不进 git |

## 8. 变更记录

| 日期 | 变更 | 原因 |
|---|---|---|
| 2026-12-11 | 新增 `run_supplement.py`（N = 196 续训到 80k，输出到 `outputs/supplement_80k/`）；`parse_logs.py` 增加 `--start-step`（默认 0，主实验不受影响） | 事后补充实验，见 `docs/supplement_80k.md` |
| 2026-12-11 | 新增 `analyze.py`（预注册第 5 节的全部分析、H1–H4 判定、E1–E4）和 `plot_results.py`（图 1–10、A1）；分析环境增加 scipy、matplotlib（全部 run 结束后安装，`--dry-run` 确认不改动已有包）；`.gitignore` 的视频规则改为 `eval/**/videos/`（评估目录多了一层） | 正式实验已完成（15/15，8.0 小时）；分析严格按预注册执行 |
| 2026-12-11 | **找到变慢的原因并修复：** 所有启动脚本（`lerobot_train_win.py`、`lerobot_eval_det.py`、`offline_val.py`、`run_experiments.py`）在启动时调用 `common.disable_power_throttling()`，让进程退出 Windows 的电源节流（EcoQoS，"效率模式"）；`keep_system_awake` 改为显式声明 ctypes 类型。第一次正式启动（无窗口的后台进程）因此被停止并清空，从头重启 | 第一次正式启动时训练只有 0.078–0.113 s/步。对正在运行的训练进程从外部关闭节流后，下一批日志立即降到 0.044–0.047 s/步（同一进程、同一时刻，只改这一项），确认原因是 Windows 11 对无窗口后台进程的节流：i5-14400F 是大小核 CPU，被节流的进程被调度到能效核上。T3.12 中"原因不明的整机变慢"也是这个原因（那次测量被转为后台运行）。只影响调度，不影响计算结果。另发现 ctypes 默认把 64 位伪句柄截断为 32 位 int，导致进程对自身调用时静默失败（返回 False），已修正并核对返回 True；`SetThreadExecutionState` 回读为 0x80000001（持续 + 阻止睡眠） |
| 2026-12-11 | **G3b（T3.12 实测）：** 重叠时训练 0.0512 s/步、评估 1.215 s/回合（各 ×1.16）。单个 run：训练 40k 步约 34.7 分钟（第一个 run 无重叠约 30.1 分钟），评估阶段约 16 分钟（750 回合 + 离线误差），短于训练，不会积压。总时间 ≈ 30.1 + 14 × 34.7 + 最后一个 run 的评估约 14 分钟 ≈ **8.8 小时**（只跑核心 9 个约 5.4 小时） | 8.8 小时 ≤ 12 小时 → 通过 G3b，不做任何削减。风险：测量中出现过一段原因不明的整机变慢（训练约慢 1.9 倍）；如果整晚都处于这种状态，总时间约 16 小时。运行期间不要在这台电脑上做占用 CPU / GPU 的事；每步耗时记录在 `train_curve.csv` 的 `step_s` 列，事后可以查到是否变慢 |
| 2026-12-11 | 按设计修订实现代码：新增 `subsets.py`；重写 `run_experiments.py`（训练 / 评估两阶段、后台评估线程、`TRAINED` 标记、`--serial`）、`aggregate.py`（`checkpoint_results.csv`、最佳 checkpoint）、`check_subset.py`；`lerobot_eval_det.py` 增加必填参数 `--num-threads`；`chance_baseline.py` 改用测试集的 200 个起始状态；冒烟测试改为两个 run（n10_s1、n10_s2），以便覆盖训练与评估的重叠。预注册纳入 E3（N₅₀ / N₉₀ 拟合）和 E4（成功门槛敏感性） | 用户决定纳入两项探索性分析；T2、T3 检查结果见测试计划 |
| 2026-12-10 | **实验设计修订（研究评审后，用户采纳第 1、2、3、4、7 项；在任何正式实验之前）：** ① 子集改为每个种子一个随机排列，留出集改为随机抽 10 条，最大 N 由 200 改为 196；② 测试集由 50 回合增至 200 回合；③ 10k、20k、40k 都做闭环评估，另设 50 回合的选择集（种子 2000+）；④ 训练与评估并行，评估固定 6 线程，新增 `TRAINED` 标记以便只重做评估；⑦ 新增 `preregistration.md`。G5 取消，新增 G3b | ① 示范按录制顺序编号，固定取前 N 条会把"数据量"和"数据质量"混在一起，且 3 个种子用同一组示范，测不到"采到哪些示范"的方差。（录制顺序上的平均长度：0–24 条 126.9、25–49 条 122.5、50–99 条 112.2、100–149 条 131.6、150–205 条 129.0，没有单调趋势，但长度不等于质量，随机化从设计上排除这个问题。）② 50 回合时成功率标准误约 ±7 个百分点，200 回合约 ±3.5；评估在 CPU 上很便宜。③ 离线误差难以预测闭环成功率，"步数 vs 数据"的混杂需要直接测量；用测试集选 checkpoint 会有选择偏差。④ 多出的评估约 10 分钟 / run，并行后总时间基本不变。⑦ 证明分析方案早于结果 |
| 2026-12-10 | 命令模板：`--eval_freq` → `--env_eval_freq=0`；删除 `--wandb.enable`；加 `--log_freq=100`、`--save_freq=5000`、`--num_workers` | 对照 LeRobot 0.7.0 源码（`configs/train.py`），0.7.0 改用 trackio，`env_eval_freq` 默认 20,000 |
| 2026-12-10 | 评估加 `--eval.use_async_envs=false` | 冒烟测试：异步环境要用 `forkserver` 启动子进程，Windows 不支持（`ValueError: cannot find context for 'forkserver'`）。PushT 每秒约 550 步，同步执行无明显影响 |
| 2026-12-10 | 训练加 `--cudnn_deterministic=true`；评估改在 **CPU** 上运行，并通过 `scripts/lerobot_eval_det.py` 启动 | 冒烟测试：同一种子重跑，训练 loss 和评估结果都不同。开启 cuDNN 确定性后训练逐位相同（模型权重哈希一致）。评估在 GPU 上即使开启全部确定性开关仍有差异（同一模型两次的单回合最大奖励 0.134 和 0.117），在 CPU 上逐位相同，且速度一样（每回合约 1.05 s）。现在整个流程端到端可复现：两次完整运行的权重、loss、`episodes.csv` 逐字节相同 |
| 2026-12-10 | `common.py` 在导入时把 `HF_HOME` 默认设为 `D:\cache\huggingface` | 冒烟测试中，在 `setx` 之前打开的终端里运行时，主进程把数据集缓存写到了 C 盘（已删除那两个新建目录） |
| 2026-12-10 | **冒烟测试实测（G2/G3 的依据）**：每步 0.0448 s（已开确定性），训练启动 34 s，评估每回合 1.05 s + 启动 8 s，checkpoint 590.8 MB。估算单次 T（含离线误差约 1 min）：20k 步 17.5 min，40k 步 32.4 min | 按 G2 规则：9 × T(20k) = 2.6 h ≤ 10 h，且 9 × T(40k) = 4.9 h ≤ 10 h → **用 40k 步**；按 G3：15 × T(40k) = 8.1 h ≤ 12 h → **包含扩展实验**。硬盘：15 个 run × 8 个 checkpoint ≈ 69 GB（D 盘约 340 GB 可用）。用户已确认，`steps` 改为 40000 |
| 2026-12-10 | 新增 `scripts/offline_val.py` 并接入流程；`val_curve.csv` 增加 `train_l1_first` 列 | 冒烟测试通过：与 ACT `forward()` 的 `l1_loss` 一致、重跑逐字节相同、`aggregate` 正确生成 `val_curves.csv` 和 `val_l1_final`、`val_l1_best_step` |
| 2026-12-10 | 训练改用 `scripts/lerobot_train_win.py` 启动（替代直接调用 `lerobot-train`），评估用 `python -m lerobot.scripts.lerobot_eval` | LeRobot 每次保存 checkpoint 都会创建 `checkpoints/last` 符号链接；本机没有符号链接权限（实测 WinError 1314），训练会在第一次保存时崩溃。启动脚本只把 `update_last_checkpoint` 换成写 `last.txt`，训练逻辑不变 |
| 2026-12-10 | 命令中加 `--dataset.revision=v3.0`、`--trackio.enable=false`（显式写出）；子进程设置 `TQDM_DISABLE=1` | 固定数据集版本；让日志保持逐行、体积小 |
| 2026-12-10 | `episodes.csv` 的 `env_seed` 由 `eval_seed + episode_ix` 推出 | `eval_info.json` 的 `per_task[].metrics` 只保留回合顺序的奖励和成功列表，不保留每回合种子；源码中第 i 回合的种子就是 `start_seed + i` |
| 2026-12-10 | `git_dirty` 也把 `scripts/`、`configs/` 中未跟踪的文件算作"有修改" | 否则新写但未提交的脚本会被记录成"干净"的 commit |
| 2026-12-10 | T1.4：命令模板中的全部参数已用 `--help` 确认存在（policy 下的参数需加 `--policy.type=act` 才显示）；T1.5：记录 ACT 默认超参数（2.1 节）；G2 增加"时间允许时用 40k 步"规则 | `push_to_hub` 默认为 True，必须显式关闭；学习率 1e-5 恒定，大 N 可能训练不足 |
| 2026-12-10 | 新增留出集 episode 200–205、中途 checkpoint、`parse_logs.py`、`offline_val.py`、`aggregate.py`、`analyze.py`；`results.csv` 改为由 run 目录派生 | 数据充分性评审：原计划只保存平均值，无法做置信区间、配对比较、失败模式和过拟合分析 |
