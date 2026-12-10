# 环境安装计划（Environment Setup）

> 本文件定义**要装什么、装哪个版本、按什么顺序装、每一步怎么验证**。安装分 8 个阶段（E0–E7），**每个阶段的验证全部通过后才进入下一阶段**。每完成一个阶段，在文末的"安装记录"里填一行。
>
> 相关文档：[implementation_plan.md](implementation_plan.md) · [testing_verify_plan.md](testing_verify_plan.md)

## 0. 版本选择（2026-12-10 在 PyPI 和 PyTorch 官方仓库核对）

| 组件 | 版本 | 为什么选这个版本 |
|---|---|---|
| NVIDIA 驱动 | 621.47（已装） | `nvidia-smi` 显示最高支持 CUDA 13.5，可以运行 cu130 的 PyTorch |
| Miniconda | 最新版 | 用来创建独立环境，并从 conda-forge 安装 FFmpeg |
| Python | **3.12** | LeRobot 0.7.0 要求 `Python >= 3.12`。最初计划里写的 3.10 已经过时；系统自带的 3.9 不能用 |
| FFmpeg | **7.x**（conda-forge） | torchcodec 在 Windows 上需要 FFmpeg 的共享库来解码数据集视频 |
| PyTorch | **2.14.0 + cu130** | LeRobot 0.7.0 要求 `torch >= 2.7, < 2.16`，同时要求 `torchcodec < 0.18`。torchcodec 0.17 和 torch 2.14 是同期发布的，选 2.14 兼容风险最小；最新的 torch 2.15 对应的 torchcodec 1.0 被 LeRobot 排除了 |
| torchvision | **0.29.0 + cu130** | 与 torch 2.14 配套 |
| LeRobot | **0.7.0**，extras：`pusht,training,evaluation` | 当前最新版。`pusht` 会带上 gym-pusht 和数据集依赖；`training` 带上训练依赖（accelerate 等）；`evaluation` 带上 PyAV |
| gym-pusht | 0.1.8（由 LeRobot 自动安装） | LeRobot 要求 `>= 0.1.8, < 0.2.0` |
| torchcodec | 0.17.x（由 pip 自动解析） | LeRobot 在 Windows 上要求 `>= 0.7.0, < 0.18.0` |
| Git | 2.47.1（已装） | |

**版本原则：** 安装时**锁定上表的版本号**，不使用"最新版"。装好之后导出完整的依赖列表（E7），实验期间不再升级任何包。

## E0. 前置检查（不安装任何东西）

**命令（PowerShell）：**

```powershell
nvidia-smi
git --version
Get-PSDrive C, D | Select-Object Name, Free
```

**通过标准：**
- [ ] `nvidia-smi` 显示 RTX 4070 SUPER，CUDA 版本 ≥ 13.0
- [ ] Git 可用
- [ ] C 盘和 D 盘各有 ≥ 20 GB 可用空间（conda 环境约 8 GB，数据集与 checkpoint 约数 GB）

**电脑设置（一次性）：**

```powershell
powercfg /change standby-timeout-ac 0     # 插电时永不睡眠
powercfg /change hibernate-timeout-ac 0
git config --global core.longpaths true   # 避免 Windows 路径过长的问题
```

## E1. 使用已有的 Miniconda，把新环境和缓存放到 D 盘

电脑上已经装有 Miniconda（`C:\Users\liyou\miniconda3`，conda 25.5.1，已有 5 个其他环境）。**不再安装第二个 Miniconda**：两个 conda 会争抢 PATH、`conda init` 和 Anaconda Prompt 的快捷方式，很容易用错。

做法：继续用已有的 conda，但是**新环境用 `-p` 指定路径建在 D 盘**，pip 和 Hugging Face 的缓存也放到 D 盘。这样不影响已有的环境，也不占 C 盘。

1. 之后所有命令都在开始菜单的 **Anaconda Prompt** 里运行。
2. 把 pip 和 Hugging Face 的缓存放到 D 盘（运行一次即可，之后**新开**的终端才会生效）：

```powershell
setx PIP_CACHE_DIR "D:\cache\pip"
setx HF_HOME "D:\cache\huggingface"
```

3. （可选，释放 C 盘空间）conda 的包缓存 `pkgs\` 占了约 30 GB。先预览能清掉多少，确认后再执行；清理只删缓存，不影响已有的环境：

```bash
conda clean --all --dry-run
conda clean --all
```

**验证（新开一个 Anaconda Prompt）：**

```bash
conda --version
conda info --base
echo %PIP_CACHE_DIR% %HF_HOME%
```

**通过标准：**
- [ ] conda 25.x，base 是 `C:\Users\liyou\miniconda3`
- [ ] 两个缓存变量都指向 `D:\cache\...`

## E2. 创建 Python 3.12 环境并安装 FFmpeg

环境建在 `D:\conda_envs\lerobot`。因为用的是路径而不是名字，激活时也要写完整路径：

**必须只用 conda-forge 一个渠道**（`--override-channels --strict-channel-priority`），而且 Python 和 FFmpeg 要在同一条命令里一起装：

```bash
conda create -y -p D:\conda_envs\lerobot --override-channels -c conda-forge --strict-channel-priority python=3.12 "ffmpeg=7"
conda activate D:\conda_envs\lerobot
```

> **踩过的坑（2026-12-10）：** 第一次先从默认渠道装 Python，再从 conda-forge 装 FFmpeg，结果默认渠道带来的 `vc14_runtime 14.44` 比 conda-forge 的 FFmpeg 需要的 `14.52` 旧。安装时出现大量 `g_module_open() failed ... The specified procedure could not be found`，`ffmpeg.exe` 一运行就以 `0xC0000139`（找不到 DLL 入口点）退出，没有任何输出。只用 conda-forge 重建后问题消失。

**验证：**

```bash
python --version
where python
ffmpeg -version
```

**通过标准：**
- [ ] `python --version` 是 3.12.x
- [ ] `where python` 的第一行是 `D:\conda_envs\lerobot\python.exe`（而不是系统的 Python 3.9 或 conda 的 base）
- [ ] `ffmpeg -version` 显示 7.x
- [ ] FFmpeg 能编码并解码一段 AV1 测试视频（证明编解码库能正常加载）：
  ```bash
  ffmpeg -hide_banner -loglevel error -f lavfi -i testsrc=duration=1:size=96x96:rate=10 -c:v libsvtav1 -y %TEMP%\t.mp4 && ffmpeg -hide_banner -loglevel error -i %TEMP%\t.mp4 -f null - && echo AV1 OK
  ```
- [ ] `conda env list` 中能看到 `D:\conda_envs\lerobot`，原有的 5 个环境都还在

**失败怎么办：** 如果 `where python` 指向别处，说明没有激活环境，重新运行 `conda activate D:\conda_envs\lerobot`。

## E3. 安装 CUDA 版 PyTorch

```bash
pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu130
```

**验证：**

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -c "import torch, time; x=torch.randn(4096,4096,device='cuda'); torch.cuda.synchronize(); t=time.time(); [x@x for _ in range(50)]; torch.cuda.synchronize(); print(f'50 次矩阵乘法: {time.time()-t:.2f}s')"
```

**通过标准：**
- [ ] 输出 `2.14.0+cu130 13.0 True NVIDIA GeForce RTX 4070 SUPER`
- [ ] 矩阵乘法测试能跑完（预期远小于 5 秒；实测 0.29 秒）
- [ ] ResNet18（ACT 的视觉骨干）能在 GPU 上完成一次前向和反向传播：
  ```bash
  python -c "import torch, torchvision; m=torchvision.models.resnet18().cuda(); o=m(torch.randn(8,3,96,96,device='cuda')); o.sum().backward(); print('ok', tuple(o.shape))"
  ```

**失败怎么办：** 版本号没有 `+cu130`，或者 `is_available()` 是 `False`，说明装成了 CPU 版。先 `pip uninstall -y torch torchvision`，再重新运行上面的安装命令。

## E4. 安装 LeRobot 0.7.0

先写一个约束文件，把 torch 固定在 E3 装好的版本，然后再装 LeRobot：

```bash
(echo torch==2.14.0& echo torchvision==0.29.0) > torch-constraints.txt
pip install "lerobot[pusht,training,evaluation]==0.7.0" -c torch-constraints.txt
```

pip 会保留 E3 装好的 torch（它已经满足 LeRobot 的版本要求）。**这一步最容易出的问题是 torch 被悄悄替换成 PyPI 上的 CPU 版**，所以验证时第一件事就是重新检查 torch。

**验证：**

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
pip show lerobot gym-pusht torchcodec av | findstr /B "Name Version"
python -c "import lerobot, gym_pusht, torchcodec; print('imports ok')"
lerobot-train --help > NUL && echo train-cli ok
lerobot-eval --help > NUL && echo eval-cli ok
pip check
```

**通过标准：**
- [ ] torch 仍然是 `2.14.0+cu130`，`True`
- [ ] lerobot 0.7.0、gym-pusht 0.1.8、torchcodec 0.17.x、av 15.x
- [ ] 三个包都能 import
- [ ] 两个命令行工具都能运行
- [ ] `pip check` 输出 `No broken requirements found.`

**失败怎么办：**
- torch 被替换成 CPU 版：重新运行 E3 的命令（加上 `--force-reinstall --no-deps`），再验证一次。
- `import torchcodec` 报找不到 DLL：说明 FFmpeg 共享库没找到。确认已经激活环境、E2 的 FFmpeg 已安装；仍然不行就先跳过，在 E5 中改用 PyAV 解码（见下文）。

## E5. 数据集下载与视频解码

先确认数据集类的导入路径（LeRobot 不同版本的路径不同）：

```bash
python -c "from lerobot.datasets.lerobot_dataset import LeRobotDataset; print('import ok')"
```

如果报 `ModuleNotFoundError`，在 LeRobot 安装目录中搜索 `class LeRobotDataset` 找到正确路径，并把它写进安装记录。

**下载并读取（第一次运行会下载数据集，pusht 很小）：**

```bash
python -c "from lerobot.datasets.lerobot_dataset import LeRobotDataset as D; d=D('lerobot/pusht'); print('episodes', d.num_episodes, 'frames', d.num_frames, 'fps', d.fps); s=d[0]; [print(k, tuple(v.shape) if hasattr(v,'shape') else v) for k,v in s.items()]"
```

**通过标准：**
- [ ] 打印出 episode 数（预期约 206）、总帧数（预期约 25,650）、fps = 10
- [ ] 第 0 帧包含图像（形状类似 `(3, 96, 96)`）、`observation.state` 和 `action`
- [ ] 把实际的 episode 数和总帧数写入安装记录（实验计划中的数字以此为准）

**失败怎么办（视频解码出错）：** 改用 PyAV 解码再试一次：

```bash
python -c "from lerobot.datasets.lerobot_dataset import LeRobotDataset as D; d=D('lerobot/pusht', video_backend='pyav'); print(d[0].keys())"
```

如果 PyAV 可以而 torchcodec 不行，所有实验统一加 `--dataset.video_backend=pyav`，并写入 `configs/experiment.yaml` 和实现计划的变更记录。

## E6. PushT 仿真环境

```bash
python -c "import gymnasium as gym, gym_pusht; e=gym.make('gym_pusht/PushT-v0', obs_type='pixels_agent_pos', render_mode='rgb_array'); o,_=e.reset(seed=1000); print({k: v.shape for k,v in o.items()}); o,r,term,trunc,info=e.step(e.action_space.sample()); print('reward', r, 'info keys', list(info.keys())); print('frame', e.render().shape); e.close()"
```

**通过标准：**
- [ ] 观测里有 `pixels` 和 `agent_pos`
- [ ] `step` 返回奖励（覆盖率，0–1），`info` 中有 `is_success` 或类似字段
- [ ] `render()` 返回图像数组
- [ ] 用同一个种子运行两次 `reset(seed=1000)`，`agent_pos` 相同（评估种子能固定起始状态的前提）

## E7. 锁定并记录环境

```bash
cd "D:\OMSCS\9. PHY AI\Demonstration-Efficiency-Curve-project"
pip freeze > requirements-lock.txt
conda env export --no-builds > environment.yml
pip show torch lerobot gym-pusht torchcodec av numpy | findstr /B "Name Version"
```

**导出后必须手工修正三处（否则别人无法照着重建）：**
1. `pip freeze` 会把 conda 装的包写成 `packaging @ file:///home/conda/feedstock_root/...` 这样的本地路径 → 改成 `packaging==<版本号>`。
2. `torch==2.14.0+cu130` 只存在于 PyTorch 官方仓库 → 在两个文件里加上 `--extra-index-url https://download.pytorch.org/whl/cu130`（`environment.yml` 写在 `pip:` 列表的第一行）。
3. `environment.yml` 用 `-p` 导出时，`name` 是本机路径，还带有 `prefix:` 和 `defaults` 渠道 → 改为 `name: lerobot`，删掉 `prefix:` 行和 `defaults`。

**验证锁定文件与当前环境一致：**

```bash
pip install -r requirements-lock.txt --dry-run
```

应当全部显示 `Requirement already satisfied`，没有任何 `Would install`。

**通过标准：**
- [ ] `requirements-lock.txt` 和 `environment.yml` 已生成、已修正，并提交到 git
- [ ] `--dry-run` 不会安装或更改任何包
- [ ] 主要包的版本号已填入下面的安装记录

完成 E7 后，接着做 [testing_verify_plan.md](testing_verify_plan.md) 中的 **T1.4（核对 CLI 参数）** 和 **T1.5（核对 ACT 默认值）**，然后开始写代码。

## 从零重建环境（给报告读者和提交前的 T7.1 用）

```bash
conda create -y -n lerobot --override-channels -c conda-forge --strict-channel-priority python=3.12 "ffmpeg=7"
conda activate lerobot
pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu130
pip install "lerobot[pusht,training,evaluation]==0.7.0"
```

这段命令要原样写进 README。

## 安装记录

| 阶段 | 日期 | 结果 | 实际版本 / 输出 | 遇到的问题与解决方法 |
|---|---|---|---|---|
| E0 | 2026-12-10 | 通过（有条件） | RTX 4070 SUPER，12 GB，驱动 621.47，CUDA 13.5；Git 2.47.1；C 盘 17.4 GB，D 盘 344.3 GB；睡眠/休眠已是"从不"（高性能电源计划） | C 盘空间低于 20 GB → conda 装到 D 盘，pip/HF 缓存设到 D 盘（见 E1）；已设置 `core.longpaths=true` |
| E1 | 2026-12-10 | 通过 | 使用已有 Miniconda（conda 25.5.1，`C:\Users\liyou\miniconda3`）；`PIP_CACHE_DIR=D:\cache\pip`，`HF_HOME=D:\cache\huggingface`（用户级环境变量） | 不安装第二个 Miniconda；`conda clean` 暂未执行 |
| E2 | 2026-12-10 | 通过 | `D:\conda_envs\lerobot`：Python 3.12.16（conda-forge），FFmpeg 7.1.1，vc14_runtime 14.52；AV1 编解码测试通过；原有 5 个环境不受影响 | 第一次混用默认渠道和 conda-forge，FFmpeg 以 0xC0000139 退出 → 删除后只用 conda-forge 重建 |
| E3 | 2026-12-10 | 通过 | torch 2.14.0+cu130，torchvision 0.29.0+cu130，CUDA 13.0，cuDNN 9.24；`is_available()=True`；50 次 4096² FP32 矩阵乘法 0.29 s（约 23.6 TFLOPS）；ResNet18（ACT 的视觉骨干）在批大小 8、96×96 输入下前向和反向传播正常 | 附带装了 numpy 2.5.4，超出 LeRobot 要求的 `< 2.3`，预计 E4 安装时会被降级，E4 时确认 |
| E4 | 2026-12-10 | 通过 | lerobot 0.7.0，gym-pusht 0.1.8，torchcodec 0.17.0（CPU 解码版），av 15.1.0，numpy 2.2.6，gymnasium 1.4.0，accelerate 1.16.0；torch 仍为 2.14.0+cu130 且 GPU 可用；两个 CLI 均可运行；`pip check` 无冲突；torchcodec 与 PyAV 都能解码 AV1 测试视频（不激活环境也可以） | 安装时用约束文件把 torch/torchvision 固定为 2.14.0/0.29.0，防止被替换；numpy 按预期从 2.5.4 降到 2.2.6；opencv-python 4.14 与 opencv-python-headless 4.13 同时被装上（两者共用 `cv2`），基本操作测试正常，先不处理，E6 渲染时再留意 |
| E5 | 2026-12-10 | 通过 | 导入路径 `lerobot.datasets.lerobot_dataset`；数据集格式 v3.0，snapshot `b1c3ecba…`；**206 条示范，25,650 帧，10 fps**；每条长度 49 / 124.5 / 246（最短/平均/最长）；前 N 条的帧数：10→1,347，25→3,172，50→6,235，100→11,844，200→24,892；图像键 `observation.image`（解码后为 3×96×96 float32），`observation.state` 和 `action` 都是 2 维；随机读取 200 帧用时 0.16 s；torchcodec 和 PyAV 解出的第一帧相同；只加载前 10 条时正好得到 1,347 帧、episode 0–9 | Windows 不支持符号链接，HF 缓存用复制方式存储（数据集只有约 10 MB，无影响），可设 `HF_HUB_DISABLE_SYMLINKS_WARNING=1` 关掉警告；未登录 HF 的速率提示可忽略 |
| E6 | 2026-12-10 | 通过 | 观测 `pixels`（96×96×3 uint8）+ `agent_pos`（2 维）；动作空间 Box(0, 512, 2)；每回合最多 300 步；`info` 含 `is_success` 和 `coverage`；奖励 = `clip(coverage/0.95, 0, 1)`，成功门槛为覆盖率 > 0.95（见 `gym_pusht/envs/pusht.py` 第 181、257–258 行）；`render()` 返回 680×680 画面，内容正确；`reset(seed=1000)` 两次及在新环境实例中起始画面完全相同，种子 1001 不同；随机策略跑满 300 步仅 0.55 s | 两个 OpenCV 包并存对渲染和保存图像没有影响（实际加载的是 cv2 4.14.0）；单个随机回合的最大奖励只有 0.016；更正：一个回合不足以说明机会水平，已在 50 个评估起始位置上补测（随机动作 `avg_max_reward` 0.093、原地不动 0.049，成功率均为 0%），见 testing_verify_plan.md T4.6 |
| E7 | 2026-12-10 | 通过 | `requirements-lock.txt`（78 个 pip 包）和 `environment.yml` 已生成于项目根目录；关键版本：torch 2.14.0+cu130、torchvision 0.29.0+cu130、torchcodec 0.17.0、lerobot 0.7.0、gym-pusht 0.1.8、gymnasium 1.4.0、numpy 2.2.6、av 15.1.0、accelerate 1.16.0、python 3.12.16、ffmpeg 7.1.1；`pip install -r requirements-lock.txt --dry-run` 全部已满足；`pip check` 无冲突 | 导出后修正了三处（见上文 E7）：`packaging @ file://...` → `packaging==26.4`；加 PyTorch cu130 索引；`environment.yml` 去掉本机路径、`prefix` 和 `defaults`。尚未提交到 git |
