# traceBranch · FOS-01 服务器操作指引

关联 [[PLAN-03 未来结果敏感性与同前缀分叉实验]]。只使用 MATH 原始 fit 中冻结的 100 题。每题两阶段、高低竞争各一个位置，Top-3 干预，每个候选独立续写 4 次。smoke 10 题共 480 条，full 包含 smoke 共 4,800 条。不会改写原始回放记录。

## 1. Windows 同步代码

先核对本地项目，以下命令将项目文件上传到服务器同名目录。首次上传或确认远端无独立改动后执行。

```powershell
Set-Location E:\Research\LLMCoT\methods\traceBranch
ssh wxh@rtx6000.yangtan.top "mkdir -p ~/projects/traceBranch"
scp -r analysis.py decoder.py experiment.py grading.py requirements.txt README.md scripts data tests wxh@rtx6000.yangtan.top:~/projects/traceBranch/
```

## 2. 服务器检查

```bash
conda activate ood-repro
cd ~/projects/traceBranch
ls -l scripts/*.sh data/paired.jsonl
nvidia-smi
export GPU=1
export DATA_ROOT=/home/wxh/wdl/data
export SOURCE_DIR=$DATA_ROOT/results/OODmethod/full-math-fisher-v1/qwen3-math
export LOG_DIR=$DATA_ROOT/logs/traceBranch
export RESULT_ROOT=$DATA_ROOT/results/traceBranch
export RUN_ID=fos01_qwen3_math_v1
export BATCH=12 BUDGET=2048 SEED=42
export MODEL_PATH=$(python -c 'import os,json; print(json.load(open(os.environ["SOURCE_DIR"]+"/manifest.json"))["settings"]["model"])')
ls "$MODEL_PATH/config.json"
CUDA_VISIBLE_DEVICES=$GPU python -c 'import torch, transformers, math_verify; from transformers import Qwen3ForCausalLM; from grading import grade_math; print(torch.__version__, transformers.__version__, torch.cuda.get_device_name(),torch.cuda.is_bf16_supported()); assert grade_math("0.5","1/2")[0]'
python -m pytest -q
bash scripts/run.sh check
```

GPU=1 是示例，按 nvidia-smi 调整。模型必须是与原回放一致的 Qwen3-8B 本地快照。路径失效时手动 export MODEL_PATH 指向该快照。check 只检查清单、原记录哈希及位置，应输出 100 questions / 400 anchors / 4800 continuations。环境参考旧回放 torch 2.5.1+cu121、transformers 4.51.3，需支持 BF16。如依赖缺失，建议先克隆环境再安装，避免改变原实验环境。

```bash
conda create -n tracebranch --clone ood-repro
conda activate tracebranch
python -m pip install -r requirements.txt
```

## 3. Smoke

```bash
bash scripts/launch.sh smoke
tail -f "$LOG_DIR/${RUN_ID}_smoke.log"
```

launch.sh 已用 nohup，打印 PID 并追加保存 stdout 和 stderr。Ctrl+C 仅退出 tail。每个位置完成 12 条后写一个 JSON。检查进度及摘要：

```bash
find "$RESULT_ROOT/$RUN_ID/points" -name '*.json' | wc -l
cat "$RESULT_ROOT/$RUN_ID/smoke_summary.json"
```

预期 points=40、trials=480、paired_questions 最多 10。检查 mismatches、tie、prefix_boxed、forced_eos、budget、unparsed、grader_errors。抽查 points/ 下的 pieces、probs、answer、parsed、status，重点查看低竞争位置强制替换是否破坏 LaTeX。大量错位、截断或解析失败时先暂停扩跑。smoke 不用于证明效果。

## 4. Full 与续跑

```bash
bash scripts/launch.sh full
tail -f "$LOG_DIR/${RUN_ID}_full.log"
```

同一 RUN_ID 同一时间只能跑一个进程。相同配置自动跳过完整点，若中断，重新执行启动命令。OOM 时先将 BATCH 改为 4 或 2，并更换 RUN_ID。BATCH 表示同时续写的条数，候选数与重复数不变。改模型、路径、预算、batch、seed、生成代码或关键依赖后需使用新 RUN_ID。若因 smoke 改协议，开发题需与正式确认集区分。

## 5. 结果与复核

```bash
cat "$RESULT_ROOT/$RUN_ID/full_summary.json"
bash scripts/run.sh analyze
```

analyze 只重算完整 400 点统计。full_points.csv 记录各候选正确率、U、A、U_prob、原轨迹特征及质量标记。full_summary.json 的 delta_U 为每题两个阶段高竞争减低竞争的平均校正敏感性，ci95 按题重采样 3000 次。问题必须四点有效，原赢家不匹配、前缀已有完整 boxed 答案或判分器故障均排除该配对题。检查排除数量及分组偏差。无法解析按错，预算耗尽以已有完整回答判分，强制 EOS 直接结束。判分器异常重试，仍失败的记录可在重跑阶段复判。原始轨迹使用 greedy，续写用 T=0.7、top-p=0.9，原赢家也重新随机续写。负 U 估计保留。A 是原赢家相较三个候选平均值的优势。高 U 只说明替换影响结果，不能单独判错。

回传数据（Windows PowerShell，默认 RUN_ID）：

```powershell
scp -r wxh@rtx6000.yangtan.top:/home/wxh/wdl/data/results/traceBranch/fos01_qwen3_math_v1 E:\Research\LLMCoT\methods\geoResults\
```
