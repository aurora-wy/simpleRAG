# Phase 4　调查题单轮诊断、候选数扫描与切段对照

将 phase4.zip 放到 deep3 的 ~/simpleRAG/PJ2 目录。它与 run.py 同级。使用 Phase 3 跑通的 cv 环境、模型缓存和 Phase 2 的 runs/core/rrf/。本包只新增 phase4/，不覆盖以前的策略和实验。

## 运行

在 tmux 窗口操作。以下假设 0 号卡可用，若集群已经分配可见设备则省略 export 那行。

```bash
cd ~/simpleRAG/PJ2
conda activate cv
python -m zipfile -e phase4.zip .
nvidia-smi
export CUDA_VISIBLE_DEVICES=0
python -u phase4/experiment.py smoke && python -u phase4/experiment.py all
```

首次解压使用上面的命令。之后续跑只需在同一目录和环境中执行最后一行的 all 部分。脚本离线加载缓存，按组串行执行。smoke 用真实分词器核对 43 篇文档的八种切法，随后用 structure_96 检索和生成两题，结果在 runs/ 下带时间戳的独立目录。smoke 不计入正式分母。若卡很紧张，可以先单独执行 investigation。

| 子命令 | 执行内容 | 目的 |
|---|---|---|
| investigation | 24 题，单轮等权 RRF 32，精排 32 对，按序装入 2,000 token，不生成 | 对照不同来源数的候选覆盖和入窗覆盖，定位证据损失。后续仍需做多轮实验 |
| scan | core 80 题，等权 RRF，按序装入 2,000 token，无精排。复用 K=32，新增 K=8、16、64 仅检索 | 完成 §2.5 候选数扫描。只有 K=64 使用 extended，上下文保持不变 |
| chunk | 160、96 token 各四种切法。等权 RRF 16，按序装入 650 token，无精排，每组 20 题全部生成 | 完成 §2.3 的八组运行，记录实际边界和索引成本 |
| all | 依次执行以上三组 | 共新跑 12 个条件，安排 160 次最终回答，复用缓存 |
| audit | 对已有三组运行重新核验并生成 CSV | 需要本地 Qwen 分词器缓存，无需 GPU 推理 |

每个子命令都可单独执行，例如 `python -u phase4/experiment.py scan`。同一目录内避免同时启动两个批次。已有组经校验后跳过。配置、策略散列、数据、题号、候选数或轨迹不符时会停止。若某组有残缺结果，先保留日志，确认原因后将该组目录移到 runs/phase4 外，再执行 all。若缺少 runs/core/rrf/summary.json 或 traces.jsonl，请从 Phase 2 原始结果恢复，可先独立运行 chunk。

## 切段对照

- fixed 按目标 token 数切，保留短尾块。overlap 分别重叠 40 和 24 token，步长 120 和 72。
- structure 识别 RST 标题下划线、空行后的顶格段落、代码和标签页指令。尽量将缩进代码与指令放在一起，相邻短段能放下就合并。遇到标题且当前段已达目标的一半时优先另起一段，超长结构用固定窗口切开。
- shuffle 对每篇文档独立打乱 structure 在原文 token 坐标下的段长序列，种子由 20261225 和文档 ID 组成，保留原文顺序。若只有一段或所有段等长，边界可能不变。length_check.csv 的 changed 标记实际变化。切完再分词会影响实际索引 token 总数，报告使用框架给出的倍率。

## 结果与下一步

所有汇总在 runs/phase4/。每个新条件保留 summary.json 和 traces.jsonl，commands.log 记录本驱动新发起的 run.py 命令。K=32 原始轨迹仍在 runs/core/rrf/。评估标签仅用于运行后的诊断。

1. 先看 investigation.csv 和 investigation_points.csv。retrieval 表示候选池未覆盖，selection 表示候选有支持但未入窗，kept 表示已入窗。best_rank 从 1 开始计精排后的最高支持名次。按要点计数有利于排查具体案例，报告得分以框架逐题平均为准。若多来源题在召回阶段损失更大，优先测试证据引导的第二跳。若主要损失在入窗，先研究精排和选段。
2. 查看 scan.csv、scan_questions.csv 与 scan_changes.csv。对比 K=64 新召回但没有入窗的要点，回放排名和剩余预算。两路各自取前 K 再融合，K 变化也可能改变原候选顺序。
3. 在 chunking.csv 比较 structure 和 shuffle，结合 fixed 和 overlap 判断边界收益和索引开销。用 boundaries.csv 挑一题解释切点，再找一题检查反例。每行对应一个可替代证据区间，point 列从 1 开始，四个标记按整个证据要点计算，同一要点的多个区间不能重复计分。

```bash
python replay.py runs/phase4/structure_96 save-path --show-text
python -u phase4/experiment.py audit && tar --exclude='*/__pycache__' -czf phase4_results.tar.gz runs/phase4 phase4
```

打包后从 ~/simpleRAG/PJ2/ 下载 phase4_results.tar.gz。这个压缩包用于下一轮分析。课程最终提交还需要此前各阶段正式结果、人工抽审、报告和统一策略。
