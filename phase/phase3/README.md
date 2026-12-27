# Phase 3　精排与上下文选择

把 phase3 文件夹放在 PJ2 下，与 run.py、phase2、runs 同级。在 PJ2 目录执行。保留已跑完的 runs/core/rrf/summary.json 和 traces.jsonl，原始文件不会被修改。本阶段只做 §2.2。solution.py 是独立的阶段实现，保留 §2.1 的检索与基线选段，未实现 §2.3 和多轮检索。

## 集群入口

```bash
cd ~/simpleRAG/PJ2
conda activate cv
# 如果集群已经指定了可见设备，保留它的设置。否则选一张可用的卡。
export CUDA_VISIBLE_DEVICES=0
python -u phase3/experiment.py smoke && python -u phase3/experiment.py run
```

smoke 先检查已有的 80 题 RRF 基线，再在 650 token 下对 3 题运行精排、自定义选段和生成。run 顺序执行四组正式实验，每组均为 80 题检索、80 题生成，默认离线并复用缓存。实验全部完成后自动生成分析和人工抽审材料。对比质量时保留缓存计数，不要把不同缓存状态下的耗时直接当成算法速度差异。

重复执行 run 会检查并跳过已完成的正式组。如果目录里有旧配置或残缺记录，脚本会停止，先备份到其他目录再续跑。只要四组文件齐全，python phase3/experiment.py audit 可重新生成统计，不使用 GPU，不覆盖已有人工抽审。

## 实验变量

| 对照 | 固定 | 改动 |
|---|---|---|
| rrf_2000 与 rank_2000 | 等权 RRF Top-32、2,000 token、按序装入 | Qwen3-Reranker-0.6B 对 32 个片段打分，降序排列，同分沿用 RRF 顺序 |
| rank_2000 与 diverse_2000 | 相同精排输入顺序、2,000 token | 选段方法 |
| rank_650 与 diverse_650 | 相同精排输入顺序、650 token | 选段方法 |

配置只需要 rank.json 与 diverse.json 两份，窗口由命令行指定。rrf.json 用于校验 Phase 2 基线。每题只有一次 search、一次批量精排和一次 tools.select，不额外 read 或 rewrite。32 个精排对即使命中缓存也照常计费。

### 自定义方法

1. 先保留精排后排名最高且能完整放下的片段，避免短但次相关的片段挤掉首条证据。
2. 对剩余片段计算优先级。令 r 为从 1 起的精排名次，L 为片段估计 token，M 为 32 段的估计长度中位数，s 为与已选片段最大的 E5 余弦相似度。clip 将值限制在给定闭区间内。
   
   score = (1 / √r) × clip(M / L, 0.5, 2)^0.35 × (1 − 0.6 × clip((s − 0.90) / 0.10, 0, 1))

3. 优先尝试分数最高的候选，每加入一段就重新计算重复程度。长度奖励最多约 27%，仅在相似度大于 0.90 时降权，不直接删除同源片段。所有参数都在正式对照前固定，是待验证的选择。
4. 每次都按原精排相对次序组装，用 tools.count_context 核对含标题和引用编号的准确成本。两种方法都只放完整片段，都跳过放不下的候选。多样性和长度在这里组成一种联合策略，无法凭这四组单独归因给某一项。

## 结果检查

- runs/phase3/comparison.csv 给出五行可比的 80 题统计。先看入窗覆盖、完整入窗，再看引用覆盖、格式和截断。
- checks.txt 记录全题核对结果。若候选 ID、查询、精排顺序、配置或题目集合不一致，脚本会报错。
- paired.csv 逐题对齐，列出新增和丢失的要点序号，从 1 开始。同题内可能同时有得有失。
- ranks.csv 逐个支持片段跟踪精排前后的名次、入窗与引用。一个要点允许多个支持片段，不能直接以表行数作为要点总数。
- 优先回放 bridge-godot-physics-dependent 和 fs-angular-77498094。用 python replay.py runs/phase3/rank_2000 题号 --show-text 逐题核对。

## 650 token 人工盲审

事先规定只看 freshstack 题，按两方法最终片段 ID 集合是否变化分两组，各按题号字典序取前两题。不足四题则从余下题号顺序补足。抽样不读取回答内容或评分。每题独立随机打乱 A、B 映射，标注前暂不打开 open_after_scoring.json，也不要先查看对应方法的原始答案。

在 runs/phase3/review/ 阅读四份题目文本和原文，填写 answer_review.csv 的后四列，每个要点分别评判答案正确性与引用是否直接支持，各记 0 或 1，遗漏都记 0。写明实际核验的片段 ID 及理由，没有对应引文时注明缺失。至少记录一处版本、语义或返回值的原文依据。不要改动前三列，保存为 UTF-8 CSV。完成后运行以下命令揭盲汇总。

```bash
python phase3/experiment.py reveal
```

若要把结果带回本地，运行 tar -czf phase3_results.tar.gz runs/phase3 phase3。打包前确认这些目录下没有无关文件。
