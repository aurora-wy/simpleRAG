# Phase 6 · 同样花 24 个候选，查宽还是查深？

上一轮有 51/208 条规划回复触发兜底，其中 50 条有多余分隔符。调查题的 Focus 把入窗覆盖从 83.33% 提到 90.28%，也出现已经读到新类名却又搜一遍旧名的情况。本轮要分别检验第三次检索、停搜和定向短查询。

## 集群入口

把 phase6.zip 上传到 deep3 的 ~/simpleRAG/PJ2/，与 run.py 同级。在 tmux 内执行。

```bash
cd ~/simpleRAG/PJ2
conda activate cv
python -m zipfile -e phase6.zip .
nvidia-smi
# 仅当 0 号卡可用且需要自行选卡时执行下一行
export CUDA_VISIBLE_DEVICES=0
bash phase6/start.sh
```

复用已缓存的模型、语料和环境。启动脚本先运行 6 个 CPU 测试，若有 runs/phase5/plans.csv 则回放旧回复，再用前 3 题试跑 deep。通过后跑下表五组，按组校验并自动打包。完成后下载 READY 行所示的 phase6_results.tar.gz。同名包已存在时新包带时间戳。

中断后再次运行 `bash phase6/start.sh`。已核验的整组会跳过，不并发启动同一批。若某组输出残缺或策略散列不一致，先保留失败日志，移走对应残缺目录，确认原因后重试。换策略版本时应另存整批旧结果。试跑若全部解析失败，脚本停止并留下 smoke.csv。

| 单独运行 | 内容 |
|---|---|
| python -B -u phase6/experiment.py smoke | 3 题三轮生成，输出与正式组隔离 |
| python -B -u phase6/experiment.py formal | 只运行 §2.5 四组，生成 formal_ 前缀汇总 |
| python -B -u phase6/experiment.py all | 四组加 plain 消融，同时生成完整汇总 |
| python -B -u phase6/experiment.py audit | 重核五组已有结果，需缓存分词器，无 GPU 推理 |
| python -B phase6/parse_audit.py ../phase5_results.tar.gz | 从历史包回放解析，若包在其他位置可换路径 |

## 实验矩阵

所有组使用 investigation 同一批 24 道题、完整原问起步、extended、最终窗口 2,000 token、规划输出 96 token、回答输出 256 token。共 120 道次检索流程，48 次正式回答。试跑另计。

| 条件 | 请求 | 回答 | 主要比较 |
|---|---|---:|---|
| two | 8+8 | 24 | 两轮基线 |
| deep | 8+8+8 | 24 | 相比 two，第三次搜索新增和丢失什么，额外花了多少 |
| stop | 最多 8+8+8 | 0 | 与 deep 逐题比较提前停搜的损益 |
| wide | 8+16 | 0 | 与 deep 同花 24 个候选，第二轮更宽能否替代第三轮 |
| plain | 8+8+8 | 0 | 额外消融，仅关闭未读到迁移映射时的定向查询，保留已读新名传递 |

### 控制变量与判定

- 每次搜索沿用等权 BM25 与 E5 的 RRF，c=60。合并时按首次出现去重，只为新 ID 计算原问精排分，最终按分数降序贪心放入完整片段。相同片段跨轮出现仍按请求数计费。
- 首轮最多读 6 段、1,200 token。需要第三轮时再读至多 6 段，优先读第二次搜索最靠前的未读命中，再优先新片段。两次合计不超过 2,400 token。每次规划都只传入已读片段，第二次规划携带上次查询的简短提示。固定路线收到 ENOUGH 也继续查。
- 提示第一行要求 ENOUGH 或 MORE，第二行要求备选查询。保留多行及多分隔符中的有效词。空回复、未知判断或没有可用查询时默认继续，回退到原问技术实体和末尾完整词。旧格式解析仅用于诊断，能拆出词不等于检索有效。
- 按通用迁移词和标识符形态，从原问挑选旧名称候选。若已读到标题指向迁移且首列精确匹配的映射行，把新名带进查询。若尚未读到，guide 开启时最多一次用标识符加 migration guide 检索。其余用模型备选。规则仍可能把相关名称当旧名。不能读取金标准作决策。
- stop 先判断有效 ENOUGH 且有实读证据，再判断与任一既往查询文本和 K 完全相同。分别记为 model 和 repeat。其余继续。提前停搜损失按同题 deep 路线实际能补回的证据计算。
- 以 deep 为参照核验相同首轮、two 前两轮、wide 第二轮查询和 stop 已执行前缀。K 改变会改变 RRF 排名，不假定 wide 的前 8 条与 deep 一样。plain 允许从第二次搜索开始分叉。用课程分词器和记录的检索、精排、规划返回值回放读证据与选段，核验预算、题号、数据和策略散列。

## 结果怎么读

各组在 runs/phase6/ 下保留 summary.json 和 traces.jsonl。commands.log 只记录实际启动的命令。formal_ 表是前四组完成时的快照，五组都完成后用无前缀表。

1. summary.csv 按全量、来源数和 deep 首轮齐全与否分组。覆盖按题平均，third_new、third_kept 是第三轮新增要点数及其中最终入窗的数量。区分候选齐全和最终齐全。
2. pairs.csv 方向为左组到右组。先看 wide→deep 的逐题入窗得失，再回到 two→deep 区分新增和挤出。plain→deep 看定向查询的净收益。cases.csv 给出同一题各组命中的要点编号，从 1 开始。
3. stop_summary.csv 给出各组分母、停搜原因、节省的总请求和阅读量，以及损失的完整候选题和完整入窗题。stops.csv 是逐题数据。plans.csv 中 executed=0 的查询没有执行，status 为 clean、salvaged 或 fallback。runtime.csv 保留缓存与时间，模型开销优先比较请求、精排对和 token。
4. 从 stops.csv 优先选丢失完整证据的题。若没有，选第三轮有净新增的题。用 `python replay.py runs/phase6/deep 题号 --show-text` 与 wide、stop 同题对照。检查新实体是否读到、是否进入查询、是否找回并留在上下文。

Phase 5 和 Phase 6 同时改变了提示、首轮候选与预算，跨阶段只作参照。判断动因用同阶段受控对照。后续计划见 PLAN.md。
