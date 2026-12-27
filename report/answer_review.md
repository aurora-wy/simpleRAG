### 650 token 窗口下的开放题抽审

固定候选和精排顺序，按两种选段策略的入窗片段集合是否变化，将 FreshStack 开放题分成两组。读取回答前，按题号升序从每组各取前两题。每题独立随机分配 A、B，按原文分别判断要点是否答对、实际引用是否直接支持，遗漏两项均记 0。评分完成后揭晓方法。4 题共 12 个要点，两种方法合计 24 条判断。

| 选段方法 | 要点正确率 | 引用支持率 |
|---|---:|---:|
| 按精排顺序装入（rank） | 2/12（16.7%） | 1/12（8.3%） |
| 多样性选段（diverse） | 3/12（25.0%） | 2/12（16.7%） |

差距来自同一个要点。两种回答都建议移除 `entryComponents`，只有 diverse 解释了为什么。它引用的 Angular 升级指南（`recommendations.ts_29865_37335#890`）明确写道 “They are no longer required with the Ivy compiler and runtime.” 另一个案例揭示了阅读环节的损失。两种回答都引用了含有 `viewportScroller.setOffset(config.scrollOffset)` 的源码（`router_module.ts_0_8886#6544`），却都称问题尚未解决，漏掉了可直接调用的方法。四题均来自 Angular，单个要点的差异不足以说明哪种选段策略整体更优。
