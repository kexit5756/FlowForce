---
name: flowforce-literature
description: 检索肌电估力、生成模型加速及通道容错的论文与专利，复核引文并离线重放相关工作综述。
---

# FlowForce 文献检索与复放

在仓库根目录使用 Python 3.10 及以上版本。默认不联网，不需要密钥，仅读写仓库中的检索记录与结果。

## 复放已提交综述

```bash
python agent/run.py --replay
```

程序依据[基础索引](sources.json)、[补充索引](extra.json)和[检索树](trace.json)复算每一步的父节点、得分和新增结果，再核验[定稿](response.json)中的引用编号。只有检索命中且有核对笔记的条目可以引用。生成 `results/agent/replay.md`，逐字节核对[已提交综述](../related_work.md)。该步骤验证可复放性，不替代对论文与专利原文的阅读。联网结果单独存放，不会随复放变化。

## 在本地选题和查新

```bash
python agent/run.py
python agent/run.py --query "EMG force sensor failure" --budget 8
python agent/search.py "肌电 通道故障 手部 力" --budget 7
python agent/search.py "EMG hand force flow matching" --target FG --budget 6
```

[主程序](run.py)以四个方向起草检索式。词项集合的余弦相似度至少为 0.12 时进入候选，每步最多保留六条。得分为新增条数的两倍加上新增记录涉及的主题数。优先从高分节点扩展，新增为零时优先补齐未覆盖词或修复查询。复放路径的第 6 步补入了共同随机数研究。默认执行八步，如没有新查询则提前停止。设计参考[台大机器学习 HW2](https://speech.ee.ntu.edu.tw/~hylee/ml/2026-spring.php)与 [AIDE](https://arxiv.org/abs/2502.13138)，采用确定性搜索策略，方便对比改动。

[特征检索](search.py)另有独立的优先队列，输出 `course/runs/search/results.md` 及 JSON。目标代码 F、G、R、N、O、D 分别表示分区估力、随机生成、坏通道处理、共同随机数、重叠帧噪声对齐和只改新帧。单篇资料覆盖全部目标会提前停止。FG 是正对照，预期第一步命中 P1。默认特征索引固定为首轮基础资料，新增文献需要人工核对后加入。

## 联网扩展和修订

```bash
python agent/run.py --online --query "electromyography force estimation" --budget 3
python agent/run.py --synthesize --response agent/response.json
```

联网时把查询词发给 Europe PMC 和 Crossref，结果写进 `results/agent/online/`。不要发送未公开的发明细节。可选 `--ollama 本地模型名` 请求本机模型建议关键词，本次未调用模型。题名命中只作线索。专利在 Google Patents 人工检索，按说明书、权利要求和同族记录分别审阅。

补充文献时将核对摘要与来源写入 extra.json，执行默认搜索，审阅 results/agent/trace.json 后再替换 agent/trace.json。按段落编辑 response.json，运行 --synthesize 生成 results/agent/review.md。核对内容后更新 related_work.md，最后执行 --replay。定稿由作者整理，程序负责检索、引用校验和排版。检索记录不能证明全球首创。
