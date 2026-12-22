# 相关工作检索记录

2026-12-22 · sEMG hand force estimation channel fault

仅对人工核对的特征打勾。空白指尚未确认。联网题名只作为线索。

|编号与来源|多区域肌电估力|条件随机生成|坏道处理|共用随机数|跨窗按物理帧对齐噪声|重叠区决策后只改新帧|核对摘要|
|---|---|---|---|---|---|---|---|
|[P1 FlowForce: Hand Contact Force Estimation from Surface Electromyography via Conditional Flow Matching](https://arxiv.org/abs/2612.05279v2)|✓|✓| | | | |肌电条件下生成多区域力样本，采用双速度头。见式 1–6。|
|[P5 Using Common Random Numbers in Health Care Cost-Effectiveness Simulation Modeling](https://pmc.ncbi.nlm.nih.gov/articles/PMC3725537/)| | | |✓| | |模拟方案之间使用共同随机数，配对降低方差的思想早已存在。|
|[P2 Posture-Informed Muscular Force Learning for Robust Hand Pressure Estimation](https://proceedings.neurips.cc/paper_files/paper/2024/hash/a01e69aa9c3c61fcb40ea378e71fc780-Abstract-Conference.html)|✓| | | | | |结合肌电与姿态预测手部压力，提供 D1 基准。|
|[P4 A real-time, practical sensor fault-tolerant module for robust EMG pattern recognition](https://pmc.ncbi.nlm.nih.gov/articles/PMC4342209/)| | |✓| | | |异常检测、排除受污染输入、快速重训分类器，见摘要。|
|[P3 Detection and Reconstruction of Poor-Quality Channels in High-Density EMG Array Measurements](https://www.mdpi.com/1424-8220/23/10/4759)| | |✓| | | |对高密度 EMG 进行坏通道检测与插值重建，见摘要及方法。|
|[A1 US11331045B1 · Systems and methods for mitigating neuromuscular signal artifacts](https://patents.google.com/patent/US11331045B1/en)| | |✓| | | |说明书图 2 附近描述检测伪迹、滤波或邻近信号替代，须继续核查权利要求。|
|[A2 WO2024064168A1 · Force estimation from wrist electromyography](https://patents.google.com/patent/WO2024064168A1/en)| | | | | | |利用腕部电极信号的时域变化或谱特征估计肌肉力，输出定义与区域接触力有别。|

## 检索轨迹

- 1 ← 0 · draft · sEMG hand force estimation channel fault · 新增 P2, P1, A2, P4, P3, A1
- 2 ← 1 · gap N · common random numbers paired simulation · 新增 P5
- 3 ← 1 · gap O · EMG overlapping windows shared noise consistency · 新增 无
- 4 ← 1 · gap D · EMG fault mitigation overlapping windows force estimation · 新增 无
- 5 ← 3 · debug · consistency emg noise · 新增 无
- 6 ← 4 · debug · emg estimation fault · 新增 无
- 7 ← 1 · refine · channel emg estimation pose pressure · 新增 无

## 辅助检索入口

- [sEMG hand force estimation channel fault](https://patents.google.com/?q=sEMG+hand+force+estimation+channel+fault)
- [肌电 通道故障 重叠窗 接触力 共享噪声](https://patents.google.com/?q=%E8%82%8C%E7%94%B5+%E9%80%9A%E9%81%93%E6%95%85%E9%9A%9C+%E9%87%8D%E5%8F%A0%E7%AA%97+%E6%8E%A5%E8%A7%A6%E5%8A%9B+%E5%85%B1%E4%BA%AB%E5%99%AA%E5%A3%B0)
- [EMG channel artifact force estimation shared noise overlapping windows](https://patents.google.com/?q=EMG+channel+artifact+force+estimation+shared+noise+overlapping+windows)

完整组合命中 []。空列表仅表示当前已标注记录中未命中，不能证明全球首创。
