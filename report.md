# FlowForce 论文复现与肌电通道故障检测研究

## 一、论文总结

**【困难（问题）】**前臂表面肌电信号混合了多块肌肉的活动，相似的肌电信号可能对应不同的手部受力分布。传统回归模型只能给出单一预测值，难以反映各区域受力的不确定性。

**【创新点（解决方法）】**FlowForce 将手部接触力估计转化为条件流匹配问题，利用肌电特征引导随机噪声生成各区域的接触力，并通过局部一致性约束训练平均速度预测头，使模型一次前向计算即可生成一组受力样本。

**【原文贡献（Contributions）】**

① 提出基于条件流匹配的单步随机估力框架，推导最优速度场，并分析预测误差与采样方差之间的关系。

② 在三个公开数据集上，点预测精度和概率评分均优于所比较的纯肌电方法，经过目标域微调后，跨用户和跨任务测试也取得提升。

③ 发现手掌区域的改善比指尖更明显。在 PiMForce 数据集上，相比 EMGNet，掌区和指尖的 R² 平均分别提高 8.84 和 3.91 个百分点。

[可直接粘贴到选题表的纯文本](course/summary.txt) · [论文 PDF](https://arxiv.org/pdf/2612.05279v2) · [原仓库](https://github.com/QIFENGA/FlowForce) · [查新记录](course/evidence/search/results.md) · [运行截图](#运行截图)

**选题核验。** Han Xu、Yu Zhu，*FlowForce: Hand Contact Force Estimation from Surface Electromyography via Conditional Flow Matching*。[首次可见提交](https://github.com/QIFENGA/FlowForce/commit/612b4d8f006a57a320b5cf75db4af8029b8d3dc5)为 2026-12-07，距 2026-12-22 核查日 15 天。以提交时间作为代码发布时间的近似证据。[CCF 官方目录](https://www.ccf.org.cn/Academic_Evaluation/AI/)和[课程指定查询入口](https://ccf.atom.im/)可查 AAAI 为人工智能 A 类。[arXiv v2](https://arxiv.org/abs/2612.05279v2) 与作者仓库标注 AAAI 2027，未独立核验会议官网的单篇录用记录。课程本届及历届选题已由本人核对，无重复。

### 方法流程图

绿色节点标记论文中解决估力问题的关键设计。① 是特征提取改进，②、③ 对应条件分布和一步推理。平均速度沿路径取平均，每次采样仍然随机。

```mermaid
flowchart TD
    E["前臂表面肌电 E"] --> S["短时傅里叶变换 STFT"]
    S --> C["① CA-EMGNet 坐标注意力编码器"]
    C --> M["② 条件流匹配网络，同时输出 u 和 v"]
    T["训练时，真实力 F 与噪声 ε 插值得到 Zt"] --> M
    M --> V["瞬时速度 v 的监督，式 2"]
    M --> U["③ 平均速度 u 与局部一致性约束，式 3 至 5"]
    V --> J["沿 v 计算 JVP 并停止梯度"]
    J --> U
    V --> L["联合损失，端到端更新编码器与速度网络"]
    U --> L
    C --> I["推理时，已训练的平均速度头"]
    N["新噪声 ε，t=1，r=0"] --> I
    I --> Y["③ 一步生成，预测力 = ε − u，式 6"]
    Y --> P["每个样本给出多区域力序列"]
    Y --> D["重复抽样评估分布与覆盖率"]
    classDef key fill:#d9f5ea,stroke:#00766a,color:#123a38,stroke-width:2px
    class C,M,U,Y key
```

![作者原始模型结构图](assets/method.png)

### 论文结果和证据边界

以下均为作者报告值，取自表 1、4、S3、S12、S13。表格统一比较纯肌电输入。

|数据集|EMGNet R²|FlowForce R²|提高百分点|FlowForce NRMSE|
|---|---:|---:|---:|---:|
|D1 PiMForce|83.94%|87.31%|3.37|7.07%|
|D2 SIGGRAPH Asia|85.55%|90.07%|4.52|3.21%|
|D3 Reach & Grasp|82.92%|85.78%|2.86|6.00%|

- D1 主协议下，带摄像头的 PiMForce 3D 版本为 85.86%，低于纯肌电 FlowForce 1.45 个百分点。固定 CA-EMGNet 时，MSE、普通一步流匹配、完整模型分别为 86.14%、86.19%、87.31%。单换生成目标的提升有限，联合速度监督是需要单独验证的部分。
- 主表的 100 次指固定模型、每个输入采一个样本，逐种子算分再平均。分布评估才把同一输入的 100 个样本合起来。D1 从 1 步增至 10 步，边际概率评分 CRPS 从 0.0528 降至 0.0450，覆盖误差从 0.1459 降至 0.0432，但单样本 R² 降至 83.75%，GPU 前向从 1.08 ms 增至 12.24 ms。
- D1 主划分包含相同用户的不同场次。跨用户、跨任务实验有目标域微调。D3 用未校准手套的相对强度，在 104 条有效记录上按前 70% 和后 30% 划分。掌区的激活率和典型幅值更低，也可能影响增益，不能仅凭区域比较认定生理原因。

## 二、论文公式与程序对照

以下是本地课程分支加注释后的行号。正文的理论恒等式与代码中的数值近似分开标明。约定 $h=t-r$，$V^*=\varepsilon-F$，$D_tu=\partial_tu+v\cdot\nabla_z u$。

|论文位置|公式或含义|文件与行号|实现核对|
|---|---|---|---|
|图 2、附录 A|时频特征与条件向量 c|[nets/emg_encoder.py 105–127](nets/emg_encoder.py#L105-L127)，[nets/flow.py 24–31](nets/flow.py#L24-L31)|单边频谱 129 点，配置保留前 64 点并取对数。|
|式 1|$Z_t=(1-t)F+t\varepsilon$|[train.py 70–90](train.py#L70-L90)|独立高斯噪声，半批次令 r=t。|
|式 2|$L_v=\mathbb E\lVert v-V^*\rVert^2$|[train.py 88–90](train.py#L88-L90)、[203–222](train.py#L203-L222)|瞬时速度监督，配置默认有自适应加权。|
|式 3|$u\approx h^{-1}\int_r^t v(\phi_s,s)ds$|[nets/flow.py 24–31](nets/flow.py#L24-L31)|网络直接回归区间平均速度，不做数值积分。h=0 时用局部监督。|
|式 4|$u+hD_tu=v$|[train.py 97–111](train.py#L97-L111)|对 z、t、r 沿 (v,1,0) 做雅可比向量积。|
|式 5|$L_u=\mathbb E\lVert u+h\,\mathrm{sg}(D_tu)-V^*\rVert^2$|[train.py 203–230](train.py#L203-L230)|du.detach() 截断导数项梯度。默认两个速度权重均为 1，重建权重为 0。|
|式 6|$Z_r=Z_t-(t-r)u$|[train.py 114–125](train.py#L114-L125)|K=1 时为 ε−u。用同一噪声验证等式。|
|式 7|$z-tv^*=\mathbb E[F\mid Z_t=z,E]$|[train.py 223–225](train.py#L223-L225)|左边有模型近似。总体条件期望是理论结论，程序不直接求它。|
|式 8|单样本风险＝不可约误差＋模型均值误差＋采样方差|[evaluate.py 303–318](evaluate.py#L303-L318)、[356–365](evaluate.py#L356-L365)|理论分解。代码只汇总随机推理指标，不能从指标标准差恢复这三项。|
|附录 S1|$100\sqrt{\mathrm{MSE}}/2.5$|[evaluate.py 148–155](evaluate.py#L148-L155)|汇总帧、区域后归一化。|
|附录 S2|$100(1-\mathrm{SSE}/\mathrm{SST})$|[evaluate.py 148–155](evaluate.py#L148-L155)、[course/check_metrics.py 6–18](course/check_metrics.py#L6-L18)|原文分母用各区域均值，代码取单一全局均值。补充脚本同时输出两种口径。|

**复现注意。** [默认加载器](utils/experiment.py#L28-L42)按每第三场评估，[主训练](train.py#L510-L528)按评估误差保存最佳权重。[留一用户脚本](train_loso.py#L399-L449)也在预训练、微调中用测试场次选择权重。原样重跑有选择偏差风险。独立验证应划分额外验证集或提前固定轮数，最后只测试一次。此判断限于公开源码。

## 三、安装、数据与命令

从本仓库根目录运行。作者说明使用 Python 3.9、PyTorch 2.2.1 和 CUDA 12.1。本地实测为 Apple Silicon CPU、Python 3.12.14、PyTorch 2.5.1。检索脚本只需要 Python 标准库，指标工具另需 NumPy。下列环境按本地实测版本固定。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r course/requirements.txt
python -m unittest -v course.test_course
python course/probe.py
python course/gate.py
python course/relative.py
```

三个实验均读取 [IMF_EMG.pth](work_dir/iMF_emg/IMF_EMG.pth) 的 EMA 参数，不依赖私有数据。其余两组权重见 [work_dir](work_dir/)。三个文件通过归档完整性检查，实际前向使用纯肌电版本。

### PiMForce 数据集

[项目页及 Code & Data](https://pimforce.hcitech.org/) · [上游准备说明](https://github.com/QIFENGA/FlowForce#data-preparation)。原始 D1 未随源代码发布在仓库内，本次未下载或训练完整数据集。下载后检查发布格式并按下列约定整理。上游缺少一键完成所有原始文件转换的脚本。

1. 用户 u=1…21、场次 s=1…3，映射为 Session 编号 3(u−1)+s。每个场次 22 个动作，编号 0…21。训练使用 42 个编号不能被 3 整除的场次，测试使用其余 21 个。
2. 以 Session3 的动作为例，生成 `Session3/emg_0.npy`、`pose_0.npy`、`force_0.npy`、`force_class_0.npy`。形状依次为 8×原始点数、20×原始点数、9×帧数、9×帧数。前三者用 float32，最后用 uint8。检查力标签是否已按附录 A 除以 8，避免重复转换。即便是纯肌电模型，[加载器](data/dataset.py#L277-L314)也会先读取姿态和类别文件。
3. 采样率 2 kHz。每窗 1248 点，Hann 窗长 256，步长 32，正好得到 32 帧。测试每次推进 8 帧，保留最后 8 帧拼接，单动作最多 1650 帧。
4. 将 DATA_ROOT 指向转换后的父目录。下列命令需要真实数据，未在本次合成测试中执行。

```bash
export DATA_ROOT="/path/to/PiMForce"
python evaluate.py --config configs/emg.yaml --ckpt work_dir/iMF_emg/IMF_EMG.pth \
  --eval-data-path "$DATA_ROOT" --K 1 --num-seeds 1 --out-dir course/runs/single
python course/check_metrics.py course/runs/single/K1/predictions.npz
python evaluate.py --config configs/emg.yaml --ckpt work_dir/iMF_emg/IMF_EMG.pth \
  --eval-data-path "$DATA_ROOT" --K 1 --num-seeds 100 --out-dir course/runs/main
python course/check_metrics.py course/runs/main/K1/predictions_seed*.npz
mkdir -p course/runs
python -c "import yaml,os,pathlib; p=pathlib.Path('configs/emg.yaml'); d=yaml.safe_load(p.read_text()); d.update(train_data_path=os.environ['DATA_ROOT'],eval_data_path=os.environ['DATA_ROOT']); pathlib.Path('course/runs/emg.yaml').write_text(yaml.safe_dump(d))"
python train.py --config course/runs/emg.yaml --model-path course/runs/emg
python train_loso.py --config course/runs/emg.yaml --output-dir course/runs/loso
```

默认配置采用 Adam、学习率 0.0001、批量 256、200 轮、EMA 衰减 0.9999、种子 123，同时开启 Mixup 与自适应损失。完整 100 种子评测会累积多个数组，先用单种子检查目录和内存。其他两个数据集的完整复现流程未随仓库发布。

## 四、怎样用 Agent 检索相关工作

参照[李宏毅 2026 春机器学习 HW2](https://speech.ee.ntu.edu.tw/~hylee/ml/2026-spring.php) 的 AI Agent as an AI Engineer 任务和 [AIDE](https://arxiv.org/abs/2502.13138) 的搜索树思路，把候选程序换成候选检索式。每个节点记录父节点、查询内容、命中、缺失特征、错误和新增文献。课程实现以可复核的规则规划器为默认模式，可选接入本地 Ollama 生成补充检索词。本次没有运行本地大模型。

[Agent 源码](course/agent/search.py) · [人工核对索引](course/agent/sources.json) · [离线特征矩阵](course/evidence/search/results.md) · [联网检索结果](course/evidence/live/results.md) · [完整联网轨迹](course/evidence/live/trace.json)

```bash
# 离线重放，用英文或已支持的中文关键词
python course/agent/search.py "肌电 手部 力 通道故障" --budget 7
# 联网查询，写入新的目录，保留已提交的原始证据
python course/agent/search.py "electromyography force estimation" --budget 3 \
  --online europepmc crossref --out course/runs/live
# 正对照，只查多区域肌电估力与条件生成。应命中 P1 并提早结束
python course/agent/search.py "EMG hand force flow matching" --target FG --budget 6 --out course/runs/control
```

**工作方式。** 从用户问题建立根节点，归并 EMG、sEMG 等同义词。用查询词和题录词集合的余弦相似度排序，每轮最多保留六条。优先搜索预计能补足未覆盖特征的分支。没有新增命中或接口出错时缩短查询，命中后借助已核对标签扩词。在单篇已核对资料覆盖全部目标特征、候选耗尽或预算用完时停止。可选参数 `--ollama 本地模型名` 只调用本机服务生成检索词。联网模式会把检索词发送给所选文献接口，未公开的方案可使用离线模式。

**本次轨迹。** 2026-12-22，先搜肌电估力，再查共同随机数、坏通道处理。Europe PMC 与 Crossref 返回去重后 28 条新增题录，混合本地索引后共 18 条进入三轮排名。在线记录中存在跨领域噪声，只有人工读过的特征才会打勾。专利部分采用人工检索 Google Patents、整理索引、再由程序比对的方式，未接入自动专利全文接口。

### 技术查新与取舍

拟研究的对象是腕带新采样段受瞬态干扰时，如何决定是否替换一个通道，同时尽量保留真实的局部用力变化。检索时同时找反例和相邻领域的同类方法。

|核对来源|已有技术|对选题的影响|
|---|---|---|
|[PiMForce，NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/a01e69aa9c3c61fcb40ea378e71fc780-Abstract-Conference.html)、[FlowForce](https://arxiv.org/abs/2612.05279v2)|姿态辅助估力、肌电条件随机估力|使用原模型作为冻结的预测器。|
|[实时肌电容错模块](https://pmc.ncbi.nlm.nih.gov/articles/PMC4342209/)、[高密度肌电坏通道检测和重建](https://www.mdpi.com/1424-8220/23/10/4759)|检测异常、去掉受扰输入、插值重建|单独的坏道判断或插值已有先例。|
|[US11331045B1](https://patents.google.com/patent/US11331045B1/en)|肌电伪迹抑制及邻近传感器替代，见说明书图 2 附近|邻道均值仅作为修复候选，不能单独主张首创。|
|[CN116172584B](https://patents.google.com/patent/CN116172584B/zh)|自适应阈值、通道质量评估和加权输出|需要与基于单通道质量、跨通道相对幅度的方案比较。|
|[WO2024064168A1](https://patents.google.com/patent/WO2024064168A1/en)|用腕部肌电的时域或频谱特征估计肌力|区分腕部肌力与多区域手部接触力。|
|[共同随机数](https://pmc.ncbi.nlm.nih.gov/articles/PMC3725537/)、[DiffVSR，ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Li_DiffVSR_Revealing_an_Effective_Recipe_for_Taming_Robust_Video_Super-Resolution_ICCV_2025_paper.pdf#page=4)|配对随机模拟及重叠视频片段复用噪声已有研究|把研究问题限定到对齐噪声条件下的力预测冲突能否指导通道选择。|

补充检索式包括 `EMG channel artifact force estimation shared noise overlapping windows`、`electromyography median channel RMS fault replacement`、`肌电 通道故障 重叠窗 接触力 共享噪声`。先后核对题名、摘要、方法及部分专利说明书，尚未逐项核查所有权利要求、同族与非英文公开资料。

**拟验证的组合。** 环形 8 通道传感器每次新增 256 点。按各通道自身历史和跨通道中位数剔除共同幅值变化。边界异常样本分别保留和替代疑似通道，为前后窗口同一物理帧、同一受力区域绑定相同噪声。仅当重叠段预测冲突减少到阈值以下时接受边界修复，向外输出新增 8 帧。用干净对照测量误修率、偏移及附加计算成本。

**查新结论。** 在本次核对的资料中未发现一份文献完整披露以上组合。现有技术已覆盖若干关键环节，且下文实验未表明组合具有稳定的额外收益。依据[专利法第二十二条](https://www.cnipa.gov.cn/art/2020/11/23/art_97_155167.html)，还要分别评价新颖性、创造性和实用性。当前应保留为研究假设，不能由未检出推导全球首创或可获授权。

## 五、课程实测与改进实验

### 运行截图

以下为本机 WebKit 对本次运行日志页面的截图。采用官方纯肌电 EMA 权重和合成信号，未用 PiMForce 实测标签评分。Agent 页面上半部分来自联网轨迹摘要，下半部分来自单元测试日志。

![Agent 检索及八项单元测试](course/evidence/retrieval.png)

![预训练模型与三轮合成实验输出](course/evidence/probe.png)

[单元测试日志](course/evidence/tests.log) · [前向和第一轮](course/evidence/probe.log) · [第二轮](course/evidence/gate.log) · [第三轮](course/evidence/relative.log)

**代码验证。** 严格加载 4,760,376 个参数。输入形状为 (2,8,1248)，输出为 (2,9,32)。固定噪声时一步生成与 ε−u 数值一致。更换推理种子 1000、1001 后，输出平均绝对差为 0.116974。插值恒等式通过，JVP 及反向传播产生 79 个有限梯度张量。梯度测试使用普通平方损失，未执行优化器更新。8 项单元测试包含检索异常回退、特征命中停止、题录去重、无效数组与 R² 双口径。

### 三轮实验怎样改变了选题

每种条件用 4 个随机种子，每个种子 32 对窗口。每对窗口共享 24 帧。用同一模型对未污染输入的预测作为参考，只在新 8 帧上计算输出平均绝对偏移。它度量模型面对干扰的稳定性，不能替代以真实接触力为标签的 MAE。所有输出均为归一化量。

1. [第一轮](course/probe.py)用种子 21–24。在随机幅值的高斯信号末尾 256 点对一个通道叠加标准差 0.15 的噪声。对保留输入和 8 种环形邻道替换，比较重叠段预测与上一窗对应帧的平均绝对差。改善超过 5% 才替换。共享噪声相对独立噪声将偏移从 0.043025 降到 0.038224，但最大 RMS 替换仅 0.020513。更大的问题是无故障窗口误修率 79.69%。
2. [第二轮](course/gate.py)用种子 41–44。限制只处理新增段相对历史段 RMS 超过 2 倍的通道。清洁平稳窗误修率降为 0%，但把所有通道同时放大 3 倍时，仍有 90.63% 的窗口被修改。
3. [第三轮](course/relative.py)用种子 61–64。每个通道的 RMS 比再除以全通道比值中位数。最大相对值不超过 1.5 时保持原样，达到 2 时直接替换，中间区间需要重叠偏移下降超过 5%。只用相对能量的对照超过 1.5 即替换。阈值是探索性选择，未用真实用户校准。

|第三轮条件|保持原样|只用相对能量|加入重叠判断|组合改动率|
|---|---:|---:|---:|---:|
|平稳无故障|0|0|0|0%|
|强噪声|0.061026|0.020485|0.020485|100%|
|弱噪声|0.025911|0.017946|0.018301|45.31%|
|同步增强|0|0|0|0%|
|同步增强叠加强噪声|0.052599|0.031766|0.033456|82.03%|
|单通道正常增强模拟|0|0.037178|0.037178|100%|

**决定。** 相对能量足以处理这组整体增强样本，增加重叠判断没有稳定获益。单通道正常增强和加性噪声在本实验中都可能只表现为高斯方差增大。仅凭幅值很难区分，不能把干扰测试改善外推到真实动作。下一步需要加入电极接触状态或阻抗变化等独立观测，并使用真实力标签。按用户留出测试，分别统计误修率、力误差、CRPS 及延迟。只有在相同误修率下优于相对能量对照，才值得继续开发。本实验并行计算多个候选，不能沿用原论文的单样本 1.08 ms。

## 六、Git 开发与答辩

课程工作保留原作者历史，使用本地分支 `codex/flowforce-course`。分步提交公式注释与指标脚本、Agent 与检索证据、模型实测、报告与主页。查看过程可执行以下命令。

```bash
git log --oneline --reverse 612b4d8..HEAD
git diff --stat 612b4d8..HEAD
git diff --check 612b4d8..HEAD
python -m unittest -v course.test_course
```

答辩建议现场运行检索正对照，再演示故障探针。首先解释为什么普通插值已有先例，接着展示误修率如何迫使方案修改，最后说明为什么当前仍保留简单对照。这里的实验记录与假设均为课程扩展，不属于原论文结论。
