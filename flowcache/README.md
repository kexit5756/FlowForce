# 单窗条件特征复用

在仓库根目录运行 `python -m flowcache.benchmark`。默认保存到 `course/runs/cache/`。历史数据保存在 [timing.csv](../course/timing.csv)，每行对应一组相同输入、相同随机种子的配对测试。

```python
from flowcache.benchmark import load, signal
from flowcache.sample import sample_many

model, args = load("emg")
window = signal("emg", seed=200)  # 合成示例，可换成同形状的已预处理输入
samples = sample_many(model, window, draws=100, steps=1)
assert samples.shape == (100, 1, 9, 32)
```

同一次调用内的输入和模型权重必须保持不变。函数拒绝训练态模块，不在调用之间保存缓存。当前实现以作者的 float32 EMA 模型为目标。每次抽样单独产生高斯初值，沿用原时间网格，按原先顺序调用速度网络。输出张量保留所有样本，内存随样本数增长。单样本单步时推荐继续调用原版 generate_pressure。

[测试](test_sample.py)覆盖批量、换窗、随机状态与参数检查。报告仅比较推理路径的输出、开销，未对传感器误差或实际设备实时性作推断。
