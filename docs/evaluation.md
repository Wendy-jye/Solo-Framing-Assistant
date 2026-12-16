# Gesture recognition · 手势识别测试

[English overview](../README.md) · [中文首页](../README_CN.md)

Source: undergraduate thesis, Chapter 5, Table 5.2 (June 2026). Each entry gives successful recognitions divided by attempts. Totals pool the attempts across gestures.

数据来自 2026 年 6 月本科毕业论文第五章表 5.2。各格为识别成功次数 / 实际操作次数，合计按实际次数加权。

| Condition / 测试条件 | OK | Left / 左指 | Right / 右指 | Total / 合计 |
| --- | ---: | ---: | ---: | ---: |
| A · Normal indoor light / 室内基准 0.5–1.0 m | 30/30 | 18/20 | 19/20 | 67/70 (95.7%) |
| B · Dim light / 昏暗 | 28/30 | 17/20 | 15/20 | 60/70 (85.7%) |
| C · Busy background / 复杂背景 | 30/31 | 18/20 | 18/20 | 66/71 (93.0%) |
| D · Distance / 远距离 1.5 m | 14/20 | 16/20 | 15/20 | 45/60 (75.0%) |
| All / 全部 | 102/111 | 69/80 | 67/80 | 238/271 (87.8%) |

## Reading the results · 如何解读

- The protocol lists 30 OK attempts in C. The table records 31, which is used here. No experiments were repeated for this archive.
- Detection counters require a separate record of intended gestures. They cannot establish false positive rates on their own.
- The thesis reports roughly 25–30 FPS at 1280 × 720. The 50 ms figure was an estimate. Confirming OK across multiple frames adds time beyond single-frame processing.

- 方案写明 C 组 OK 手势测试 30 次，表格记录为 31 次，这里按表格汇总。归档时未复现实验。
- 程序计数需要与实际动作记录核对，单靠计数无法确定误触发率。
- 论文记录的运行表现约为 1280 × 720 下 25–30 FPS。50 毫秒为估算值，多帧确认 OK 手势还需要额外时间。
