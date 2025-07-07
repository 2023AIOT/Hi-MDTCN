import numpy as np
import pandas as pd

# 1. 加载数据
# 假设 CSV 中第一列是时间戳，第二列开始是各通道原始信号。这里以 "force_x" 作为示例切削力通道。
df = pd.read_csv("c_4_016.csv", header=None)
# 假如：df.columns = ["timestamp", "force_x", "force_y", "force_z", "vib_x", "vib_y", "vib_z", "ae"] 等

# 2. 提取目标通道并做简单平滑（可选）
force = df[0].values  # 以 x 方向切削力为例
# 简单滑动平均平滑，窗口大小 window = 100 个采样点（可根据采样频率调整）
window = 100
force_smooth = np.convolve(force, np.ones(window)/window, mode="same")

# 3. 设定阈值：静态阈值示例
#    也可以用自适应阈值：例如 threshold = force_smooth.mean() + 1.5 * force_smooth.std()
thr_static = 0.1 * (force_smooth.max() - force_smooth.min()) + force_smooth.min()
# thr_static = force_smooth.min() + 0.1 * (force_smooth.max() - force_smooth.min())

# 4. 查找第一个和最后一个超过阈值的索引
indices_over = np.where(force_smooth > thr_static)[0]
if len(indices_over) == 0:
    raise ValueError("未检测到力值超过阈值，确认信号或阈值是否合理。")

start_idx = indices_over[0]
end_idx = indices_over[-1]

# 5. 为了更稳妥，可以在 start_idx 前后各扩展几个采样点，以避免边缘处的抖动
margin = 50
start_idx = max(start_idx - margin, 0)
end_idx = min(end_idx + margin, len(force_smooth)-1)

# 6. 把所有通道按相同索引范围裁剪，舍弃进给 & 退刀阶段
df_trimmed = df.iloc[start_idx : end_idx+1].reset_index(drop=True)

# 7. 输出剔除后“稳定切削”阶段的信号，可以保存到新文件
df_trimmed.to_csv("trimmed_stable_cutting.csv", index=False)
print(f"已剪裁：原始长度={len(df)}，稳定切削阶段长度={len(df_trimmed)}。区间大致为 [{start_idx}, {end_idx}]。")
