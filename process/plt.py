import pandas as pd
import matplotlib.pyplot as plt

# 读取CSV文件
df = pd.read_csv("c_4_016.csv", header=None)

# 提取第一列数据（50000~51000行）
sensor_data = df.iloc[52000:58000, 0]

# 采样频率
fs = 50000  # 50 kHz

# 创建对应的时间轴（只针对切片后的行）
time = sensor_data.index / fs  # 使用切片后数据的索引

# color='#A4CEB7'#498966 #F1AB1F
# 绘制图形
plt.figure(figsize=(10, 6))
# plt.plot(time, sensor_data, linewidth=4.0, color='#F1AB1F')  # 加粗线条
plt.plot(time, sensor_data, linewidth=4.0)  # 加粗线条
# 完全移除坐标轴，只保留波形
plt.axis('on')

plt.tight_layout()
plt.show()