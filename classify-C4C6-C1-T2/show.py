import pandas as pd
import matplotlib.pyplot as plt

# 读取 CSV，假设文件没有表头，如果有表头请去掉 header=None
df = pd.read_csv('val_results.csv')

# 第一列是真实值，第二列是预测值
y_true = df.iloc[:, 0]
y_pred = df.iloc[:, 1]

# 绘图
plt.figure(figsize=(12, 6))
plt.plot(y_true.values, label='真实值', color='C0', linestyle='-', marker='.', markersize=4)
plt.plot(y_pred.values, label='预测值', color='C1', linestyle='--', marker='.', markersize=4)

plt.xlabel('样本序号')
plt.ylabel('值')
plt.title('真实值 vs 预测值 对比')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

# 显示图形
plt.show()