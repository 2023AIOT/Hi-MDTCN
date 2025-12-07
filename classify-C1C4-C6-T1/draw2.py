import matplotlib.pyplot as plt
import re
import os
import numpy as np
import matplotlib as mpl

# 从指定路径读取日志文件
log_path = r"o9302-1600"
with open(log_path, 'r', encoding='utf-8') as f:
    log_text = f.read()

# 设置全局字体为Arial
plt.rcParams['font.family'] = 'Arial'

# 初始化数据列表
epochs = []
train_loss = []
train_acc = []
val_loss = []
val_acc = []

# 使用正则表达式提取数据
pattern = r"Epoch (\d+)/\d+ \| Train Loss=(\d+\.\d+) Acc=(\d+\.\d+) .* \| Val\s+Loss=(\d+\.\d+) Acc=(\d+\.\d+)"
matches = re.findall(pattern, log_text)

# 处理提取的数据
for match in matches:
    epoch, t_loss, t_acc, v_loss, v_acc = match
    epoch_num = int(epoch)
    if epoch_num <= 30:  # 只包含前30个epoch
        epochs.append(epoch_num)
        train_loss.append(float(t_loss))
        train_acc.append(float(t_acc))
        val_loss.append(float(v_loss))
        val_acc.append(float(v_acc))

# 找出验证集最大准确率及其对应的epoch
max_val_acc_idx = val_acc.index(max(val_acc))
max_val_acc = val_acc[max_val_acc_idx]
max_val_acc_epoch = epochs[max_val_acc_idx]

# 定义颜色和标记
train_color = '#598FB0'  # 蓝色
val_color = '#DA4242'    # 紫色
marker_style = 'o'       # 圆形标记
marker_size = 10         # 标记大小

# 创建两个子图
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

# 第一个子图 - 损失
ax1.set_ylabel('Loss', fontsize=30)
# 使用原始数据并添加标记
ax1.plot(epochs, train_loss, color=train_color, linewidth=5, marker=marker_style,
         markersize=marker_size, markerfacecolor=train_color, label='Train Loss')
ax1.plot(epochs, val_loss, color=val_color, linewidth=5, marker=marker_style,
         markersize=marker_size, markerfacecolor=val_color, label='Test Loss')

ax1.tick_params(axis='both', labelsize=20)
ax1.set_ylim(0, 1.6)
ax1.set_xlim(0, 20)
ax1.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
from matplotlib.ticker import MultipleLocator
ax1.yaxis.set_major_locator(MultipleLocator(0.4))
ax1.legend(fontsize=25, loc='upper right', frameon=True)
ax1.grid(False)

# 第二个子图 - 准确率
ax2.set_xlabel('Epoch', fontsize=30)
ax2.set_ylabel('Accuracy', fontsize=30)
# 使用原始数据并添加标记
ax2.plot(epochs, train_acc, color=train_color, linewidth=5, marker=marker_style,
         markersize=marker_size, markerfacecolor=train_color, label='Train Accuracy')
ax2.plot(epochs, val_acc, color=val_color, linewidth=5, marker=marker_style,
         markersize=marker_size, markerfacecolor=val_color, label='Test Accuracy')

ax2.tick_params(axis='both', labelsize=20)
ax2.set_ylim(0.1, 1)
ax2.set_xlim(0, 20)
ax2.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
ax2.legend(fontsize=25, loc='lower right', frameon=True)
ax2.grid(False)

# 设置图表标题
plt.suptitle('T1 Metrics', fontsize=32, y=0.98)

# 美化图表
for ax in [ax1, ax2]:
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)

plt.tight_layout()
plt.subplots_adjust(hspace=0.1, top=0.93)
plt.savefig('split_training_curves.png', dpi=300, bbox_inches='tight')
plt.show()