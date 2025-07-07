import matplotlib.pyplot as plt
import re
import os
import numpy as np
from scipy.interpolate import make_interp_spline
import matplotlib as mpl

# 从指定路径读取日志文件
log_path = r"o9492"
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
    if epoch_num <= 30:  # 只包含前20个epoch
        epochs.append(epoch_num)
        train_loss.append(float(t_loss))
        train_acc.append(float(t_acc))
        val_loss.append(float(v_loss))
        val_acc.append(float(v_acc))

# 找出验证集最大准确率及其对应的epoch（只在前20个epoch中）
max_val_acc_idx = val_acc.index(max(val_acc))
max_val_acc = val_acc[max_val_acc_idx]
max_val_acc_epoch = epochs[max_val_acc_idx]

# 创建平滑曲线的X轴点（增加点的密度）
# epochs_array = np.array(epochs)
# epochs_smooth = np.linspace(epochs_array.min(), epochs_array.max(), 10)
#
# # 创建平滑的插值曲线
# train_loss_smooth = make_interp_spline(epochs, train_loss)(epochs_smooth)
# val_loss_smooth = make_interp_spline(epochs, val_loss)(epochs_smooth)
# train_acc_smooth = make_interp_spline(epochs, train_acc)(epochs_smooth)
# val_acc_smooth = make_interp_spline(epochs, val_acc)(epochs_smooth)

# 定义颜色
train_color = '#598FB0'  # 蓝色
val_color = '#A3788C'    # 紫色

# 创建两个子图
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 12), sharex=True)


# 第一个子图 - 损失
ax1.set_ylabel('Loss', fontsize=30)
ax1.plot(epochs, train_loss, color=train_color, linewidth=5, label='Train Loss')
ax1.plot(epochs, val_loss, color=val_color, linewidth=5, label='Test Loss')

ax1.tick_params(axis='both', labelsize=30)
ax1.set_ylim(0, 1.25)
ax1.set_xlim(0, 30)
ax1.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
# 设置y轴刻度格式为保留一位小数
from matplotlib.ticker import FormatStrFormatter
from matplotlib.ticker import MultipleLocator
ax1.yaxis.set_major_locator(MultipleLocator(0.4))
ax1.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
ax1.legend(fontsize=25, loc='upper right', frameon=True)
ax1.grid(False)

# 第二个子图 - 准确率
ax2.set_xlabel('Epoch', fontsize=30)
ax2.set_ylabel('Accuracy', fontsize=30)
ax2.plot(epochs, train_acc, color=train_color, linewidth=5, label='Train Accuracy')
ax2.plot(epochs, val_acc, color=val_color, linewidth=5, label='Test Accuracy')
# 添加红色圆点标注最大验证准确率
# max_acc_point, = ax2.plot([max_val_acc_epoch], [max_val_acc], marker='o', markersize=15,
#                          markeredgecolor='red', markerfacecolor='red', label='Max Accuracy')
ax2.tick_params(axis='both', labelsize=30)
ax2.set_ylim(0.1, 1)
ax2.set_xlim(0, 30)
ax2.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
ax2.legend(fontsize=25, loc='lower right', frameon=True)
ax2.grid(False)

# 设置图表标题
plt.suptitle('T2 Metrics', fontsize=32, y=0.98)

# 美化图表
for ax in [ax1, ax2]:
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)

plt.tight_layout()
plt.subplots_adjust(hspace=0.1, top=0.93)
plt.savefig('split_training_curves.png', dpi=300, bbox_inches='tight')
plt.show()