
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 全局样式
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 18
plt.rcParams['axes.labelsize'] = 18
plt.rcParams['xtick.labelsize'] = 18
plt.rcParams['ytick.labelsize'] = 18
plt.rcParams['legend.fontsize'] = 18

file_names = ['c1_wear.csv', 'c4_wear.csv', 'c6_wear.csv']
labels = ['C1', 'C4', 'C6']

# 采用 MATLAB 调色板：蓝(#0072BD)、黄(#EDB120)、绿(#77AC30)
# colors = {'C1': '#0072BD', 'C4': '#EDB120', 'C6': '#77AC30'}
colors = {'C1': '#0072B2', 'C4': '#E69F00', 'C6': '#009E73'}
fig, ax = plt.subplots(figsize=(12, 7))

# 仅线条，不要 marker
for file_name, label in zip(file_names, labels):
    df = pd.read_csv(file_name)
    df['avg_flute'] = df[['flute_1', 'flute_2', 'flute_3']].mean(axis=1)
    ax.plot(df['cut'], df['avg_flute'], label=label, color=colors[label], linewidth=5.0)

# 垂直虚线
ax.axvline(50,  color='black', linestyle='--', linewidth=2)
ax.axvline(175, color='black', linestyle='--', linewidth=2)

# 轴范围与刻度
ax.set_xlim(0, 325)
ax.set_ylim(0, 225)
ax.set_xticks(np.arange(0, 326, 25))
ax.set_yticks(np.arange(0, 226, 25))

# 三段文字
ax.text(25, 140, 'Initial\nwear', ha='center', va='center', fontsize=22)
ax.text(112.5, 155, 'Normal wear', ha='center', va='center', fontsize=22)
ax.text(250, 200, 'Severe wear', ha='center', va='center', fontsize=22)

# 轴和图例外观
for spine in ax.spines.values():
    spine.set_linewidth(1.5)
ax.tick_params(width=1.5, length=6)
ax.set_xlabel('Cut Number')
ax.set_ylabel('VB Value of Tool (µm)')
ax.legend(loc='upper left', frameon=True, edgecolor='black')

fig.tight_layout()
fig.savefig('wear_comparison.png', dpi=300, bbox_inches='tight')
plt.show()
