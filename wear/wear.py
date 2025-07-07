import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import matplotlib as mpl

# 设置全局字体为Arial
plt.rcParams['font.family'] = 'Arial'

# 增大所有文本的默认大小
plt.rcParams['font.size'] = 18
plt.rcParams['axes.titlesize'] = 18
plt.rcParams['axes.labelsize'] = 18
plt.rcParams['xtick.labelsize'] = 18
plt.rcParams['ytick.labelsize'] = 18
plt.rcParams['legend.fontsize'] = 18

# 读取三个CSV文件
file_names = ['c1_wear.csv', 'c4_wear.csv', 'c6_wear.csv']
labels = ['C1', 'C4', 'C6']
colors = ['#DA4242','#B3D29A','#5997CA']

plt.figure(figsize=(10, 6))

for i, (file_name, label, color) in enumerate(zip(file_names, labels, colors)):
    try:
        # 读取CSV文件
        df = pd.read_csv(file_name)

        # 确保有需要的列
        if 'cut' in df.columns and 'flute_1' in df.columns and 'flute_2' in df.columns and 'flute_3' in df.columns:
            # 计算flute_1, flute_2, flute_3的平均值
            df['avg_flute'] = df[['flute_1', 'flute_2', 'flute_3']].mean(axis=1)

            # 绘制曲线，只用线条不用标记
            plt.plot(df['cut'], df['avg_flute'], label=label, color=color, linewidth=5)
        else:
            print(f"文件 {file_name} 中缺少必要的列")
    except Exception as e:
        print(f"处理文件 {file_name} 时出错: {e}")

# 在横坐标50和175处画出垂直黑色虚线
# plt.axvline(x=50, color='black',  linestyle='--',  linewidth=2)
# plt.axvline(x=175, color='black',  linestyle='--',  linewidth=2)

# 添加图表标题和标签
plt.xlabel('Cut Number', fontsize=16, fontfamily='Arial')
plt.ylabel('VB Value of Tool(µm)', fontsize=16, fontfamily='Arial')
# 设置横坐标刻度为每25个单位一个刻度
plt.xticks(np.arange(0, 315, 25))  # 从0到250，每25个单位一个刻度
plt.legend(fontsize=20)

# 美化图表
plt.tight_layout()

# 保存图表
plt.savefig('wear_comparison.png', dpi=300, bbox_inches='tight')

# 显示图表
plt.show()