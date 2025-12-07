#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
信号预处理可视化 - 仅显示滤波后的波形
观察第1列(Force X)、第4列(Vibration X)、第7列(Acoustic Emission)的滤波后信号
生成三个独立的波形图，只显示不保存
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import butter, filtfilt


def design_butter(filter_type, cutoff, fs, order=4):
    """
    生成 Butterworth 滤波器参数
    """
    nyq = 0.5 * fs
    if isinstance(cutoff, (list, tuple)):
        normal_cutoff = [c / nyq for c in cutoff]
    else:
        normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype=filter_type, analog=False)
    return b, a


def preprocess_signal(data, fs):
    """
    对 7 通道原始信号做滤波去噪
    """
    out = data.copy()

    # 低通滤波：力信号 (通道 0-2) 和声发射 (通道 6)
    b_lp, a_lp = design_butter('lowpass', 200, fs, order=4)
    for ch in [0, 1, 2, 6]:
        out[:, ch] = filtfilt(b_lp, a_lp, out[:, ch])

    # 带通滤波：振动信号 (通道 3-5)
    b_bp, a_bp = design_butter('bandpass', [10, 5000], fs, order=4)
    for ch in [3, 4, 5]:
        out[:, ch] = filtfilt(b_bp, a_bp, out[:, ch])

    return out


def plot_filtered_waveforms_display_only(csv_path, fs=50000, start_idx=0,
                                         length=10000, linewidth=2.5):
    """
    为第1列、第4列、第7列分别生成独立的滤波后波形图，只显示不保存

    Args:
        csv_path: CSV文件路径
        fs: 采样率（默认50000 Hz）
        start_idx: 起始索引
        length: 显示的数据点数量
        linewidth: 线条宽度
    """
    # 读取CSV文件
    print(f"正在读取文件: {csv_path}")
    df = pd.read_csv(csv_path, header=None)

    # 提取前7列作为传感器数据
    raw_data = df.iloc[:, :7].values.astype(np.float32)
    print(f"数据形状: {raw_data.shape}")

    # 预处理
    print("正在进行信号预处理...")
    processed_data = preprocess_signal(raw_data, fs)
    print("预处理完成！")

    # 确保索引不越界
    end_idx = min(start_idx + length, processed_data.shape[0])
    actual_length = end_idx - start_idx

    # 创建时间轴
    time = np.arange(actual_length) / fs

    # 提取目标列：第1列(ch0)、第4列(ch3)、第7列(ch6)
    channels = [0, 3, 6]
    channel_labels = [
        'Force X (Lowpass 200Hz)',
        'Vibration X (Bandpass 10-5000Hz)',
        'Acoustic Emission (Lowpass 200Hz)'
    ]
    colors = ['#1f77b4', '#498966', '#F1AB1F']  # 蓝色、绿色、黄色

    # 为每个通道生成独立的波形图并显示
    print("\n正在显示波形图...")

    for ch, ch_label, color in zip(channels, channel_labels, colors):
        # 提取滤波后的信号
        signal = processed_data[start_idx:end_idx, ch]

        # 绘制单个波形图
        print(f"  显示 {ch_label} 波形图...")
        fig, ax = plt.subplots(1, 1, figsize=(12, 3))
        ax.plot(time, signal, linewidth=linewidth, color=color)
        ax.axis('off')
        plt.tight_layout(pad=0)

        # 只显示，不保存
        plt.show()
        plt.close()  # 关闭当前图形，准备显示下一个

    print(f"\n所有波形图已显示完成！")


# ------------------ 主程序 ------------------

if __name__ == "__main__":
    # 示例：处理单个CSV文件，显示三个独立的波形图
    csv_file = "c_4_016.csv"  # 请根据实际路径修改

    if Path(csv_file).exists():
        # 显示三个独立的波形图（不保存）
        plot_filtered_waveforms_display_only(
            csv_file,
            fs=50000,
            start_idx=52000,  # 从第52000个数据点开始
            length=5000,  # 显示6000个数据点
            linewidth=5
        )

    else:
        print(f"文件不存在: {csv_file}")
        print("\n使用方法:")
        print("plot_filtered_waveforms_display_only('path/to/file.csv', fs=50000, start_idx=52000, length=6000)")