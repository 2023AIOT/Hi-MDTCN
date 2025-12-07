#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
信号预处理与可视化工具

提取自 Hi-MDTCN 项目的信号预处理方法，用于展示滤波前后的信号对比
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import butter, filtfilt

# 设置中文字体（如果需要显示中文标签）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


def design_butter(filter_type, cutoff, fs, order=4):
    """
    生成 Butterworth 滤波器参数

    Args:
        filter_type: 'lowpass' | 'highpass' | 'bandpass'
        cutoff: 单值（低通/高通）或 [low, high]（带通）
        fs: 采样率
        order: 滤波器阶数

    Returns:
        b, a: 滤波器系数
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
    对 7 通道原始信号做滤波去噪：
      - 力信号 (ch0-2) 低通滤波（200Hz）
      - 振动信号 (ch3-5) 带通滤波（10Hz–5000Hz）
      - AE 信号 (ch6) 不做滤波，保持原始信号

    Args:
        data: np.ndarray, shape [N, 7]
        fs: 采样率

    Returns:
        预处理后的信号，shape [N, 7]
    """
    out = data.copy()

    # 1) 低通滤波：力信号 (通道 0-2)
    b_lp, a_lp = design_butter('lowpass', 200, fs, order=4)
    for ch in [0, 1, 2]:
        out[:, ch] = filtfilt(b_lp, a_lp, out[:, ch])

    # 2) 带通滤波：振动信号 (通道 3-5)
    b_bp, a_bp = design_butter('bandpass', [10, 5000], fs, order=4)
    for ch in [3, 4, 5]:
        out[:, ch] = filtfilt(b_bp, a_bp, out[:, ch])

    # 3) AE 信号 (通道 6) 不做任何处理，保持原始
    # out[:, 6] 保持为 data[:, 6]

    return out


def visualize_preprocessing(raw_data, processed_data, fs, start_idx=0,
                            length=10000, save_path=None):
    """
    可视化预处理前后的信号对比

    - ch0–5: 左边原始，右边滤波后
    - ch6(AE): 只在左边显示原始信号，右边子图关闭
    - 横坐标为整段记录中的真实时间（单位：秒），
      即从记录开始算起的时间，而不是从0开始

    Args:
        raw_data: 原始信号，shape [N, 7]
        processed_data: 预处理后信号，shape [N, 7]
        fs: 采样率
        start_idx: 起始索引（默认从0开始）
        length: 显示的数据点数量
        save_path: 保存路径（可选）
    """
    # 通道名称
    channel_names = [
        'Force X (ch0)',
        'Force Y (ch1)',
        'Force Z (ch2)',
        'Vibration X (ch3)',
        'Vibration Y (ch4)',
        'Vibration Z (ch5)',
        'Acoustic Emission (ch6)'
    ]

    # 滤波器类型标签（仅用于 ch0–5 的右图标题）
    filter_types = [
        'Lowpass (200Hz)',
        'Lowpass (200Hz)',
        'Lowpass (200Hz)',
        'Bandpass (10-5000Hz)',
        'Bandpass (10-5000Hz)',
        'Bandpass (10-5000Hz)',
        'No filtering'  # AE 不滤波，仅作说明，不在图中使用
    ]

    # 确保索引不越界
    end_idx = min(start_idx + length, raw_data.shape[0])
    actual_length = end_idx - start_idx

    # 创建“真实时间轴”：从整段记录起始算起的时间（秒）
    # t_start = start_idx / fs, t_end = (end_idx - 1) / fs
    time = (np.arange(actual_length) + start_idx) / fs
    t_start = start_idx / fs
    t_end = (end_idx - 1) / fs

    # 创建图形
    fig, axes = plt.subplots(7, 2, figsize=(16, 14))
    fig.suptitle(
        f'Signal Preprocessing: Before vs After Filtering\n'
        f'Time segment: {t_start:.4f} s – {t_end:.4f} s',
        fontsize=16,
        fontweight='bold'
    )

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c',
              '#d62728', '#9467bd', '#8c564b', '#e377c2']

    for ch in range(7):
        # 左：原始信号
        axes[ch, 0].plot(
            time,
            raw_data[start_idx:end_idx, ch],
            linewidth=1.5,
            color=colors[ch],
            alpha=0.8
        )
        if ch < 6:
            axes[ch, 0].set_title(
                f'{channel_names[ch]} - Raw Signal',
                fontsize=11,
                fontweight='bold'
            )
        else:
            # AE 通道，特别说明为原始未滤波信号
            axes[ch, 0].set_title(
                f'{channel_names[ch]} - Raw AE Signal (No filtering)',
                fontsize=11,
                fontweight='bold'
            )

        axes[ch, 0].set_ylabel('Amplitude', fontsize=9)
        axes[ch, 0].grid(True, alpha=0.3)
        axes[ch, 0].tick_params(labelsize=8)

        # 右：仅对 ch0–5 显示滤波后结果
        if ch < 6:
            axes[ch, 1].plot(
                time,
                processed_data[start_idx:end_idx, ch],
                linewidth=1.5,
                color=colors[ch],
                alpha=0.8
            )
            axes[ch, 1].set_title(
                f'{channel_names[ch]} - Filtered ({filter_types[ch]})',
                fontsize=11,
                fontweight='bold'
            )
            axes[ch, 1].set_ylabel('Amplitude', fontsize=9)
            axes[ch, 1].grid(True, alpha=0.3)
            axes[ch, 1].tick_params(labelsize=8)
        else:
            # AE 通道右侧子图关闭，只保留左侧原始 AE
            axes[ch, 1].axis('off')
            axes[ch, 1].set_visible(False)

        # 只在最后一行添加 x 轴标签（说明为绝对时间）
        if ch == 6:
            axes[ch, 0].set_xlabel(
                'Time from start of record (s)',
                fontsize=10
            )
            # 右侧被关闭，无需设置标签

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图像已保存至: {save_path}")

    plt.show()


def process_and_visualize_csv(csv_path, fs=50000, start_idx=0,
                              length=10000, save_path=None):
    """
    从CSV文件读取数据，进行预处理并可视化

    Args:
        csv_path: CSV文件路径
        fs: 采样率（默认50000 Hz）
        start_idx: 起始索引
        length: 显示的数据点数量
        save_path: 保存路径（可选）
    """
    # 读取CSV文件
    print(f"正在读取文件: {csv_path}")
    df = pd.read_csv(csv_path, header=None)

    # 提取前7列作为传感器数据
    raw_data = df.iloc[:, :7].values.astype(np.float32)
    print(f"数据形状: {raw_data.shape}")
    print(f"采样率: {fs} Hz")

    # 预处理
    print("正在进行信号预处理...")
    processed_data = preprocess_signal(raw_data, fs)
    print("预处理完成！")

    # 可视化
    print("正在生成可视化图像...")
    visualize_preprocessing(
        raw_data,
        processed_data,
        fs,
        start_idx=start_idx,
        length=length,
        save_path=save_path
    )


def batch_process_and_compare(csv_files, fs=50000, start_idx=0,
                              length=5000, output_dir=None):
    """
    批量处理多个CSV文件并对比

    Args:
        csv_files: CSV文件路径列表
        fs: 采样率
        start_idx: 起始索引
        length: 显示的数据点数量
        output_dir: 输出目录（可选）
    """
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    for csv_path in csv_files:
        csv_path = Path(csv_path)
        if not csv_path.exists():
            print(f"警告: 文件不存在 - {csv_path}")
            continue

        save_path = None
        if output_dir:
            save_path = output_dir / f"{csv_path.stem}_preprocessed.png"

        print(f"\n处理文件: {csv_path.name}")
        process_and_visualize_csv(
            str(csv_path),
            fs=fs,
            start_idx=start_idx,
            length=length,
            save_path=save_path
        )


# ------------------ 示例用法 ------------------
if __name__ == "__main__":
    # 示例1: 处理单个CSV文件
    # 请根据实际路径修改
    csv_file = "c_4_016.csv"  # 或完整路径，例如: "D:\\PHM2010\\c1\\c1\\c_1_001.csv"

    # 检查文件是否存在
    if Path(csv_file).exists():
        process_and_visualize_csv(
            csv_file,
            fs=50000,
            start_idx=50000,   # 从第50000个数据点开始
            length=10000,      # 显示10000个数据点
            save_path="preprocessed_signal_comparison.png"  # 可选：保存图像
        )
    else:
        print(f"文件不存在: {csv_file}")
        print("\n使用方法:")
        print("1. 处理单个文件:")
        print("   process_and_visualize_csv('path/to/file.csv', fs=50000)")
        print("\n2. 批量处理:")
        print("   csv_files = ['file1.csv', 'file2.csv']")
        print("   batch_process_and_compare(csv_files)")
        print("\n3. 直接使用预处理函数:")
        print("   raw_data = pd.read_csv('file.csv', header=None).iloc[:, :7].values")
        print("   processed_data = preprocess_signal(raw_data, fs=50000)")