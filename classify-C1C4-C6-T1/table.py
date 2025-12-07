#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
计算指标表脚本：从results.csv文件读取真实标签和预测标签，计算Accuracy、Precision、Recall、Specificity等指标
支持多个时间点（T1、T2、T3）的计算，并计算平均值

Usage example:
    python calculate_metrics.py \
      --csv_files t1_results.csv t2_results.csv t3_results.csv \
      --output_table metrics_table.csv
"""

import argparse
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    confusion_matrix
)


def calculate_specificity(cm, class_idx):
    """
    计算特定类别的特异性（Specificity）

    Parameters:
        cm: 混淆矩阵
        class_idx: 类别索引

    Returns:
        specificity: 特异性值
    """
    TP = cm[class_idx, class_idx]
    FN = cm[class_idx, :].sum() - TP
    FP = cm[:, class_idx].sum() - TP
    TN = cm.sum() - TP - FP - FN

    if (TN + FP) > 0:
        return TN / (TN + FP)
    else:
        return 0.0


def calculate_metrics_from_csv(csv_path):
    """
    从CSV文件读取真实标签和预测标签，计算各种指标

    Parameters:
        csv_path: CSV文件路径，包含True和Pred两列

    Returns:
        dict: 包含各种指标的字典
    """
    # 读取CSV文件
    df = pd.read_csv(csv_path)

    if 'True' not in df.columns or 'Pred' not in df.columns:
        raise ValueError(f"CSV文件必须包含'True'和'Pred'两列。当前列名: {df.columns.tolist()}")

    y_true = df['True'].values
    y_pred = df['Pred'].values

    # 计算混淆矩阵
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

    # 计算Accuracy
    accuracy = accuracy_score(y_true, y_pred)

    # 计算每个类别的Precision（使用macro平均，但我们需要每个类别的值）
    precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0, labels=[0, 1, 2])
    precision_initial = precision_per_class[0]  # Initial (类别0)
    precision_stable = precision_per_class[1]  # Stable (类别1)
    precision_severe = precision_per_class[2]  # Severe (类别2)

    # 计算每个类别的Recall
    recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0, labels=[0, 1, 2])
    recall_initial = recall_per_class[0]
    recall_stable = recall_per_class[1]
    recall_severe = recall_per_class[2]  # Severe (类别2)

    # 计算Severe类别的Specificity
    specificity_severe = calculate_specificity(cm, 2)  # Severe是类别2

    return {
        'accuracy': accuracy,
        'precision_initial': precision_initial,
        'precision_stable': precision_stable,
        'precision_severe': precision_severe,
        'recall_severe': recall_severe,
        'specificity_severe': specificity_severe,
        'confusion_matrix': cm
    }


def create_metrics_table(csv_files, time_labels=None):
    """
    从多个CSV文件计算指标，并生成表格

    Parameters:
        csv_files: CSV文件路径列表
        time_labels: 时间点标签列表（如['T1', 'T2', 'T3']），如果为None则使用T1, T2, ...

    Returns:
        pd.DataFrame: 指标表格
    """
    if time_labels is None:
        time_labels = [f'T{i + 1}' for i in range(len(csv_files))]

    if len(csv_files) != len(time_labels):
        raise ValueError("CSV文件数量和时间标签数量必须一致")

    # 存储所有时间点的指标
    all_metrics = []

    for csv_file, time_label in zip(csv_files, time_labels):
        print(f"正在处理 {time_label}: {csv_file}")
        metrics = calculate_metrics_from_csv(csv_file)
        metrics['time'] = time_label
        all_metrics.append(metrics)

    # 构建表格数据
    table_data = []

    # 1. Accuracy
    accuracy_row = {
        'Indicators': 'Accuracy (%)',
        'Stage': '-',
    }
    accuracy_values = [m['accuracy'] for m in all_metrics]
    for time_label, val in zip(time_labels, accuracy_values):
        accuracy_row[time_label] = val
    accuracy_row['Average'] = np.mean(accuracy_values)
    table_data.append(accuracy_row)

    # 2. Precision - Initial
    prec_initial_row = {
        'Indicators': 'Precision (%)',
        'Stage': 'Initial',
    }
    prec_initial_values = [m['precision_initial'] for m in all_metrics]
    for time_label, val in zip(time_labels, prec_initial_values):
        prec_initial_row[time_label] = val
    prec_initial_row['Average'] = np.mean(prec_initial_values)
    table_data.append(prec_initial_row)

    # 3. Precision - Stable
    prec_stable_row = {
        'Indicators': 'Precision (%)',
        'Stage': 'Stable',
    }
    prec_stable_values = [m['precision_stable'] for m in all_metrics]
    for time_label, val in zip(time_labels, prec_stable_values):
        prec_stable_row[time_label] = val
    prec_stable_row['Average'] = np.mean(prec_stable_values)
    table_data.append(prec_stable_row)

    # 4. Recall - Severe
    recall_severe_row = {
        'Indicators': 'Recall (%)',
        'Stage': 'Severe',
    }
    recall_severe_values = [m['recall_severe'] for m in all_metrics]
    for time_label, val in zip(time_labels, recall_severe_values):
        recall_severe_row[time_label] = val
    recall_severe_row['Average'] = np.mean(recall_severe_values)
    table_data.append(recall_severe_row)

    # 5. Specificity - Severe
    spec_severe_row = {
        'Indicators': 'Specificity (%)',
        'Stage': 'Severe',
    }
    spec_severe_values = [m['specificity_severe'] for m in all_metrics]
    for time_label, val in zip(time_labels, spec_severe_values):
        spec_severe_row[time_label] = val
    spec_severe_row['Average'] = np.mean(spec_severe_values)
    table_data.append(spec_severe_row)

    # 创建DataFrame
    columns = ['Indicators', 'Stage'] + time_labels + ['Average']
    df_table = pd.DataFrame(table_data, columns=columns)

    return df_table


def main():
    parser = argparse.ArgumentParser(
        description="从CSV文件计算指标表"
    )
    parser.add_argument(
        "--csv_files",
        type=str,
        nargs='+',
        required=True,
        help="CSV文件路径列表，例如: t1_results.csv t2_results.csv t3_results.csv"
    )
    parser.add_argument(
        "--time_labels",
        type=str,
        nargs='+',
        default=None,
        help="时间点标签列表，例如: T1 T2 T3（可选，默认使用T1, T2, ...）"
    )
    parser.add_argument(
        "--output_table",
        type=str,
        default="metrics_table.csv",
        help="输出表格的CSV文件路径"
    )
    parser.add_argument(
        "--output_excel",
        type=str,
        default=None,
        help="输出Excel文件路径（可选）"
    )

    args = parser.parse_args()

    # 创建指标表
    print("开始计算指标...")
    metrics_table = create_metrics_table(args.csv_files, args.time_labels)

    # 保存为CSV
    metrics_table.to_csv(args.output_table, index=False, float_format='%.4f')
    print(f"\n指标表已保存到: {args.output_table}")

    # 如果指定了Excel输出路径，也保存为Excel
    if args.output_excel:
        try:
            metrics_table.to_excel(args.output_excel, index=False, float_format='%.4f')
            print(f"指标表已保存到Excel: {args.output_excel}")
        except ImportError:
            print("警告: 无法保存Excel文件，请安装openpyxl: pip install openpyxl")

    # 打印表格
    print("\n指标表:")
    print("=" * 80)
    print(metrics_table.to_string(index=False))
    print("=" * 80)


if __name__ == "__main__":
    main()