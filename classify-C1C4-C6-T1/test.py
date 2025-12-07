#!/usr/bin/env python3

# -*- coding: utf-8 -*-

"""
Validation script: Uses saved best_model.pth to validate model performance, calculates accuracy, precision,
recall, specificity, AUC, and saves true and predicted labels to a CSV file, along with confusion matrix visualization.
Also measures inference time for real-time performance evaluation.

Usage example:
    python validate.py \
      --base_path D:\\PHM2010 \
      --test_sets 6 \
      --batch_size 16 \
      --num_workers 4 \
      --model_path best_model.pth \
      --output_csv c6_results.csv \
      --cm_output confusion_matrix.png
"""

import argparse
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
import time
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    roc_auc_score, confusion_matrix
)

# Assuming train.py is in the same directory with PHM2010Dataset, collate_batch, HierarchicalTCNClassifier
import train as demo


def evaluate(model, loader, device, warmup_iters=10, timing_iters=100):
    """
    Perform inference on data in the DataLoader, returns five evaluation metrics
    along with all true labels and predictions, and inference timing statistics.

    Parameters:
        model: The model to evaluate
        loader: DataLoader for test data
        device: Device to run inference on
        warmup_iters: Number of warmup iterations for timing
        timing_iters: Number of iterations to measure timing
    """
    model.eval()
    all_y_true = []
    all_y_pred = []
    all_y_prob = []

    # Timing measurements
    batch_times = []
    single_sample_times = []

    with torch.no_grad():
        iter_count = 0
        total_samples = 0

        for X, y in loader:
            X = X.to(device)

            # Warmup phase
            if iter_count < warmup_iters:
                _ = model(X)
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                iter_count += 1
                continue

            # Timing phase
            if iter_count < warmup_iters + timing_iters:
                # Batch inference time
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                start_time = time.perf_counter()

                logits = model(X)

                if device.type == 'cuda':
                    torch.cuda.synchronize()
                end_time = time.perf_counter()

                batch_time = (end_time - start_time) * 1000  # Convert to milliseconds
                batch_times.append(batch_time)
                single_sample_time = batch_time / X.size(0)  # Time per sample
                single_sample_times.append(single_sample_time)
                total_samples += X.size(0)

                probs = torch.softmax(logits, dim=1).cpu().numpy()
                preds = np.argmax(probs, axis=1)
                all_y_prob.append(probs)
                all_y_pred.append(preds)
                all_y_true.append(y.numpy())

                iter_count += 1
            else:
                # Regular inference without timing
                logits = model(X)
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                preds = np.argmax(probs, axis=1)
                all_y_prob.append(probs)
                all_y_pred.append(preds)
                all_y_true.append(y.numpy())

    y_true = np.concatenate(all_y_true)
    y_pred = np.concatenate(all_y_pred)
    y_prob = np.concatenate(all_y_prob)

    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
    recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    spec_list = []
    for i in range(cm.shape[0]):
        TP = cm[i, i]
        FN = cm[i, :].sum() - TP
        FP = cm[:, i].sum() - TP
        TN = cm.sum() - TP - FP - FN
        spec_list.append(TN / (TN + FP) if (TN + FP) > 0 else 0.0)
    specificity = np.mean(spec_list)
    try:
        auc = roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro')
    except Exception:
        auc = float('nan')

    # Calculate timing statistics
    timing_stats = {}
    if batch_times:
        timing_stats['mean_batch_time_ms'] = np.mean(batch_times)
        timing_stats['std_batch_time_ms'] = np.std(batch_times)
        timing_stats['min_batch_time_ms'] = np.min(batch_times)
        timing_stats['max_batch_time_ms'] = np.max(batch_times)
        timing_stats['mean_sample_time_ms'] = np.mean(single_sample_times)
        timing_stats['std_sample_time_ms'] = np.std(single_sample_times)
        timing_stats['min_sample_time_ms'] = np.min(single_sample_times)
        timing_stats['max_sample_time_ms'] = np.max(single_sample_times)
        timing_stats['throughput_samples_per_sec'] = 1000.0 / timing_stats['mean_sample_time_ms']
        timing_stats['total_timed_samples'] = total_samples
    else:
        # If no timing data, return None values
        timing_stats = {
            'mean_batch_time_ms': None,
            'std_batch_time_ms': None,
            'min_batch_time_ms': None,
            'max_batch_time_ms': None,
            'mean_sample_time_ms': None,
            'std_sample_time_ms': None,
            'min_sample_time_ms': None,
            'max_sample_time_ms': None,
            'throughput_samples_per_sec': None,
            'total_timed_samples': 0
        }

    return accuracy, precision, recall, specificity, auc, y_true, y_pred, cm, timing_stats


def plot_confusion_matrix(cm, class_names, output_path):
    """
    Generate and save a visualization of the confusion matrix
    Parameters:
        cm: confusion matrix
        class_names: list of class names
        output_path: output image path
    """
    # Set Arial font
    plt.rcParams['font.family'] = 'Arial'

    # Calculate percentages for annotation
    cm_percentage = np.zeros_like(cm, dtype=float)
    for i in range(cm.shape[0]):
        row_sum = cm[i, :].sum()
        if row_sum > 0:
            cm_percentage[i, :] = (cm[i, :] / row_sum) * 100

    plt.figure(figsize=(12, 10))
    # Create heatmap using the percentage values for colors
    ax = plt.gca()
    sns.heatmap(cm_percentage, annot=False, cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names,
                cbar_kws={'label': '%'})  # Changed the colorbar label to % since we're using percentages

    # Add text annotations with both count and percentage
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            # Add count on top
            ax.text(j + 0.5, i + 0.35, f"{cm[i, j]}",
                    ha="center", va="center", color="white" if cm_percentage[i, j] > 40 else "black",
                    fontsize=28)
            # Add percentage below
            ax.text(j + 0.5, i + 0.65, f"({cm_percentage[i, j]:.1f}%)",
                    ha="center", va="center", color="white" if cm_percentage[i, j] > 40 else "black",
                    fontsize=20)

    plt.ylabel('True Label', fontsize=24, labelpad=20)
    plt.xlabel('Predicted Label', fontsize=24, labelpad=20)
    plt.title('T1 Datasets', fontsize=28, pad=20)
    # Increase tick label font size
    plt.xticks(fontsize=22)
    plt.yticks(fontsize=22)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Confusion matrix saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Hierarchical DS-TCN Validation Script"
    )
    parser.add_argument("--base_path", type=str, default="D:\\PHM2010",
                        help="PHM2010 dataset root directory")
    parser.add_argument("--val_sets", type=str, default="",
                        help="Validation set numbers, comma-separated")
    parser.add_argument("--test_sets", type=str, default="6",
                        help="Test set numbers, comma-separated")
    parser.add_argument("--batch_size", type=int, default=20,
                        help="Batch size")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="Number of parallel workers for DataLoader")
    parser.add_argument("--model_path", type=str, default="best_model.pth",
                        help="Path to the saved model weights file")
    parser.add_argument("--output_csv", type=str, default="results.csv",
                        help="CSV file path to save true and predicted labels")
    parser.add_argument("--cm_output", type=str, default="confusion_matrix.png",
                        help="Path to save confusion matrix image")
    parser.add_argument("--warmup_iters", type=int, default=10,
                        help="Number of warmup iterations for timing")
    parser.add_argument("--timing_iters", type=int, default=100,
                        help="Number of iterations to measure timing")

    args = parser.parse_args()

    # Prioritize test_sets, use val_sets if not provided
    val_ids = [int(s) for s in args.val_sets.split(",") if s]
    test_ids = [int(s) for s in args.test_sets.split(",") if s]
    eval_ids = test_ids if test_ids else val_ids
    if not eval_ids:
        parser.error("Please specify set numbers via --val_sets or --test_sets")

    # Create dataset and DataLoader
    dataset = demo.PHM2010Dataset(args.base_path, eval_ids)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=demo.collate_batch
    )

    # Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    model = demo.HierarchicalTCNClassifier().to(device)
    state = torch.load(args.model_path, map_location=device)
    model.load_state_dict(state)

    # Perform evaluation
    acc, prec, rec, spec, auc, y_true, y_pred, cm, timing_stats = evaluate(
        model, loader, device,
        warmup_iters=args.warmup_iters,
        timing_iters=args.timing_iters
    )

    # Print metrics
    print(f"\n{'=' * 80}")
    print(f"Evaluation Metrics:")
    print(f"  Accuracy:  {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"  Specificity: {spec:.4f}")
    print(f"  AUC:       {auc:.4f}")
    print(f"\n{'=' * 80}")
    print(f"Inference Timing Statistics (based on {timing_stats['total_timed_samples']} samples):")
    if timing_stats['mean_sample_time_ms'] is not None:
        print(f"  Per-sample inference time:")
        print(f"    Mean:   {timing_stats['mean_sample_time_ms']:.4f} ms")
        print(f"    Std:    {timing_stats['std_sample_time_ms']:.4f} ms")
        print(f"    Min:    {timing_stats['min_sample_time_ms']:.4f} ms")
        print(f"    Max:    {timing_stats['max_sample_time_ms']:.4f} ms")
        print(f"  Per-batch inference time (batch_size={args.batch_size}):")
        print(f"    Mean:   {timing_stats['mean_batch_time_ms']:.4f} ms")
        print(f"    Std:    {timing_stats['std_batch_time_ms']:.4f} ms")
        print(f"    Min:    {timing_stats['min_batch_time_ms']:.4f} ms")
        print(f"    Max:    {timing_stats['max_batch_time_ms']:.4f} ms")
        print(f"  Throughput: {timing_stats['throughput_samples_per_sec']:.2f} samples/second")
    else:
        print("  No timing data collected (insufficient iterations)")
    print(f"{'=' * 80}\n")

    # Generate confusion matrix visualization
    class_names = ['Initial', 'Stable', 'Severe']
    plot_confusion_matrix(cm, class_names, args.cm_output)

    # Save true and predicted labels to CSV
    df = pd.DataFrame({"True": y_true, "Pred": y_pred})
    df.to_csv(args.output_csv, index=False)
    print(f"True and predicted labels saved to {args.output_csv}")

    # Save timing statistics to a separate file
    timing_csv = args.output_csv.replace('.csv', '_timing.csv')
    timing_df = pd.DataFrame([timing_stats])
    timing_df.to_csv(timing_csv, index=False)
    print(f"Timing statistics saved to {timing_csv}")


if __name__ == "__main__":
    main()