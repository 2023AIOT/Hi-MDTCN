#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Validation script: Uses saved best_model.pth to validate model performance, calculates accuracy, precision,
recall, specificity, AUC, and saves true and predicted labels to a CSV file, along with confusion matrix visualization.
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
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    roc_auc_score, confusion_matrix
)
# Assuming train.py is in the same directory with PHM2010Dataset, collate_batch, HierarchicalTCNClassifier
import train as demo


def evaluate(model, loader, device):
    """
    Perform inference on data in the DataLoader, returns five evaluation metrics
    along with all true labels and predictions.
    """
    model.eval()
    all_y_true = []
    all_y_pred = []
    all_y_prob = []
    with torch.no_grad():
        for X, y in loader:
            X = X.to(device)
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

    return accuracy, precision, recall, specificity, auc, y_true, y_pred, cm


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
    model = demo.HierarchicalTCNClassifier().to(device)
    state = torch.load(args.model_path, map_location=device)
    model.load_state_dict(state)

    # Perform evaluation
    acc, prec, rec, spec, auc, y_true, y_pred, cm = evaluate(model, loader, device)

    # Print metrics
    print(f"Evaluation Metrics -> "
          f"Acc={acc:.4f}, Prec={prec:.4f}, Recall={rec:.4f}, "
          f"Spec={spec:.4f}, AUC={auc:.4f}")

    # Generate confusion matrix visualization
    class_names = ['Initial', 'Stable', 'Severe']
    plot_confusion_matrix(cm, class_names, args.cm_output)

    # Save true and predicted labels to CSV
    df = pd.DataFrame({"True": y_true, "Pred": y_pred})
    df.to_csv(args.output_csv, index=False)
    print(f"True and predicted labels saved to {args.output_csv}")


if __name__ == "__main__":
    main()