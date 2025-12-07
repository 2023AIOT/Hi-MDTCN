#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hi-MDTCN: Hierarchical Multi-scale Dilated Temporal Convolutional Network for tool condition monitoring
三分类 Demo for 刀具磨损预测

标签定义：
  第1至第50道次：初始磨损 0
  第51至第175道次：正常磨损 1
  第176至第315道次：严重磨损 2

Metrics:
  在训练集和测试集上打印 accuracy、precision、recall、specificity 以及 AUC

Usage:
    python ds_tcn_demo.py --base_path D:\\PHM2010 --train_sets 1,4 --val_sets 6 \
                          --test_sets 6 --batch_size 16 --epochs 200 --lr 1e-3
"""

import os
import math
import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

# 数字滤波预处理所需
from scipy.signal import butter, filtfilt

# scikit-learn metrics
from sklearn.metrics import accuracy_score, precision_score, recall_score, \
                            roc_auc_score, confusion_matrix
import time
from datetime import datetime
import psutil  # 可选，用于系统资源监控


# 固定序列长度 & 分段数
TARGET_LEN = 50000
NUM_SEG    = 50
SEG_LEN    = math.ceil(TARGET_LEN / NUM_SEG)
OFFSET     = 10000  # 取尾部 OFFSET=10000，再往前裁剪 TARGET_LEN


def get_gpu_info(device):
    """获取GPU使用信息"""
    if device.type == 'cuda':
        try:
            # 显存使用情况（MB）
            allocated = torch.cuda.memory_allocated(device) / 1024 ** 2
            reserved = torch.cuda.memory_reserved(device) / 1024 ** 2
            max_allocated = torch.cuda.max_memory_allocated(device) / 1024 ** 2

            # GPU 设备信息
            gpu_name = torch.cuda.get_device_name(device)

            return {
                'gpu_name': gpu_name,
                'allocated_mb': allocated,
                'reserved_mb': reserved,
                'max_allocated_mb': max_allocated
            }
        except Exception as e:
            return {'error': str(e)}
    else:
        return {'device': 'CPU'}


def format_time(seconds):
    """格式化时间显示"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"

def set_seed(seed=42):
    """设置所有随机数生成器的种子，确保结果可复现"""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # 确保 CuDNN 使用确定性算法
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # 设置 Python 哈希种子
    os.environ['PYTHONHASHSEED'] = str(seed)

# ------------------ 预处理函数 ------------------
def design_butter(filter_type, cutoff, fs, order=4):
    """
    生成 Butterworth 滤波器参数
    filter_type: 'lowpass' | 'highpass' | 'bandpass'
    cutoff: 单值或 [low, high]
    fs: 采样率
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
      - 力信号 (ch0-2) & 声发射 (ch6) 低通滤波（200Hz）
      - 振动信号 (ch3-5) 带通滤波（10Hz–3000Hz）
    data: np.ndarray, shape [N,7]
    fs: 采样率
    """
    out = data.copy()
    # 1) 低通滤波：力 + AE
    b_lp, a_lp = design_butter('lowpass', 1600, fs, order=4)
    for ch in [0, 1, 2]:
        out[:, ch] = filtfilt(b_lp, a_lp, out[:, ch])
    # 2) 带通滤波：振动
    b_bp, a_bp = design_butter('bandpass', [10, 5000], fs, order=4)
    for ch in [3, 4, 5]:
        out[:, ch] = filtfilt(b_bp, a_bp, out[:, ch])
    return out


# def preprocess_signal(data, fs):
#     """
#     对 7 通道原始信号做滤波去噪（基于最优滤波频率分析结果）：
#       - 力信号 X轴 (ch0): 1200Hz 低通滤波
#       - 力信号 Y轴 (ch1): 1200Hz 低通滤波
#       - 力信号 Z轴 (ch2): 600Hz 低通滤波
#       - 振动信号 (ch3-5): 50-8000Hz 带通滤波
#       - 声发射 (ch6): 根据实际需求设置
#
#     data: np.ndarray, shape [N,7]
#     fs: 采样率
#     """
#     from scipy.signal import filtfilt
#
#     out = data.copy()
#
#     # 1) 力信号 X轴 (ch0): 5000Hz 低通滤波
#     b_lp_x, a_lp_x = design_butter('lowpass', 1200, fs, order=4)
#     out[:, 0] = filtfilt(b_lp_x, a_lp_x, out[:, 0])
#
#     # 2) 力信号 Y轴 (ch1): 5000Hz 低通滤波
#     b_lp_y, a_lp_y = design_butter('lowpass', 1200, fs, order=4)
#     out[:, 1] = filtfilt(b_lp_y, a_lp_y, out[:, 1])
#
#     # 3) 力信号 Z轴 (ch2): 100-2000Hz 带通滤波
#     b_bp_z, a_bp_z = design_butter('lowpass', 600, fs, order=4)
#     out[:, 2] = filtfilt(b_bp_z, a_bp_z, out[:, 2])
#
#     # 4) 振动信号 (ch3-5): 10-10000Hz 带通滤波
#     b_bp_vib, a_bp_vib = design_butter('bandpass', [50, 8000], fs, order=4)
#     for ch in [3, 4, 5]:
#         out[:, ch] = filtfilt(b_bp_vib, a_bp_vib, out[:, ch])
#
#     # 5) 声发射 (ch6): 可根据需要设置
#     return out
# ------------------ 模型组件 ------------------
class ChannelAttentionBlock(nn.Module):
    def __init__(self, channels, k_size=3):
        super().__init__()
        self.avg_pool = nn.AdaptiveMaxPool1d(1)
        self.conv     = nn.Conv1d(1, 1, kernel_size=k_size,
                                  padding=(k_size-1)//2, bias=False)
        self.sigmoid  = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x)
        y = y.transpose(1,2)
        y = self.conv(y)
        y = self.sigmoid(y)
        y = y.transpose(1,2)
        return x * y

class DSConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels,
                 kernel_size, dilation=1, dropout=0.2):
        super().__init__()
        padding = (kernel_size - 1)//2 * dilation
        self.conv    = nn.Conv1d(in_channels, out_channels,
                                 kernel_size=kernel_size,
                                 padding=padding,
                                 dilation=dilation,
                                 bias=True)
        self.bn      = nn.BatchNorm1d(out_channels)
        self.relu    = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.dropout(x)
        return x

class ResidualDSBlock(nn.Module):
    def __init__(self, in_channels, out_channels,
                 kernel_size, dilation, dropout):
        super().__init__()
        self.conv1 = DSConvBlock(in_channels,  out_channels,
                                 kernel_size, dilation, dropout)
        self.conv2 = DSConvBlock(out_channels, out_channels,
                                 kernel_size, dilation, dropout)
        self.ca   = ChannelAttentionBlock(out_channels)
        self.down  = (nn.Conv1d(in_channels, out_channels, 1, bias=False)
                      if in_channels != out_channels else None)
        self.relu  = nn.ReLU(inplace=True)

    def forward(self, x):
        res = x if self.down is None else self.down(x)
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.ca(out)
        out = self.relu(out + res)
        return out

class SegmentEncoder(nn.Module):
    def __init__(self, seg_channels, kernel_size=3, dropout=0.2):
        super().__init__()
        # 力传感器分支
        self.dyn_conv = DSConvBlock(3, seg_channels, kernel_size, dilation=1, dropout=dropout)
        self.dyn_ca  = ChannelAttentionBlock(seg_channels)
        self.dyn_pool = nn.AdaptiveMaxPool1d(1)
        # 振动传感器分支
        self.acc_conv = DSConvBlock(3, seg_channels, kernel_size, dilation=1, dropout=dropout)
        self.acc_ca  = ChannelAttentionBlock(seg_channels)
        self.acc_pool = nn.AdaptiveMaxPool1d(1)
        # 声发射分支
        self.ae_conv  = DSConvBlock(1, seg_channels, kernel_size, dilation=1, dropout=dropout)
        self.ae_pool  = nn.AdaptiveMaxPool1d(1)
        # 融合模块
        self.fuse_conv1 = DSConvBlock(seg_channels*3, seg_channels,
                                      kernel_size, dilation=1, dropout=dropout)
        self.fuse_ca1  = ChannelAttentionBlock(seg_channels)
        self.fuse_conv2 = DSConvBlock(seg_channels, seg_channels,
                                      kernel_size, dilation=1, dropout=dropout)
        self.fuse_ca2  = ChannelAttentionBlock(seg_channels)
        self.dropout    = nn.Dropout(dropout)

    def forward(self, x):
        dyn = x[:, :3, :]
        acc = x[:, 3:6, :]
        ae  = x[:, 6:, :]

        dyn = self.dyn_conv(dyn)
        dyn = self.dyn_ca(dyn)
        dyn = self.dyn_pool(dyn).squeeze(-1)

        acc = self.acc_conv(acc)
        acc = self.acc_ca(acc)
        acc = self.acc_pool(acc).squeeze(-1)

        ae  = self.ae_conv(ae)
        ae  = self.ae_pool(ae).squeeze(-1)

        f = torch.cat([dyn, acc, ae], dim=1)
        f = f.unsqueeze(-1)

        f = self.fuse_conv1(f)
        f = self.fuse_ca1(f)
        f = self.fuse_conv2(f)
        f = self.fuse_ca2(f)
        f = self.dropout(f)

        return f.squeeze(-1)

class HierarchicalTCNClassifier(nn.Module):
    def __init__(self,
                 in_channels   = 7,
                 seg_channels  = 32,
                 seq_channels  = 32,
                 kernel_size   = 3,
                 dropout       = 0.2,
                 seq_dilations = [1, 2, 4],
                 num_classes   = 3):
        super().__init__()
        self.num_seg      = NUM_SEG
        self.seg_channels = seg_channels

        self.seg_encoder = SegmentEncoder(seg_channels,
                                          kernel_size=kernel_size,
                                          dropout=dropout)

        layers = []
        prev = seg_channels
        for d in seq_dilations:
            layers.append(ResidualDSBlock(prev, seq_channels,
                                          kernel_size, dilation=d,
                                          dropout=dropout))
            prev = seq_channels
        self.seq_tcn  = nn.Sequential(*layers)
        self.seq_pool = nn.AdaptiveMaxPool1d(1)

        self.fc = nn.Linear(seq_channels, num_classes)

    def forward(self, x):
        B, S, C, L = x.shape
        x = x.view(B*S, C, L)
        x = self.seg_encoder(x)
        x = x.view(B, self.seg_channels, S)
        x = self.seq_tcn(x)
        x = self.seq_pool(x).squeeze(-1)
        return self.fc(x)

# ------------------ 数据集 & Loader ------------------
class PHM2010Dataset(Dataset):
    def __init__(self, path, set_ids):
        self.base        = Path(path)
        self.set_ids     = set_ids
        self.label_files = {}
        self.cum_counts  = []
        tot = 0
        for sid in set_ids:
            df = pd.read_csv(self.base/f"c{sid}"/f"c{sid}_wear.csv")
            self.label_files[sid] = df
            tot += len(df)
            self.cum_counts.append((sid, tot))
        self.num_seg = NUM_SEG
        self.seg_len = SEG_LEN

    def __len__(self):
        return self.cum_counts[-1][1] if self.cum_counts else 0

    def __getitem__(self, idx):
        # 定位 set id 与行
        for i, (sid, cum) in enumerate(self.cum_counts):
            if idx < cum:
                prev = self.cum_counts[i-1][1] if i>0 else 0
                row = self.label_files[sid].iloc[idx-prev]
                break
        sid    = int(sid)
        cut_id = int(row['cut'])

        # 读传感器 CSV
        f = self.base/f"c{sid}"/f"c{sid}"/f"c_{sid}_{cut_id:03d}.csv"
        data = pd.read_csv(f, header=None).iloc[:, :7].values.astype(np.float32)

        # 预处理：滤波去噪
        fs = 50000  # 根据实际采样率调整
        data = preprocess_signal(data, fs)

        # 尾部对齐截取/前向零填充
        n = data.shape[0]
        end = n - OFFSET
        if end <= 0:
            snippet = np.zeros((TARGET_LEN, 7), dtype=np.float32)
        else:
            start = end - TARGET_LEN
            if start >= 0:
                snippet = data[start:end, :]
            else:
                pad_len = -start
                pad = np.zeros((pad_len,7), dtype=np.float32)
                snippet = np.vstack([pad, data[:end, :]])

        # 通道标准化
        snippet = (snippet - snippet.mean(axis=0)) / (snippet.std(axis=0)+1e-8)

        # 时间切片 & pad → (NUM_SEG, seg_len, 7) → 转置成 (NUM_SEG,7,seg_len)
        pad_total = self.seg_len*self.num_seg - TARGET_LEN
        if pad_total > 0:
            snippet = np.vstack([snippet, np.zeros((pad_total,7),dtype=np.float32)])
        segs = snippet.reshape(self.num_seg, self.seg_len, 7)
        segs = np.transpose(segs, (0,2,1)).astype(np.float32)

        # 标签映射
        if cut_id <= 50:
            label = 0
        elif cut_id <= 175:
            label = 1
        else:
            label = 2

        return torch.tensor(segs, dtype=torch.float32), \
               torch.tensor(label, dtype=torch.long)

def collate_batch(batch):
    Xs = torch.stack([item[0] for item in batch], dim=0)
    ys = torch.stack([item[1] for item in batch], dim=0)
    return Xs, ys

# ------------------ 训练/评估 & 指标计算 ------------------
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    epoch_start = time.time()

    for batch_idx, (X, y) in enumerate(loader):
        batch_start = time.time()
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(X)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * X.size(0)

        batch_time = time.time() - batch_start
        if batch_idx == 0:  # 只在第一个batch后记录GPU信息
            gpu_info = get_gpu_info(device)

    epoch_time = time.time() - epoch_start
    return total_loss / len(loader.dataset), epoch_time, gpu_info

def evaluate_loss(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            loss = criterion(logits, y)
            total_loss += loss.item() * X.size(0)
    return total_loss / len(loader.dataset)

def compute_metrics(model, loader, device):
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
            all_y_true.append(y.cpu().numpy())
    y_true = np.concatenate(all_y_true)
    y_pred = np.concatenate(all_y_pred)
    y_prob = np.concatenate(all_y_prob)

    accuracy  = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
    recall    = recall_score(y_true, y_pred, average='macro', zero_division=0)

    cm = confusion_matrix(y_true, y_pred, labels=[0,1,2])
    spec_list = []
    for i in range(cm.shape[0]):
        TP = cm[i,i]
        FN = cm[i,:].sum() - TP
        FP = cm[:,i].sum() - TP
        TN = cm.sum() - TP - FP - FN
        spec_list.append(TN / (TN + FP) if (TN + FP) > 0 else 0.0)
    specificity = np.mean(spec_list)

    try:
        auc = roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro')
    except:
        auc = float('nan')

    return accuracy, precision, recall, specificity, auc

# ------------------ 主函数 ------------------
def main():
    set_seed(66)
    parser = argparse.ArgumentParser(
        description="Hierarchical DS-TCN PHM2010 三分类 Tool Wear Prediction")
    parser.add_argument("--base_path",  type=str, default=r"D:\\phm2010_dataset")
    parser.add_argument("--train_sets", type=str, default="1,4")
    parser.add_argument("--val_sets",   type=str, default="6")
    parser.add_argument("--test_sets",  type=str, default="")
    parser.add_argument("--batch_size", type=int, default=20)
    parser.add_argument("--epochs",     type=int, default=20)
    parser.add_argument("--lr",         type=float, default=1e-3)
    parser.add_argument("--num_workers",type=int, default=4)
    args = parser.parse_args()

    train_ids = [int(s) for s in args.train_sets.split(",") if s]
    val_ids   = [int(s) for s in args.val_sets.split(",")   if s]
    test_ids  = [int(s) for s in args.test_sets.split(",")  if s]

    train_ds = PHM2010Dataset(args.base_path, train_ids)
    val_ds   = PHM2010Dataset(args.base_path, val_ids)
    test_ds  = PHM2010Dataset(args.base_path, test_ids) if test_ids else None

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers,
                              collate_fn=collate_batch)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, num_workers=args.num_workers,
                              collate_fn=collate_batch)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size,
                              shuffle=False, num_workers=args.num_workers,
                              collate_fn=collate_batch) if test_ds else None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(device)}")

    model = HierarchicalTCNClassifier().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5)

    best_val_acc = 0.0
    total_train_time = 0.0

    # 记录训练开始时间
    training_start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        epoch_start_time = time.time()

        # 修改这里的调用，接收返回的时间信息
        tr_loss, train_epoch_time, gpu_info = train_one_epoch(model, train_loader, criterion, optimizer, device)

        # 评估时间
        eval_start = time.time()
        tr_acc, tr_prec, tr_rec, tr_spec, tr_auc = compute_metrics(model, train_loader, device)
        val_loss = evaluate_loss(model, val_loader, criterion, device)
        val_acc, val_prec, val_rec, val_spec, val_auc = compute_metrics(model, val_loader, device)
        eval_time = time.time() - eval_start

        scheduler.step(val_loss)

        epoch_total_time = time.time() - epoch_start_time
        total_train_time += epoch_total_time

        # 打印详细信息
        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"Train Loss={tr_loss:.4f} Acc={tr_acc:.4f} Prec={tr_prec:.4f} "
            f"Rec={tr_rec:.4f} Spec={tr_spec:.4f} AUC={tr_auc:.4f} | "
            f"Val   Loss={val_loss:.4f} Acc={val_acc:.4f} Prec={val_prec:.4f} "
            f"Rec={val_rec:.4f} Spec={val_spec:.4f} AUC={val_auc:.4f}"
        )

        # 打印时间和GPU信息
        print(
            f"  Time: Train={format_time(train_epoch_time)}, "
            f"Eval={format_time(eval_time)}, "
            f"Total={format_time(epoch_total_time)} | "
            f"Elapsed={format_time(total_train_time)}"
        )

        if device.type == 'cuda':
            print(
                f"  GPU: Allocated={gpu_info.get('allocated_mb', 0):.1f}MB, "
                f"Reserved={gpu_info.get('reserved_mb', 0):.1f}MB, "
                f"Peak={gpu_info.get('max_allocated_mb', 0):.1f}MB"
            )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "best_model.pth")
            print("  ✓ Saved best_model.pth")
        print("-" * 100)

    # 训练结束，打印总时间
    total_time = time.time() - training_start_time
    print(f"\n{'=' * 100}")
    print(f"Training completed!")
    print(f"Total training time: {format_time(total_time)} ({total_time:.2f} seconds)")
    print(f"Average time per epoch: {format_time(total_time / args.epochs)} ({total_time / args.epochs:.2f} seconds)")

    if device.type == 'cuda':
        final_gpu_info = get_gpu_info(device)
        print(f"Final GPU usage - Allocated: {final_gpu_info.get('allocated_mb', 0):.1f}MB, "
              f"Peak: {final_gpu_info.get('max_allocated_mb', 0):.1f}MB")
    print(f"{'=' * 100}\n")


    if test_loader:
        te_acc, te_prec, te_rec, te_spec, te_auc = compute_metrics(model, test_loader, device)
        print(f"Test Metrics     -> Acc={te_acc:.4f}, Prec={te_prec:.4f}, Recall={te_rec:.4f}, Spec={te_spec:.4f}, AUC={te_auc:.4f}")
    else:
        print("No test sets provided.")

if __name__ == "__main__":
    main()
