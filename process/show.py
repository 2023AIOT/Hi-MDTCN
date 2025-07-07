import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 设置全局字体为Arial
plt.rcParams['font.family'] = 'Arial'

# 增大所有文本的默认大小
plt.rcParams['font.size'] = 14
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['xtick.labelsize'] = 14
plt.rcParams['ytick.labelsize'] = 14
plt.rcParams['legend.fontsize'] = 14

# ================================
# 1. Read CSV file and confirm the first column is force signal
# ================================
csv_path = "c_4_016.csv"   # Please change to your file path
df = pd.read_csv(csv_path, header=None)

# ================================
# 2. Extract "raw force signal" column (column 0)
# ================================
force_raw = df.iloc[:, 0].values
N = len(force_raw)

# ================================
# 3. Apply moving average smoothing to force signal (optional)
# ================================
window = 500
force_smooth = np.convolve(force_raw, np.ones(window)/window, mode="same")

# ================================
# 4. Calculate first-order difference (diff)
# ================================
diff = np.diff(force_smooth)  # length N-1

# ================================
# 5. Automatically calculate difference threshold
# ================================
abs_diff = np.abs(diff)
median_abs = np.median(abs_diff)
std_abs = np.std(abs_diff)
k = 1.5
threshold = median_abs + k * std_abs
print(f"median(|diff|)= {median_abs:.5f}, std(|diff|)= {std_abs:.5f}, threshold = {threshold:.5f}")

# ================================
# 6. Create mask_large
# ================================
mask_large = abs_diff > threshold

# ================================
# 7. Find "feed→cutting" transition (forward traversal)
# ================================
ℓ = 10  # consecutive frames
start_idx = None
length = 0
for i in range(len(diff)):
    if abs_diff[i] > threshold and diff[i] > 0:
        length += 1
    else:
        length = 0

    if length >= ℓ:
        # diff[i] corresponds to f_smooth[i+1] - f_smooth[i]
        # When i is the last frame of consecutive ℓ frames of "positive jump",
        # (i-(ℓ-1))+1 is considered as the position entering cutting
        start_idx = i - (ℓ - 1) + 1
        break

if start_idx is None:
    raise RuntimeError("No continuous ℓ frames of positive increase detected, please reduce ℓ or check threshold.")

# ================================
# 8. Find "cutting→retraction" transition (reverse traversal)
# ================================
end_idx = None
length = 0
for ii in range(len(diff)-1, -1, -1):  # search from end to beginning
    if abs_diff[ii] > threshold and diff[ii] < 0:
        length += 1
    else:
        length = 0

    if length >= ℓ:
        # When ii is the first frame of consecutive ℓ frames of "negative jump",
        # retraction roughly occurs at (ii+(ℓ-1))+1
        end_idx = ii + (ℓ - 1) + 1
        break

if end_idx is None:
    raise RuntimeError("No continuous ℓ frames of negative decrease detected, please reduce ℓ or check threshold.")

# ================================
# 9. Visualization: plot signal and segmentation points
# ================================
plt.figure(figsize=(8, 6))

plt.subplot(2, 1, 1)
plt.plot(force_raw,   color="lightblue", alpha=0.4, label="Raw Force Signal")
plt.plot(force_smooth, color="orange", linewidth=1.0, label="Moving Average Signal")
plt.axvline(start_idx, color="green", linestyle="--", label=f"Feed End")
plt.axvline(end_idx,   color="magenta", linestyle="--", label=f"Retraction Start")
plt.ylabel("Force Signal Amplitude")
plt.title("Force Signal Processing", fontsize=14)
plt.legend(loc="upper right", fontsize=12)
# plt.grid(alpha=0.3)

plt.subplot(2, 1, 2)
x_diff = np.arange(len(diff))
plt.plot(x_diff, diff, color="crimson", linewidth=0.8, label="First-order diff = f[i+1]-f[i]")
plt.hlines([threshold, -threshold], xmin=0, xmax=len(diff)-1,
           colors="red", linestyles="--", label=f"±threshold = ±{threshold:.3f}")
# plt.scatter(start_idx - 1, diff[start_idx - 1], color="green", s=50, label="Cutting Start Point")
# plt.scatter(end_idx - 1,   diff[end_idx - 1],   color="purple", s=50, label="Retraction Start Point")
plt.xlabel("Sampling point index i")
plt.ylabel("diff ")
plt.title("First-order Difference Analysis", fontsize=14)
plt.legend(loc="upper right", fontsize=12)
# plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()

# ================================
# 10. Print and trim results
# ================================
print("===== Segmentation Results =====")
print(f"Cutting Start Position (start_idx)")
print(f"Retraction Start Position (end_idx)")
print(f"Original Data Length = {N}")
print(f"\"Stable Cutting\" Segment Length = {end_idx - start_idx + 1}")

# Save the trimmed DataFrame
df_trimmed = df.iloc[start_idx : end_idx+1].reset_index(drop=True)
df_trimmed.to_csv("trimmed_by_diff_runlength.csv", index=False)

print("Trimmed data has been saved to: trimmed_by_diff_runlength.csv")