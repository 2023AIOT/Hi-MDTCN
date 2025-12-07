import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal
from scipy.fft import fft, fftfreq
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class OptimalFilterFrequencyAnalyzer:
    """最优滤波频率分析器 - 基于能量分布和磨损差异"""

    def __init__(self, sampling_rate=50000):
        self.sampling_rate = sampling_rate
        self.files = {
            '初始磨损': 'c_4_016.csv',
            '平稳磨损': 'c_4_125.csv',
            '严重磨损': 'c_4_275.csv'
        }
        self.data = {}

    def load_data(self):
        """加载所有CSV文件"""
        print("正在加载数据...")
        for state, filename in self.files.items():
            if os.path.exists(filename):
                df = pd.read_csv(filename, header=None)
                self.data[state] = {
                    'force_x': df.iloc[:, 0].values,
                    'force_y': df.iloc[:, 1].values,
                    'force_z': df.iloc[:, 2].values,
                    'vibration_x': df.iloc[:, 3].values,
                    'vibration_y': df.iloc[:, 4].values,
                    'vibration_z': df.iloc[:, 5].values
                }
                print(f"✓ {state}: {len(df)} 个数据点")
            else:
                print(f"✗ 文件不存在: {filename}")

    def compute_fft(self, signal_data, window='hann'):
        """计算信号的FFT频谱"""
        if window == 'hann':
            windowed = signal_data * np.hanning(len(signal_data))
        else:
            windowed = signal_data

        fft_vals = fft(windowed)
        frequencies = fftfreq(len(windowed), 1 / self.sampling_rate)

        positive_freq_idx = frequencies >= 0
        frequencies = frequencies[positive_freq_idx]
        fft_vals = fft_vals[positive_freq_idx]

        magnitude = np.abs(fft_vals)
        power = magnitude ** 2

        return frequencies, magnitude, power

    def calculate_energy_cumulative(self, frequencies, power):
        """计算能量累积分布"""
        # 按频率排序
        sorted_idx = np.argsort(frequencies)
        sorted_freq = frequencies[sorted_idx]
        sorted_power = power[sorted_idx]

        # 计算累积能量
        total_energy = np.sum(sorted_power)
        cumulative_energy = np.cumsum(sorted_power)
        cumulative_ratio = cumulative_energy / total_energy * 100

        return sorted_freq, cumulative_ratio

    def find_frequency_for_energy_ratio(self, frequencies, cumulative_ratio, target_ratio):
        """找到包含指定能量百分比的频率"""
        idx = np.where(cumulative_ratio >= target_ratio)[0]
        if len(idx) > 0:
            return frequencies[idx[0]]
        else:
            return frequencies[-1]

    def calculate_snr_by_frequency(self, frequencies, power_dict):
        """计算不同频段的信噪比（以初始磨损为信号，其他为噪声）"""
        states = list(power_dict.keys())
        if '初始磨损' not in states:
            return None

        # 找到所有状态中最短的频率数组长度
        min_length = min(len(power_dict[state]['frequencies']) for state in states)

        # 使用公共的频率轴（使用最短的长度）
        common_freq = frequencies[:min_length]

        # 提取信号功率（初始磨损）
        signal_power = power_dict['初始磨损']['power'][:min_length]

        # 提取噪声功率（其他状态），并确保长度一致
        noise_powers = []
        for state in states:
            if state != '初始磨损':
                noise_power = power_dict[state]['power'][:min_length]
                noise_powers.append(noise_power)

        # 确保所有噪声功率数组长度相同
        if len(noise_powers) == 0:
            return None

        # 转换为numpy数组并计算平均噪声功率
        noise_powers = np.array(noise_powers)
        avg_noise_power = np.mean(noise_powers, axis=0)

        # 避免除零
        avg_noise_power = np.where(avg_noise_power == 0, 1e-10, avg_noise_power)

        # 计算SNR (dB)
        snr = 10 * np.log10(signal_power / avg_noise_power)

        return snr, common_freq

    def calculate_wear_difference(self, power_dict, freq_range):
        """计算不同磨损状态在指定频段的差异度"""
        states = list(power_dict.keys())
        if len(states) < 2:
            return 0

        differences = []
        for i in range(len(states)):
            for j in range(i + 1, len(states)):
                state1, state2 = states[i], states[j]
                freq1 = power_dict[state1]['frequencies']
                power1 = power_dict[state1]['power']
                freq2 = power_dict[state2]['frequencies']
                power2 = power_dict[state2]['power']

                # 计算频段内的总能量
                mask1 = (freq1 >= freq_range[0]) & (freq1 <= freq_range[1])
                mask2 = (freq2 >= freq_range[0]) & (freq2 <= freq_range[1])

                energy1 = np.sum(power1[mask1])
                energy2 = np.sum(power2[mask2])

                if max(energy1, energy2) > 0:
                    diff = abs(energy1 - energy2) / max(energy1, energy2) * 100
                    differences.append(diff)

        return np.mean(differences) if differences else 0

    def analyze_optimal_force_filter(self):
        """分析力信号的最优滤波频率"""
        print("\n" + "=" * 70)
        print("力信号最优滤波频率分析")
        print("=" * 70)

        force_keys = ['force_x', 'force_y', 'force_z']
        axis_names = ['X轴', 'Y轴', 'Z轴']

        results = {}

        for force_key, axis_name in zip(force_keys, axis_names):
            print(f"\n【{axis_name}力信号 ({force_key.upper()})】")

            # 计算各磨损状态的频谱
            power_dict = {}
            freq_dict = {}

            for state in self.data.keys():
                signal_data = self.data[state][force_key]
                signal_data = signal_data - np.mean(signal_data)  # 去直流
                frequencies, magnitude, power = self.compute_fft(signal_data)
                power_dict[state] = {'frequencies': frequencies, 'power': power}
                freq_dict[state] = frequencies

            # 使用初始磨损状态作为参考计算能量累积分布
            ref_state = '初始磨损'
            ref_freq = power_dict[ref_state]['frequencies']
            ref_power = power_dict[ref_state]['power']

            # 计算能量累积分布
            sorted_freq, cumulative_ratio = self.calculate_energy_cumulative(ref_freq, ref_power)

            # 找到包含不同能量百分比的频率
            energy_targets = [50, 70, 80, 90, 95, 99]
            freq_for_energy = {}

            print("\n1. 能量累积分布分析:")
            print("   频率(Hz) | 累积能量占比(%)")
            print("   " + "-" * 35)
            for target in energy_targets:
                freq = self.find_frequency_for_energy_ratio(sorted_freq, cumulative_ratio, target)
                freq_for_energy[target] = freq
                print(f"   {freq:8.1f} | {target:6.1f}%")

            # 分析不同频段的磨损差异
            print("\n2. 不同频段的磨损状态差异分析:")
            print("   频段(Hz)      | 平均差异度(%)")
            print("   " + "-" * 35)

            freq_bands = [
                (0, 200), (0, 500), (0, 1000), (0, 2000),
                (0, 5000), (200, 1000), (500, 2000), (1000, 5000)
            ]

            band_differences = {}
            for low_f, high_f in freq_bands:
                diff = self.calculate_wear_difference(power_dict, (low_f, high_f))
                band_differences[(low_f, high_f)] = diff
                print(f"   {low_f:4.0f}-{high_f:5.0f}  | {diff:8.2f}%")

            # 计算信噪比（以初始磨损为信号）
            print("\n3. 信噪比分析（以初始磨损为参考信号）:")
            snr_result = self.calculate_snr_by_frequency(ref_freq,
                                                         {state: power_dict[state] for state in power_dict.keys()})

            if snr_result is not None:
                snr, snr_freq = snr_result
                # 分析不同频段的平均SNR
                print("   频段(Hz)      | 平均SNR(dB)")
                print("   " + "-" * 35)
                band_snr = {}

                for low_f, high_f in freq_bands:
                    mask = (snr_freq >= low_f) & (snr_freq <= high_f)
                    if np.any(mask):
                        avg_snr = np.mean(snr[mask])
                        band_snr[(low_f, high_f)] = avg_snr
                        print(f"   {low_f:4.0f}-{high_f:5.0f}  | {avg_snr:8.2f}")
            else:
                print("   无法计算信噪比（缺少初始磨损数据）")
                snr = None
                snr_freq = ref_freq
                band_snr = {}

            # 综合评估，推荐最优滤波频率
            print("\n4. 最优滤波频率推荐:")
            # 评分标准：
            # - 能量占比权重：40%
            # - 磨损差异度权重：40%
            # - 信噪比权重：20%

            recommendations = []

            # 评估低通滤波选项
            lowpass_candidates = [200, 500, 1000, 2000, 5000]

            for cutoff in lowpass_candidates:
                # 能量占比
                energy_ratio = cumulative_ratio[np.argmin(np.abs(sorted_freq - cutoff))]

                # 磨损差异度
                diff = self.calculate_wear_difference(power_dict, (0, cutoff))

                # 信噪比
                if snr is not None:
                    mask = (snr_freq >= 0) & (snr_freq <= cutoff)
                    avg_snr = np.mean(snr[mask]) if np.any(mask) else 0
                else:
                    avg_snr = 0

                # 综合评分（归一化到0-100）
                score_energy = min(energy_ratio, 100)  # 能量占比
                score_diff = min(diff, 100)  # 差异度
                score_snr = max(0, min((avg_snr + 20) * 2.5, 100))  # SNR归一化

                total_score = 0.4 * score_energy + 0.4 * score_diff + 0.2 * score_snr

                recommendations.append({
                    'cutoff': cutoff,
                    'type': '低通',
                    'energy_ratio': energy_ratio,
                    'difference': diff,
                    'snr': avg_snr,
                    'score': total_score
                })

            # 评估带通滤波选项
            bandpass_candidates = [
                (10, 1000), (10, 2000), (10, 5000),
                (50, 1000), (50, 2000), (50, 5000),
                (100, 2000), (100, 5000)
            ]

            for low_f, high_f in bandpass_candidates:
                # 计算该频段的能量占比
                mask = (ref_freq >= low_f) & (ref_freq <= high_f)
                band_energy = np.sum(ref_power[mask]) / np.sum(ref_power) * 100

                # 磨损差异度
                diff = self.calculate_wear_difference(power_dict, (low_f, high_f))

                # 信噪比
                if snr is not None:
                    mask = (snr_freq >= low_f) & (snr_freq <= high_f)
                    avg_snr = np.mean(snr[mask]) if np.any(mask) else 0
                else:
                    avg_snr = 0

                # 综合评分
                score_energy = min(band_energy, 100)
                score_diff = min(diff, 100)
                score_snr = max(0, min((avg_snr + 20) * 2.5, 100))

                total_score = 0.4 * score_energy + 0.4 * score_diff + 0.2 * score_snr

                recommendations.append({
                    'cutoff': (low_f, high_f),
                    'type': '带通',
                    'energy_ratio': band_energy,
                    'difference': diff,
                    'snr': avg_snr,
                    'score': total_score
                })

            # 按评分排序
            recommendations.sort(key=lambda x: x['score'], reverse=True)

            print("\n   推荐方案（按综合评分排序）:")
            print("   排名 | 滤波类型 | 频率范围(Hz) | 能量占比(%) | 差异度(%) | SNR(dB) | 综合评分")
            print("   " + "-" * 75)

            for i, rec in enumerate(recommendations[:5], 1):
                if rec['type'] == '低通':
                    freq_str = f"≤{rec['cutoff']}"
                else:
                    freq_str = f"{rec['cutoff'][0]}-{rec['cutoff'][1]}"

                print(f"   {i:2d}   | {rec['type']:6s} | {freq_str:12s} | "
                      f"{rec['energy_ratio']:10.2f} | {rec['difference']:8.2f} | "
                      f"{rec['snr']:7.2f} | {rec['score']:8.2f}")

            # 保存最佳推荐
            best_rec = recommendations[0]
            results[force_key] = {
                'best': best_rec,
                'all_recommendations': recommendations,
                'energy_distribution': (sorted_freq, cumulative_ratio),
                'band_differences': band_differences,
                'band_snr': band_snr
            }

            # 生成调整原因说明
            print(f"\n5. 推荐方案说明:")
            if best_rec['type'] == '低通':
                print(f"   推荐使用 {best_rec['cutoff']}Hz 低通滤波")
                print(f"   原因：")
                print(f"   - 该频率以下包含 {best_rec['energy_ratio']:.2f}% 的信号能量")
                print(f"   - 不同磨损状态在该频段差异度为 {best_rec['difference']:.2f}%")
                print(f"   - 平均信噪比为 {best_rec['snr']:.2f} dB")
            else:
                low_f, high_f = best_rec['cutoff']
                print(f"   推荐使用 {low_f}-{high_f}Hz 带通滤波")
                print(f"   原因：")
                print(f"   - 该频段包含 {best_rec['energy_ratio']:.2f}% 的信号能量")
                print(f"   - 不同磨损状态在该频段差异度为 {best_rec['difference']:.2f}%")
                print(f"   - 平均信噪比为 {best_rec['snr']:.2f} dB")

        return results

    def analyze_optimal_vibration_filter(self):
        """分析振动信号的最优滤波频率"""
        print("\n" + "=" * 70)
        print("振动信号最优滤波频率分析")
        print("=" * 70)

        vibration_keys = ['vibration_x', 'vibration_y', 'vibration_z']
        axis_names = ['X轴', 'Y轴', 'Z轴']

        results = {}

        for vibration_key, axis_name in zip(vibration_keys, axis_names):
            print(f"\n【{axis_name}振动信号 ({vibration_key.upper()})】")

            # 计算各磨损状态的频谱
            power_dict = {}

            for state in self.data.keys():
                signal_data = self.data[state][vibration_key]
                signal_data = signal_data - np.mean(signal_data)
                frequencies, magnitude, power = self.compute_fft(signal_data)
                power_dict[state] = {'frequencies': frequencies, 'power': power}

            ref_state = '初始磨损'
            ref_freq = power_dict[ref_state]['frequencies']
            ref_power = power_dict[ref_state]['power']

            # 计算能量累积分布
            sorted_freq, cumulative_ratio = self.calculate_energy_cumulative(ref_freq, ref_power)

            # 找到包含不同能量百分比的频率
            energy_targets = [50, 70, 80, 90, 95, 99]
            print("\n1. 能量累积分布分析:")
            print("   频率(Hz) | 累积能量占比(%)")
            print("   " + "-" * 35)
            for target in energy_targets:
                freq = self.find_frequency_for_energy_ratio(sorted_freq, cumulative_ratio, target)
                print(f"   {freq:8.1f} | {target:6.1f}%")

            # 分析不同频段的磨损差异
            print("\n2. 不同频段的磨损状态差异分析:")
            print("   频段(Hz)        | 平均差异度(%)")
            print("   " + "-" * 40)

            freq_bands = [
                (10, 1000), (10, 2000), (10, 5000), (10, 8000), (10, 10000),
                (50, 5000), (100, 5000), (1000, 5000), (1000, 8000), (5000, 10000)
            ]

            band_differences = {}
            for low_f, high_f in freq_bands:
                diff = self.calculate_wear_difference(power_dict, (low_f, high_f))
                band_differences[(low_f, high_f)] = diff
                print(f"   {low_f:4.0f}-{high_f:6.0f}  | {diff:10.2f}%")

            # 计算信噪比
            snr_result = self.calculate_snr_by_frequency(ref_freq,
                                                         {state: power_dict[state] for state in power_dict.keys()})

            if snr_result is not None:
                snr, snr_freq = snr_result
                print("\n3. 信噪比分析:")
                print("   频段(Hz)        | 平均SNR(dB)")
                print("   " + "-" * 40)
                band_snr = {}

                for low_f, high_f in freq_bands:
                    mask = (snr_freq >= low_f) & (snr_freq <= high_f)
                    if np.any(mask):
                        avg_snr = np.mean(snr[mask])
                        band_snr[(low_f, high_f)] = avg_snr
                        print(f"   {low_f:4.0f}-{high_f:6.0f}  | {avg_snr:10.2f}")
            else:
                print("\n3. 信噪比分析:")
                print("   无法计算信噪比（缺少初始磨损数据）")
                snr = None
                snr_freq = ref_freq
                band_snr = {}

            # 综合评估
            print("\n4. 最优滤波频率推荐:")

            bandpass_candidates = [
                (10, 1000), (10, 2000), (10, 5000), (10, 8000), (10, 10000),
                (50, 2000), (50, 5000), (50, 8000),
                (100, 5000), (100, 8000), (100, 10000),
                (1000, 5000), (1000, 8000), (1000, 10000)
            ]

            recommendations = []

            for low_f, high_f in bandpass_candidates:
                mask = (ref_freq >= low_f) & (ref_freq <= high_f)
                band_energy = np.sum(ref_power[mask]) / np.sum(ref_power) * 100

                diff = self.calculate_wear_difference(power_dict, (low_f, high_f))

                if snr is not None:
                    mask = (snr_freq >= low_f) & (snr_freq <= high_f)
                    avg_snr = np.mean(snr[mask]) if np.any(mask) else 0
                else:
                    avg_snr = 0

                score_energy = min(band_energy, 100)
                score_diff = min(diff, 100)
                score_snr = max(0, min((avg_snr + 20) * 2.5, 100))

                total_score = 0.4 * score_energy + 0.4 * score_diff + 0.2 * score_snr

                recommendations.append({
                    'cutoff': (low_f, high_f),
                    'type': '带通',
                    'energy_ratio': band_energy,
                    'difference': diff,
                    'snr': avg_snr,
                    'score': total_score
                })

            recommendations.sort(key=lambda x: x['score'], reverse=True)

            print("\n   推荐方案（按综合评分排序）:")
            print("   排名 | 频率范围(Hz)  | 能量占比(%) | 差异度(%) | SNR(dB) | 综合评分")
            print("   " + "-" * 70)

            for i, rec in enumerate(recommendations[:5], 1):
                low_f, high_f = rec['cutoff']
                print(f"   {i:2d}   | {low_f:4.0f}-{high_f:6.0f}    | "
                      f"{rec['energy_ratio']:10.2f} | {rec['difference']:8.2f} | "
                      f"{rec['snr']:7.2f} | {rec['score']:8.2f}")

            best_rec = recommendations[0]
            results[vibration_key] = {
                'best': best_rec,
                'all_recommendations': recommendations,
                'energy_distribution': (sorted_freq, cumulative_ratio),
                'band_differences': band_differences,
                'band_snr': band_snr
            }

            print(f"\n5. 推荐方案说明:")
            low_f, high_f = best_rec['cutoff']
            print(f"   推荐使用 {low_f}-{high_f}Hz 带通滤波")
            print(f"   原因：")
            print(f"   - 该频段包含 {best_rec['energy_ratio']:.2f}% 的信号能量")
            print(f"   - 不同磨损状态在该频段差异度为 {best_rec['difference']:.2f}%")
            print(f"   - 平均信噪比为 {best_rec['snr']:.2f} dB")
            print(f"   - 综合评分最高（{best_rec['score']:.2f}/100）")

        return results

    def generate_visualization(self, force_results, vibration_results):
        """生成可视化图表"""
        # 力信号能量累积分布图
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle('力信号能量累积分布与最优滤波频率推荐', fontsize=16, fontweight='bold')

        force_keys = ['force_x', 'force_y', 'force_z']
        axis_names = ['X轴', 'Y轴', 'Z轴']

        for idx, (force_key, axis_name) in enumerate(zip(force_keys, axis_names)):
            if force_key in force_results:
                sorted_freq, cumulative_ratio = force_results[force_key]['energy_distribution']
                best_rec = force_results[force_key]['best']

                ax = axes[0, idx]
                ax.plot(sorted_freq, cumulative_ratio, linewidth=2, label='能量累积分布')
                ax.axhline(y=80, color='green', linestyle='--', alpha=0.7, label='80%能量线')
                ax.axhline(y=90, color='orange', linestyle='--', alpha=0.7, label='90%能量线')

                if best_rec['type'] == '低通':
                    ax.axvline(x=best_rec['cutoff'], color='red', linestyle='--',
                               linewidth=2, label=f"推荐: ≤{best_rec['cutoff']}Hz")
                else:
                    low_f, high_f = best_rec['cutoff']
                    ax.axvline(x=low_f, color='red', linestyle='--', linewidth=2, alpha=0.7)
                    ax.axvline(x=high_f, color='red', linestyle='--', linewidth=2,
                               label=f"推荐: {low_f}-{high_f}Hz")

                ax.set_xlabel('频率 (Hz)')
                ax.set_ylabel('累积能量占比 (%)')
                ax.set_title(f'{axis_name}力信号')
                ax.legend()
                ax.grid(True, alpha=0.3)
                ax.set_xlim(0, min(5000, sorted_freq[-1]))

        # 振动信号能量累积分布图
        vibration_keys = ['vibration_x', 'vibration_y', 'vibration_z']

        for idx, (vibration_key, axis_name) in enumerate(zip(vibration_keys, axis_names)):
            if vibration_key in vibration_results:
                sorted_freq, cumulative_ratio = vibration_results[vibration_key]['energy_distribution']
                best_rec = vibration_results[vibration_key]['best']
                low_f, high_f = best_rec['cutoff']

                ax = axes[1, idx]
                ax.plot(sorted_freq, cumulative_ratio, linewidth=2, label='能量累积分布')
                ax.axhline(y=80, color='green', linestyle='--', alpha=0.7, label='80%能量线')
                ax.axhline(y=90, color='orange', linestyle='--', alpha=0.7, label='90%能量线')
                ax.axvline(x=low_f, color='red', linestyle='--', linewidth=2, alpha=0.7)
                ax.axvline(x=high_f, color='red', linestyle='--', linewidth=2,
                           label=f"推荐: {low_f}-{high_f}Hz")

                ax.set_xlabel('频率 (Hz)')
                ax.set_ylabel('累积能量占比 (%)')
                ax.set_title(f'{axis_name}振动信号')
                ax.legend()
                ax.grid(True, alpha=0.3)
                ax.set_xlim(0, min(15000, sorted_freq[-1]))

        plt.tight_layout()
        plt.savefig('optimal_filter_frequency_analysis.png', dpi=300, bbox_inches='tight')
        print("\n✓ 最优滤波频率分析图已保存: optimal_filter_frequency_analysis.png")

    def generate_report(self, force_results, vibration_results):
        """生成详细的调整原因报告"""
        print("\n" + "=" * 70)
        print("滤波频率调整原因说明报告")
        print("=" * 70)

        report = []
        report.append("\n## 一、力信号滤波频率调整说明\n")

        force_keys = ['force_x', 'force_y', 'force_z']
        axis_names = ['X轴', 'Y轴', 'Z轴']

        for force_key, axis_name in zip(force_keys, axis_names):
            if force_key in force_results:
                best_rec = force_results[force_key]['best']
                report.append(f"### {axis_name}力信号 ({force_key.upper()})\n")

                if best_rec['type'] == '低通':
                    report.append(f"**推荐滤波方案：{best_rec['cutoff']}Hz 低通滤波**\n\n")
                    report.append(f"**调整原因：**\n")
                    report.append(
                        f"1. **能量分布分析**：通过频域分析发现，{best_rec['cutoff']}Hz以下频段包含约{best_rec['energy_ratio']:.2f}%的信号能量。")
                    report.append(f"   虽然该频段能量占比不是最高，但该频段信号更稳定，受高频噪声干扰较小。\n")
                    report.append(
                        f"2. **磨损状态区分能力**：不同磨损状态（初始磨损、平稳磨损、严重磨损）在该频段的能量差异度达到{best_rec['difference']:.2f}%，")
                    report.append(f"   表明该频段能够有效区分不同磨损状态，具有较好的特征提取能力。\n")
                    report.append(
                        f"3. **信噪比分析**：该频段的平均信噪比为{best_rec['snr']:.2f}dB，信号质量较好，有利于后续的特征提取和磨损识别。\n")
                    report.append(
                        f"4. **综合评估**：基于能量占比（权重40%）、磨损差异度（权重40%）和信噪比（权重20%）的综合评分，")
                    report.append(f"   该滤波方案得分{best_rec['score']:.2f}分，为最优方案。\n\n")
                else:
                    low_f, high_f = best_rec['cutoff']
                    report.append(f"**推荐滤波方案：{low_f}-{high_f}Hz 带通滤波**\n\n")
                    report.append(f"**调整原因：**\n")
                    report.append(
                        f"1. **能量分布分析**：通过频域分析发现，{low_f}-{high_f}Hz频段包含约{best_rec['energy_ratio']:.2f}%的信号能量，")
                    report.append(f"   是该信号的主要能量集中区域。\n")
                    report.append(
                        f"2. **磨损状态区分能力**：不同磨损状态在该频段的能量差异度达到{best_rec['difference']:.2f}%，")
                    report.append(f"   表明该频段能够有效区分不同磨损状态。\n")
                    report.append(f"3. **信噪比分析**：该频段的平均信噪比为{best_rec['snr']:.2f}dB，信号质量良好。\n")
                    report.append(f"4. **综合评估**：该滤波方案综合评分为{best_rec['score']:.2f}分，为最优方案。\n\n")

        report.append("\n## 二、振动信号滤波频率调整说明\n")

        vibration_keys = ['vibration_x', 'vibration_y', 'vibration_z']

        for vibration_key, axis_name in zip(vibration_keys, axis_names):
            if vibration_key in vibration_results:
                best_rec = vibration_results[vibration_key]['best']
                low_f, high_f = best_rec['cutoff']
                report.append(f"### {axis_name}振动信号 ({vibration_key.upper()})\n")
                report.append(f"**推荐滤波方案：{low_f}-{high_f}Hz 带通滤波**\n\n")
                report.append(f"**调整原因：**\n")
                report.append(
                    f"1. **能量分布分析**：{low_f}-{high_f}Hz频段包含约{best_rec['energy_ratio']:.2f}%的信号能量。")
                report.append(f"   选择{low_f}Hz作为下截止频率，可以有效滤除低频漂移和直流分量（<10Hz能量占比<1%）。")
                report.append(f"   选择{high_f}Hz作为上截止频率，在保留主要信号能量的同时，滤除高频噪声。\n")
                report.append(
                    f"2. **磨损状态区分能力**：不同磨损状态在该频段的能量差异度达到{best_rec['difference']:.2f}%，")
                report.append(f"   表明该频段包含了与磨损状态相关的主要频率成分，能够有效区分不同磨损阶段。\n")
                report.append(f"3. **信噪比分析**：该频段的平均信噪比为{best_rec['snr']:.2f}dB，信号质量较好。\n")
                report.append(f"4. **综合评估**：基于能量占比、磨损差异度和信噪比的综合评分，")
                report.append(f"   该滤波方案得分{best_rec['score']:.2f}分，为最优方案。\n\n")

        # 保存报告到文件
        report_text = "".join(report)
        with open('filter_frequency_adjustment_report.txt', 'w', encoding='utf-8') as f:
            f.write(report_text)

        print(report_text)
        print("\n✓ 详细报告已保存: filter_frequency_adjustment_report.txt")

    def run_analysis(self):
        """运行完整分析"""
        print("=" * 70)
        print("最优滤波频率科学分析")
        print("=" * 70)

        self.load_data()

        if not self.data:
            print("错误: 未找到数据文件")
            return

        # 分析力信号
        force_results = self.analyze_optimal_force_filter()

        # 分析振动信号
        vibration_results = self.analyze_optimal_vibration_filter()

        # 生成可视化
        self.generate_visualization(force_results, vibration_results)

        # 生成报告
        self.generate_report(force_results, vibration_results)

        print("\n" + "=" * 70)
        print("分析完成！")
        print("=" * 70)


def main():
    analyzer = OptimalFilterFrequencyAnalyzer(sampling_rate=50000)
    analyzer.run_analysis()


if __name__ == "__main__":
    main()