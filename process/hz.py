import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal
from scipy.fft import fft, fftfreq
import os

# 设置中文字体（用于图表显示）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class ToolWearFrequencyAnalyzer:
    """工具磨损频域分析器"""

    def __init__(self, sampling_rate=10000):
        """
        初始化分析器
        Args:
            sampling_rate: 采样频率 (Hz)，需要根据实际数据调整
        """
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

        # 自动检测采样频率（如果数据有时间戳）
        if len(self.data) > 0:
            first_state = list(self.data.keys())[0]
            data_length = len(self.data[first_state]['force_x'])
            print(f"\n数据长度: {data_length} 点")
            print(f"当前采样频率: {self.sampling_rate} Hz")
            print("提示: 如果采样频率不正确，请在初始化时修改 sampling_rate 参数")

    def compute_fft(self, signal_data, window='hann'):
        """
        计算信号的FFT频谱
        Args:
            signal_data: 信号数据
            window: 窗函数类型
        Returns:
            frequencies: 频率数组
            magnitude: 幅值谱
            power: 功率谱
        """
        # 应用窗函数减少频谱泄漏
        if window == 'hann':
            windowed = signal_data * np.hanning(len(signal_data))
        else:
            windowed = signal_data

        # 计算FFT
        fft_vals = fft(windowed)
        frequencies = fftfreq(len(windowed), 1 / self.sampling_rate)

        # 只取正频率部分
        positive_freq_idx = frequencies >= 0
        frequencies = frequencies[positive_freq_idx]
        fft_vals = fft_vals[positive_freq_idx]

        # 计算幅值和功率
        magnitude = np.abs(fft_vals)
        power = magnitude ** 2

        return frequencies, magnitude, power

    def analyze_force_signals(self):
        """分析力信号的频域特征"""
        print("\n" + "=" * 60)
        print("力信号频域分析")
        print("=" * 60)

        fig, axes = plt.subplots(3, 3, figsize=(18, 12))
        fig.suptitle('力信号频域分析对比 (Force Signal Frequency Domain Analysis)',
                     fontsize=16, fontweight='bold')

        axes_list = ['X轴', 'Y轴', 'Z轴']
        force_keys = ['force_x', 'force_y', 'force_z']

        # 存储各磨损状态的频谱数据
        force_spectra = {}

        for col_idx, (axis_name, force_key) in enumerate(zip(axes_list, force_keys)):
            # 时域信号
            ax_time = axes[0, col_idx]
            for state, data_dict in self.data.items():
                signal_data = data_dict[force_key]
                time = np.arange(len(signal_data)) / self.sampling_rate
                ax_time.plot(time[:1000], signal_data[:1000], label=state, alpha=0.7)
            ax_time.set_xlabel('时间 (s)')
            ax_time.set_ylabel('幅值')
            ax_time.set_title(f'{axis_name}力信号时域波形')
            ax_time.legend()
            ax_time.grid(True, alpha=0.3)

            # 频域分析
            ax_freq = axes[1, col_idx]
            ax_power = axes[2, col_idx]

            force_spectra[force_key] = {}

            for state, data_dict in self.data.items():
                signal_data = data_dict[force_key]
                # 去除直流分量
                signal_data = signal_data - np.mean(signal_data)

                frequencies, magnitude, power = self.compute_fft(signal_data)

                # 存储频谱数据
                force_spectra[force_key][state] = {
                    'frequencies': frequencies,
                    'magnitude': magnitude,
                    'power': power
                }

                # 绘制幅值谱（只显示到1000Hz，因为主要能量在低频）
                freq_mask = frequencies <= 1000
                ax_freq.plot(frequencies[freq_mask], magnitude[freq_mask],
                             label=state, linewidth=1.5, alpha=0.8)

                # 绘制功率谱
                ax_power.plot(frequencies[freq_mask], power[freq_mask],
                              label=state, linewidth=1.5, alpha=0.8)

            # 标记200Hz滤波频率
            ax_freq.axvline(x=200, color='red', linestyle='--',
                            linewidth=2, label='200Hz 低通滤波', alpha=0.7)
            ax_power.axvline(x=200, color='red', linestyle='--',
                             linewidth=2, label='200Hz 低通滤波', alpha=0.7)

            ax_freq.set_xlabel('频率 (Hz)')
            ax_freq.set_ylabel('幅值')
            ax_freq.set_title(f'{axis_name}力信号幅值谱')
            ax_freq.legend()
            ax_freq.grid(True, alpha=0.3)
            ax_freq.set_xlim(0, 1000)

            ax_power.set_xlabel('频率 (Hz)')
            ax_power.set_ylabel('功率')
            ax_power.set_title(f'{axis_name}力信号功率谱')
            ax_power.legend()
            ax_power.grid(True, alpha=0.3)
            ax_power.set_xlim(0, 1000)
            ax_power.set_yscale('log')

        plt.tight_layout()
        plt.savefig('force_signal_analysis.png', dpi=300, bbox_inches='tight')
        print("✓ 力信号分析图已保存: force_signal_analysis.png")

        # 分析200Hz滤波的合理性
        self._analyze_force_filter(force_spectra)

        return force_spectra

    def analyze_vibration_signals(self):
        """分析振动信号的频域特征"""
        print("\n" + "=" * 60)
        print("振动信号频域分析")
        print("=" * 60)

        fig, axes = plt.subplots(3, 3, figsize=(18, 12))
        fig.suptitle('振动信号频域分析对比 (Vibration Signal Frequency Domain Analysis)',
                     fontsize=16, fontweight='bold')

        axes_list = ['X轴', 'Y轴', 'Z轴']
        vibration_keys = ['vibration_x', 'vibration_y', 'vibration_z']

        # 存储各磨损状态的频谱数据
        vibration_spectra = {}

        for col_idx, (axis_name, vibration_key) in enumerate(zip(axes_list, vibration_keys)):
            # 时域信号
            ax_time = axes[0, col_idx]
            for state, data_dict in self.data.items():
                signal_data = data_dict[vibration_key]
                time = np.arange(len(signal_data)) / self.sampling_rate
                ax_time.plot(time[:1000], signal_data[:1000], label=state, alpha=0.7)
            ax_time.set_xlabel('时间 (s)')
            ax_time.set_ylabel('幅值')
            ax_time.set_title(f'{axis_name}振动信号时域波形')
            ax_time.legend()
            ax_time.grid(True, alpha=0.3)

            # 频域分析
            ax_freq = axes[1, col_idx]
            ax_power = axes[2, col_idx]

            vibration_spectra[vibration_key] = {}

            for state, data_dict in self.data.items():
                signal_data = data_dict[vibration_key]
                # 去除直流分量
                signal_data = signal_data - np.mean(signal_data)

                frequencies, magnitude, power = self.compute_fft(signal_data)

                # 存储频谱数据
                vibration_spectra[vibration_key][state] = {
                    'frequencies': frequencies,
                    'magnitude': magnitude,
                    'power': power
                }

                # 绘制幅值谱（显示到10000Hz）
                freq_mask = frequencies <= 10000
                ax_freq.plot(frequencies[freq_mask], magnitude[freq_mask],
                             label=state, linewidth=1.5, alpha=0.8)

                # 绘制功率谱
                ax_power.plot(frequencies[freq_mask], power[freq_mask],
                              label=state, linewidth=1.5, alpha=0.8)

            # 标记10-5000Hz带通滤波频率
            ax_freq.axvline(x=10, color='green', linestyle='--',
                            linewidth=2, label='10Hz 下截止', alpha=0.7)
            ax_freq.axvline(x=5000, color='red', linestyle='--',
                            linewidth=2, label='5000Hz 上截止', alpha=0.7)
            ax_power.axvline(x=10, color='green', linestyle='--',
                             linewidth=2, label='10Hz 下截止', alpha=0.7)
            ax_power.axvline(x=5000, color='red', linestyle='--',
                             linewidth=2, label='5000Hz 上截止', alpha=0.7)

            ax_freq.set_xlabel('频率 (Hz)')
            ax_freq.set_ylabel('幅值')
            ax_freq.set_title(f'{axis_name}振动信号幅值谱')
            ax_freq.legend()
            ax_freq.grid(True, alpha=0.3)
            ax_freq.set_xlim(0, 10000)

            ax_power.set_xlabel('频率 (Hz)')
            ax_power.set_ylabel('功率')
            ax_power.set_title(f'{axis_name}振动信号功率谱')
            ax_power.legend()
            ax_power.grid(True, alpha=0.3)
            ax_power.set_xlim(0, 10000)
            ax_power.set_yscale('log')

        plt.tight_layout()
        plt.savefig('vibration_signal_analysis.png', dpi=300, bbox_inches='tight')
        print("✓ 振动信号分析图已保存: vibration_signal_analysis.png")

        # 分析10-5000Hz滤波的合理性
        self._analyze_vibration_filter(vibration_spectra)

        return vibration_spectra

    def _analyze_force_filter(self, force_spectra):
        """分析力信号200Hz低通滤波的合理性"""
        print("\n" + "-" * 60)
        print("力信号200Hz低通滤波合理性分析")
        print("-" * 60)

        cutoff_freq = 200  # Hz

        for force_key in ['force_x', 'force_y', 'force_z']:
            print(f"\n{force_key.upper()}:")

            # 计算各磨损状态在不同频段的能量分布
            for state in self.data.keys():
                freq = force_spectra[force_key][state]['frequencies']
                power = force_spectra[force_key][state]['power']

                # 总能量
                total_energy = np.sum(power)

                # 200Hz以下的能量
                low_freq_mask = freq <= cutoff_freq
                low_freq_energy = np.sum(power[low_freq_mask])
                low_freq_ratio = (low_freq_energy / total_energy) * 100

                # 200Hz以上的能量
                high_freq_mask = freq > cutoff_freq
                high_freq_energy = np.sum(power[high_freq_mask])
                high_freq_ratio = (high_freq_energy / total_energy) * 100

                print(f"  {state}:")
                print(f"    ≤200Hz 能量占比: {low_freq_ratio:.2f}%")
                print(f"    >200Hz 能量占比: {high_freq_ratio:.2f}%")

            # 分析不同磨损状态在200Hz附近的差异
            print(f"\n  不同磨损状态在200Hz附近的频谱差异:")
            freq_range = [50, 100, 150, 200, 250, 300]
            for f in freq_range:
                differences = []
                states = list(self.data.keys())
                for i in range(len(states)):
                    for j in range(i + 1, len(states)):
                        state1, state2 = states[i], states[j]
                        freq1 = force_spectra[force_key][state1]['frequencies']
                        power1 = force_spectra[force_key][state1]['power']
                        freq2 = force_spectra[force_key][state2]['frequencies']
                        power2 = force_spectra[force_key][state2]['power']

                        idx1 = np.argmin(np.abs(freq1 - f))
                        idx2 = np.argmin(np.abs(freq2 - f))

                        diff = abs(power1[idx1] - power2[idx2]) / max(power1[idx1], power2[idx2]) * 100
                        differences.append(diff)

                avg_diff = np.mean(differences)
                print(f"    {f}Hz: 平均差异 {avg_diff:.2f}%")

    def _analyze_vibration_filter(self, vibration_spectra):
        """分析振动信号10-5000Hz带通滤波的合理性"""
        print("\n" + "-" * 60)
        print("振动信号10-5000Hz带通滤波合理性分析")
        print("-" * 60)

        low_cutoff = 10  # Hz
        high_cutoff = 5000  # Hz

        for vibration_key in ['vibration_x', 'vibration_y', 'vibration_z']:
            print(f"\n{vibration_key.upper()}:")

            # 计算各磨损状态在不同频段的能量分布
            for state in self.data.keys():
                freq = vibration_spectra[vibration_key][state]['frequencies']
                power = vibration_spectra[vibration_key][state]['power']

                # 总能量
                total_energy = np.sum(power)

                # 10-5000Hz的能量
                band_mask = (freq >= low_cutoff) & (freq <= high_cutoff)
                band_energy = np.sum(power[band_mask])
                band_ratio = (band_energy / total_energy) * 100

                # <10Hz的能量
                low_mask = freq < low_cutoff
                low_energy = np.sum(power[low_mask])
                low_ratio = (low_energy / total_energy) * 100

                # >5000Hz的能量
                high_mask = freq > high_cutoff
                high_energy = np.sum(power[high_mask])
                high_ratio = (high_energy / total_energy) * 100

                print(f"  {state}:")
                print(f"    10-5000Hz 能量占比: {band_ratio:.2f}%")
                print(f"    <10Hz 能量占比: {low_ratio:.2f}%")
                print(f"    >5000Hz 能量占比: {high_ratio:.2f}%")

            # 分析不同磨损状态在关键频段的差异
            print(f"\n  不同磨损状态在关键频段的频谱差异:")
            freq_ranges = [(10, 100), (100, 1000), (1000, 5000), (5000, 10000)]
            for low_f, high_f in freq_ranges:
                differences = []
                states = list(self.data.keys())
                for i in range(len(states)):
                    for j in range(i + 1, len(states)):
                        state1, state2 = states[i], states[j]
                        freq1 = vibration_spectra[vibration_key][state1]['frequencies']
                        power1 = vibration_spectra[vibration_key][state1]['power']
                        freq2 = vibration_spectra[vibration_key][state2]['frequencies']
                        power2 = vibration_spectra[vibration_key][state2]['power']

                        mask1 = (freq1 >= low_f) & (freq1 <= high_f)
                        mask2 = (freq2 >= low_f) & (freq2 <= high_f)

                        energy1 = np.sum(power1[mask1])
                        energy2 = np.sum(power2[mask2])

                        if max(energy1, energy2) > 0:
                            diff = abs(energy1 - energy2) / max(energy1, energy2) * 100
                            differences.append(diff)

                if differences:
                    avg_diff = np.mean(differences)
                    print(f"    {low_f}-{high_f}Hz: 平均差异 {avg_diff:.2f}%")

    def generate_comparison_report(self, force_spectra, vibration_spectra):
        """生成对比分析报告"""
        print("\n" + "=" * 60)
        print("滤波频率合理性总结报告")
        print("=" * 60)

        print("\n【力信号200Hz低通滤波分析】")
        print("合理性判断依据:")
        print("1. 200Hz以下应包含大部分信号能量（>80%为佳）")
        print("2. 不同磨损状态在200Hz以下应有明显差异")
        print("3. 200Hz以上主要为噪声，能量占比应较小")

        print("\n【振动信号10-5000Hz带通滤波分析】")
        print("合理性判断依据:")
        print("1. 10-5000Hz应包含大部分信号能量（>80%为佳）")
        print("2. 不同磨损状态在10-5000Hz范围内应有明显差异")
        print("3. <10Hz主要为低频漂移，>5000Hz主要为高频噪声")

        print("\n建议:")
        print("- 如果能量占比不理想，考虑调整滤波频率")
        print("- 如果不同磨损状态差异不明显，考虑使用其他特征提取方法")
        print("- 可以尝试不同的滤波频率组合，选择效果最好的参数")

    def run_analysis(self):
        """运行完整分析流程"""
        print("=" * 60)
        print("工具磨损信号频域分析")
        print("=" * 60)

        # 加载数据
        self.load_data()

        if not self.data:
            print("错误: 未找到数据文件，请检查文件路径")
            return

        # 分析力信号
        force_spectra = self.analyze_force_signals()

        # 分析振动信号
        vibration_spectra = self.analyze_vibration_signals()

        # 生成报告
        self.generate_comparison_report(force_spectra, vibration_spectra)

        print("\n" + "=" * 60)
        print("分析完成！")
        print("=" * 60)
        print("\n生成的文件:")
        print("  - force_signal_analysis.png: 力信号分析图")
        print("  - vibration_signal_analysis.png: 振动信号分析图")


def main():
    """主函数"""
    # 创建分析器实例
    # 注意: 请根据实际数据调整采样频率
    # 如果不知道采样频率，可以先使用默认值，然后根据时域波形的时间范围估算
    analyzer = ToolWearFrequencyAnalyzer(sampling_rate=50000)  # 默认10kHz，请根据实际情况修改

    # 运行分析
    analyzer.run_analysis()


if __name__ == "__main__":
    main()