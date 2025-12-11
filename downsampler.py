import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

# Parameters
fs = 900  # Original sampling frequency (Hz)
t_duration = 0.2  # Signal duration (seconds)
M = 3  # Down-sampling factor

# Generate time array
t = np.arange(0, t_duration, 1/fs)

# Create input signal - LOW frequency signal that won't alias
f_low = 30  # 30 Hz - well below new Nyquist (150 Hz)
x_no_alias_signal = np.sin(2 * np.pi * f_low * t)

# Create input signal - HIGH frequency that WILL alias
f_high = 200  # 200 Hz - above new Nyquist (150 Hz), will cause aliasing
x_alias_signal = np.sin(2 * np.pi * f_high * t)

# Combined signal for demonstration
x = x_no_alias_signal + 0.7 * x_alias_signal

# CASE A: Down-sampling WITH ALIASING (no filtering)
x_down_aliased = x[::M]
t_down = t[::M]

# CASE B: Down-sampling WITHOUT ALIASING (with anti-aliasing filter)
# Design low-pass filter with cutoff at fs/(2*M)
nyquist_new = (fs / M) / 2
cutoff = nyquist_new * 0.9  # Cutoff at 90% of new Nyquist frequency
order = 8
b, a = signal.butter(order, cutoff / (fs/2), btype='low')

# Apply anti-aliasing filter before down-sampling
x_filtered = signal.filtfilt(b, a, x)
x_down_no_alias = x_filtered[::M]

# Compute frequency spectrums using FFT
# Original signal
X = np.fft.fft(x)
freqs = np.fft.fftfreq(len(x), 1/fs)

# Down-sampled with aliasing
X_down_aliased = np.fft.fft(x_down_aliased)
freqs_down = np.fft.fftfreq(len(x_down_aliased), 1/(fs/M))

# Down-sampled without aliasing
X_down_no_alias = np.fft.fft(x_down_no_alias)

# Create plots
fig = plt.figure(figsize=(16, 12))

# Row 1: Original Signal
ax1 = plt.subplot(3, 2, 1)
ax1.plot(t[:300], x[:300], 'b-', linewidth=1.5)
ax1.set_xlabel('Time (s)')
ax1.set_ylabel('Amplitude')
ax1.set_title('Original Input Signal (Time Domain)')
ax1.grid(True)

ax2 = plt.subplot(3, 2, 2)
ax2.plot(freqs[:len(freqs)//2], np.abs(X[:len(X)//2]), 'b-', linewidth=2)
ax2.axvline(x=nyquist_new, color='red', linestyle='--', linewidth=2, label=f'New Nyquist = {nyquist_new} Hz')
ax2.set_xlabel('Frequency (Hz)')
ax2.set_ylabel('Magnitude')
ax2.set_title('Original Signal - Frequency Spectrum')
ax2.legend()
ax2.grid(True)
ax2.set_xlim([0, 400])

# Row 2: Down-sampled WITH ALIASING
ax3 = plt.subplot(3, 2, 3)
ax3.plot(t_down[:100], x_down_aliased[:100], 'r-', linewidth=1.5, marker='o', markersize=4)
ax3.set_xlabel('Time (s)')
ax3.set_ylabel('Amplitude')
ax3.set_title(f'Case A: Down-sampled WITH Aliasing (M={M}) - Time Domain')
ax3.grid(True)

ax4 = plt.subplot(3, 2, 4)
ax4.plot(freqs_down[:len(freqs_down)//2], np.abs(X_down_aliased[:len(X_down_aliased)//2]), 'r-', linewidth=2)
ax4.axvline(x=nyquist_new, color='red', linestyle='--', linewidth=2, label=f'New Nyquist = {nyquist_new} Hz')
ax4.set_xlabel('Frequency (Hz)')
ax4.set_ylabel('Magnitude')
ax4.set_title(f'Case A: WITH Aliasing (M={M}) - Frequency Spectrum')
ax4.legend()
ax4.grid(True)

# Row 3: Down-sampled WITHOUT ALIASING
ax5 = plt.subplot(3, 2, 5)
ax5.plot(t_down[:100], x_down_no_alias[:100], 'g-', linewidth=1.5, marker='o', markersize=4)
ax5.set_xlabel('Time (s)')
ax5.set_ylabel('Amplitude')
ax5.set_title(f'Case B: Down-sampled WITHOUT Aliasing (M={M}) - Time Domain')
ax5.grid(True)

ax6 = plt.subplot(3, 2, 6)
ax6.plot(freqs_down[:len(freqs_down)//2], np.abs(X_down_no_alias[:len(X_down_no_alias)//2]), 'g-', linewidth=2)
ax6.axvline(x=nyquist_new, color='red', linestyle='--', linewidth=2, label=f'New Nyquist = {nyquist_new} Hz')
ax6.set_xlabel('Frequency (Hz)')
ax6.set_ylabel('Magnitude')
ax6.set_title(f'Case B: WITHOUT Aliasing (M={M}) - Frequency Spectrum')
ax6.legend()
ax6.grid(True)

plt.tight_layout()
plt.show()