#!/usr/bin/env python3
"""Plot ESP-SDR captures into plots/."""
import glob, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CAP, OUT = os.path.join(HERE, "captures"), os.path.join(HERE, "plots")
os.makedirs(OUT, exist_ok=True)
WIFI = {1: 2412, 6: 2437, 11: 2462, 13: 2472}
NFFT = 512
FLIP = "--flip" in sys.argv


def spectra(iq, fs, nfft=NFFT):
    n = iq.shape[-1] // nfft * nfft
    x = iq[..., :n] - iq[..., :n].mean(-1, keepdims=True)
    x = x.reshape(-1, nfft) * np.hanning(nfft)
    S = np.abs(np.fft.fftshift(np.fft.fft(x), axes=1)) ** 2 / (np.hanning(nfft) ** 2).sum()
    if FLIP:
        S = S[:, ::-1]
    f = np.fft.fftshift(np.fft.fftfreq(nfft, 1 / fs))
    return f, S


def db(x):
    return 10 * np.log10(x + 1e-9)


def mark_channels(ax, lo, hi):
    for ch, fc in WIFI.items():
        if lo <= fc <= hi:
            ax.axvspan(fc - 10, fc + 10, color="tab:green", alpha=0.07)
            ax.axvline(fc, color="tab:green", lw=0.8, ls="--")
            ax.text(fc, 1.01, f"ch {ch}", transform=ax.get_xaxis_transform(), ha="center", fontsize=8, color="tab:green")


sw = sorted(glob.glob(os.path.join(CAP, "sweep_*.npz")))
if sw:
    d = np.load(max(sw, key=os.path.getmtime))
    fs = float(d["fs"])
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for fc, iq in zip(d["freqs"], d["iq"]):
        f, S = spectra(iq, fs)
        m = np.abs(f) <= 5.5e6
        fr = fc + f[m] / 1e6
        ax.plot(fr, db(S.max(0))[m], color="tab:red", lw=0.8, label="max hold" if fc == d["freqs"][0] else None)
        ax.plot(fr, db(S.mean(0))[m], color="tab:blue", lw=1, label="mean" if fc == d["freqs"][0] else None)
        ax.axvline(fc, color="0.85", lw=0.5)
    mark_channels(ax, 2380, 2500)
    ax.set(xlabel="Frequency (MHz)", ylabel="Power (dB, uncalibrated)",
           title=f"ESP32 ESP-SDR: 2.4 GHz band sweep ({len(d['freqs'])} tunings x {d['iq'].shape[1]} bursts, 40 MS/s, widest analog filter, hardware AGC)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "band_sweep.png"), dpi=150)
    print("band_sweep.png")

for fn in sorted(glob.glob(os.path.join(CAP, "cap_*.npz"))):
    d = np.load(fn)
    iq, fs, fc = d["iq"], float(d["fs"]), int(d["freq_mhz"])
    f, S = spectra(iq, fs)
    pw = (np.abs(iq) ** 2)
    k = int(np.argmax(np.percentile(pw, 90, axis=1)))
    x = iq[k]
    t = np.arange(len(x)) / fs * 1e6
    fig, ax = plt.subplots(3, 1, figsize=(10, 10))
    ax[0].plot(fc + f / 1e6, db(S.mean(0)), lw=1, label="mean")
    ax[0].plot(fc + f / 1e6, db(S.max(0)), lw=0.7, color="tab:red", label="max hold")
    mark_channels(ax[0], fc - fs / 2e6, fc + fs / 2e6)
    ax[0].set(xlabel="Frequency (MHz)", ylabel="dB (uncal.)", title=f"Tuned to {fc} MHz, {fs/1e6:.0f} MS/s, {iq.shape[0]} bursts of {iq.shape[1]} samples")
    ax[0].legend(); ax[0].grid(alpha=0.3)
    env = np.convolve(np.abs(x) ** 2, np.ones(20) / 20, "same")
    ax[1].plot(t, db(env), lw=0.6)
    ax[1].set(xlabel="Time (us)", ylabel="Power (dB)", title=f"Burst {k}: envelope, 0.5 us smoothing")
    ax[1].grid(alpha=0.3); ax[1].set_xlim(0, t[-1])
    xs = x if not FLIP else np.conj(x)
    ax[2].specgram(xs - xs.mean(), NFFT=64, Fs=fs / 1e6, Fc=fc, noverlap=32, cmap="viridis", scale="dB")
    ax[2].set(xlabel="Time (us)", ylabel="Frequency (MHz)", title=f"Burst {k}: spectrogram")
    fig.tight_layout()
    name = f"channel_{fc}MHz.png"
    fig.savefig(os.path.join(OUT, name), dpi=130)
    plt.close(fig)
    print(name)
