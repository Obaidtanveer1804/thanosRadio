#!/usr/bin/env python3
"""Channel 6 idle vs loaded capture and comparison plot.

Usage: wifi_onoff.py [all|off|on|plot] [--port PORT] [--freq MHZ] [--reps N] [--gain IDX]
"""
import argparse, glob, os, sys, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from espsdr_capture import ESPSDR

CAP, PLOTS = os.path.join(HERE, "captures"), os.path.join(HERE, "plots")
FS = 40e6
NFFT = 256


def capture(port, freq, reps, gain, label):
    sdr = ESPSDR(port)
    sdr.tune(freq)
    sdr.cmd("BANDWIDTH 0")
    sdr.cmd("GAIN HARDWARE" if gain is None or gain < 0 else f"GAIN MANUAL {gain}")
    caps = np.stack([sdr.capture(16380, 1) for _ in range(reps)])
    sdr.cmd("RELEASE")
    sdr.s.close()
    os.makedirs(CAP, exist_ok=True)
    fn = os.path.join(CAP, f"onoff_{label}_{time.strftime('%Y%m%d-%H%M%S')}.npz")
    while os.path.exists(fn):
        time.sleep(1); fn = os.path.join(CAP, f"onoff_{label}_{time.strftime('%Y%m%d-%H%M%S')}.npz")
    np.savez_compressed(fn, iq=caps, freq_mhz=freq, fs=FS, gain=-1 if gain is None or gain < 0 else gain)
    print(f"{label.upper()}: saved {fn}")
    return fn


def db(x):
    return 10 * np.log10(x + 1e-9)


def spectra(x):
    n = x.shape[-1] // NFFT * NFFT
    seg = (x[..., :n] - x[..., :n].mean(-1, keepdims=True)).reshape(*x.shape[:-1], -1, NFFT)
    w = np.hanning(NFFT)
    return np.fft.fftshift(np.abs(np.fft.fft(seg * w)) ** 2, axes=-1) / (w ** 2).sum()


def env_db(x, k=10):
    p = np.abs(x - x.mean()) ** 2
    return db(np.convolve(p, np.ones(k) / k, "same"))


def find_packets(env, thr, min_us=2):
    on = np.r_[False, env > thr, False]
    d = np.diff(on.astype(int))
    out = []
    for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        if out and a - out[-1][1] < 40:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [(a, b) for a, b in out if b - a >= min_us * 1e-6 * FS]


def all_packets(iq):
    E = np.array([env_db(x) for x in iq])
    noise = np.percentile(E, 5) + 3
    pk = [(b, a, c, float(np.median(E[b][a:c]))) for b in range(len(iq)) for a, c in find_packets(E[b], noise + 8)]
    return E, noise, pk


def is_ofdm(x, start):
    seg = x[start + 40: start + 280]
    lag = int(0.8e-6 * FS)
    a, b = seg[lag:], seg[:-lag]
    return float(np.abs(np.vdot(b, a)) / (np.sqrt(np.vdot(a, a).real * np.vdot(b, b).real) + 1e-9))


def zoom_preamble(a, iq, E, pk, side):
    us = 1e6 / FS
    starts = [p for p in pk if p[1] > 40 and p[1] < iq.shape[1] - 30e-6 * FS]
    if not starts:
        a.text(.5, .5, "no packet start caught in this capture", ha="center", transform=a.transAxes); return
    starts.sort(key=lambda p: (p[3], p[2] - p[1]), reverse=True)
    b, s, e, lvl = next((p for p in starts[:15] if is_ofdm(iq[p[0]], p[1]) > 0.6), starts[0])
    x = iq[b]
    lo = max(s - 80, 0)
    a_sm = np.convolve(np.abs(x - x.mean()), np.ones(8) / 8, "same")
    s0 = lo + int(np.argmax(a_sm[lo:s + 80] > 0.3 * np.median(a_sm[s:e])))
    w0, w1 = max(s0 - int(3e-6 * FS), 0), min(s0 + int(26e-6 * FS), len(x))
    t = (np.arange(w0, w1) - s0) * us
    seg = x[w0:w1] - x.mean()
    sc = np.abs(seg).max() + 1e-9
    a.plot(t, seg.real / sc, lw=.6, color="tab:blue", label="I")
    a.plot(t, np.abs(seg) / sc, lw=.9, color="k", alpha=.6, label="|IQ|")
    r = is_ofdm(x, s0)
    if r > 0.6:
        for (u0, u1, txt, c) in [(0, 8, "L-STF", "tab:orange"),
                                 (8, 16, "L-LTF", "tab:green"),
                                 (16, 20, "L-SIG", "tab:purple"), (20, 26, "data", "tab:gray")]:
            a.axvspan(u0, u1, color=c, alpha=.15)
            a.text((u0 + u1) / 2, 1.08, txt, ha="center", va="bottom", fontsize=8)
        verdict = f"OFDM preamble, 0.8 µs autocorrelation {r:.2f}"
    else:
        verdict = f"no OFDM preamble, 0.8 µs autocorrelation {r:.2f} (likely DSSS)"
    a.set(ylim=(-1.15, 1.5), xlim=(t[0], t[-1]), xlabel="Time from packet start (µs)",
          title=f"{side}: preamble, burst {b}\n{verdict}", ylabel="Relative amplitude")
    a.legend(loc="lower right", fontsize=8); a.grid(alpha=.3)


def zoom_exchange(a, iq, E, pk, side):
    us = 1e6 / FS
    best = None
    by_b = {}
    for p in pk:
        by_b.setdefault(p[0], []).append(p)
    for b, ps in by_b.items():
        for p, q in zip(ps, ps[1:]):
            gap = (q[1] - p[2]) * us
            if 8 < gap < 30 and 10 < (q[2] - q[1]) * us < 120 and q[2] < iq.shape[1] - 4:
                score = (abs(gap - 16) < 3, -(q[2] - q[1]))
                if best is None or score > best[0]:
                    best = (score, b, p, q, gap)
    if best:
        _, b, p, q, gap = best
        w0, w1 = max(p[2] - int(40e-6 * FS), 0), min(q[2] + int(30e-6 * FS), iq.shape[1])
        t = (np.arange(w0, w1) - p[2]) * us
        a.plot(t, E[b][w0:w1], lw=.6)
        top = E[b][w0:w1].max() + 3
        a.axvspan(0, gap, color="tab:orange", alpha=.25)
        a.text(t[0] + (p[2] - w0) * us / 2, p[3] + 6, "data", ha="center", fontsize=9)
        a.text(gap / 2, top, f"SIFS {gap:.0f} µs", ha="center", va="top", fontsize=8)
        qa, qb = (q[1] - p[2]) * us, (q[2] - p[2]) * us
        a.text((qa + qb) / 2, q[3] + 3, f"ACK {qb - qa:.0f} µs", ha="center", fontsize=8)
        a.set(title=f"{side}: data / SIFS / ACK, burst {b}",
              xlabel="Time from end of data frame (µs)", ylim=(None, top + 6))
    else:
        inside = [p for p in pk if p[1] > 0 and p[2] < iq.shape[1]] or pk
        if not inside:
            a.text(.5, .5, "no packets", ha="center", transform=a.transAxes); return
        b, s, e, lvl = max(inside, key=lambda p: p[3])
        w0, w1 = max(s - int(30e-6 * FS), 0), min(e + int(30e-6 * FS), iq.shape[1])
        t = (np.arange(w0, w1) - s) * us
        a.plot(t, E[b][w0:w1], lw=.6)
        a.axvspan(0, (e - s) * us, color="tab:orange", alpha=.15)
        a.set(title=f"{side}: single frame, {(e - s) * us:.0f} µs, burst {b}",
              xlabel="Time from packet start (µs)")
    a.set_ylabel("Power (dB)"); a.grid(alpha=.3)


def plot(off_fn, on_fn):
    data = {k: np.load(f) for k, f in (("off", off_fn), ("on", on_fn))}
    fc = int(data["on"]["freq_mhz"])
    f = fc + np.fft.fftshift(np.fft.fftfreq(NFFT, 1 / FS)) / 1e6
    fig, ax = plt.subplots(5, 2, figsize=(15, 19))
    for r in range(3):
        ax[r, 0].sharey(ax[r, 1])
    S = {k: spectra(d["iq"]) for k, d in data.items()}
    band = (np.abs(f - fc) < 9) & (np.abs(f - fc) > 0.5)
    ylim_env, clim = None, None
    allspec = db(np.concatenate([s.reshape(-1, NFFT) for s in S.values()]))
    clim = np.percentile(allspec, [5, 99.5])
    for col, k in enumerate(("off", "on")):
        iq, s = data[k]["iq"], S[k]
        title = "Idle" if k == "off" else "Loaded"
        a = ax[0, col]
        a.plot(f, db(s.reshape(-1, NFFT).max(0)), color="tab:red", lw=.7, label="max hold")
        a.plot(f, db(s.mean((0, 1))), color="tab:blue", lw=1, label="average")
        a.axvspan(fc - 10, fc + 10, color="tab:green", alpha=.08)
        a.set(title=f"{title}: spectrum at {fc} MHz", xlabel="Frequency (MHz)")
        a.grid(alpha=.3); a.legend(loc="upper right")
        e = s[..., band].sum(-1)
        E_, noise_, pk_ = all_packets(iq)
        npk = np.bincount([p[0] for p in pk_], minlength=len(iq))
        b = int(np.lexsort((e.max(1), npk))[-1])
        busy = (db(e) > np.median(db(e)) + 6).mean() * 100
        a = ax[1, col]
        p = np.abs(iq[b]) ** 2
        k_ = int(0.5e-6 * FS)
        env = db(np.convolve(p, np.ones(k_) / k_, "same"))
        t = np.arange(len(p)) / FS * 1e6
        a.plot(t, env, lw=.6)
        a.set(title=f"Burst {b}: {npk[b]} packets, occupancy {busy:.0f}%",
              xlabel="Time (µs)")
        a.grid(alpha=.3)
        a = ax[2, col]
        tt = np.arange(s.shape[1]) * NFFT / FS * 1e6
        a.pcolormesh(tt, f, db(s[b]).T, shading="auto", vmin=clim[0], vmax=clim[1], cmap="viridis")
        a.set(title=f"Spectrogram, burst {b}", xlabel="Time (µs)")
    for col, k in enumerate(("off", "on")):
        side = "OFF" if k == "off" else "ON"
        E, noise, pk = all_packets(data[k]["iq"])
        zoom_preamble(ax[3, col], data[k]["iq"], E, pk, side)
        zoom_exchange(ax[4, col], data[k]["iq"], E, pk, side)
    ax[0, 0].set_ylabel("Power (dB, uncal.)"); ax[1, 0].set_ylabel("Power (dB)"); ax[2, 0].set_ylabel("Frequency (MHz)")
    gain = int(data["on"]["gain"])
    fig.suptitle(f"Wi-Fi idle vs loaded, {time.strftime('%Y-%m-%d %H:%M:%S')}: ESP32 SDR on channel 6, {FS/1e6:.0f} MS/s, {len(data['off']['iq'])}/{len(data['on']['iq'])} bursts (OFF/ON), "
                 + ("hardware AGC" if gain < 0 else f"fixed gain {gain}"), fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    os.makedirs(PLOTS, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    out = os.path.join(PLOTS, f"wifi_off_vs_on_{stamp}.png")
    n = 2
    while os.path.exists(out):
        out = os.path.join(PLOTS, f"wifi_off_vs_on_{stamp}_{n}.png"); n += 1
    fig.savefig(out, dpi=110)
    print("plot:", out)
    for k in ("off", "on"):
        print(f"  {k}: average in-channel power {db(S[k][..., band].mean()):.1f} dB")
    return out


def latest(label):
    fs = sorted(glob.glob(os.path.join(CAP, f"onoff_{label}_*.npz")))
    if not fs:
        sys.exit(f"no {label} capture yet, run: wifi_onoff.py {label}")
    return fs[-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", nargs="?", default="all", choices=["all", "off", "on", "plot"])
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--freq", type=int, default=2437, help="centre frequency in MHz")
    ap.add_argument("--reps", type=int, default=60, help="bursts per capture")
    ap.add_argument("--gain", type=int, default=30,
                    help="manual gain index 0-81, -1 for hardware AGC")
    a = ap.parse_args()
    if a.step in ("all", "off"):
        print("Capturing idle channel")
        capture(a.port, a.freq, a.reps, a.gain, "off")
    if a.step == "all":
        input("Start traffic, then press Enter: ")
    if a.step in ("all", "on"):
        capture(a.port, a.freq, a.reps, a.gain, "on")
    if a.step in ("all", "plot", "on"):
        try:
            plot(latest("off"), latest("on"))
        except SystemExit as e:
            print(e)


if __name__ == "__main__":
    main()
