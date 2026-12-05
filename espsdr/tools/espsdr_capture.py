#!/usr/bin/env python3
"""Minimal ESP-SDR client (UART, burst CAP16) for an original ESP32.

Protocol: https://github.com/ESPARGOS/esp-sdr/blob/main/docs/protocol.md
Usage:
  python espsdr_capture.py info
  python espsdr_capture.py sweep [--start 2400 --stop 2490 --step 10]
  python espsdr_capture.py cap --freq 2437 [--n 16380 --rate 1]
"""
import argparse, json, os, time, zlib, random
import numpy as np
import serial

RATES = {0: 80e6, 1: 40e6, 2: 20e6, 3: 10e6, 4: 8e6, 5: 4e6, 6: 16e6}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "captures")


class ESPSDR:
    def __init__(self, port, baud=2_000_000):
        self.port, self.baud, self.freq, self.errors = port, baud, None, 0
        self.s = serial.Serial(port, baud, timeout=3, exclusive=True)
        self.s.dtr = False
        self.s.rts = False
        time.sleep(1.5)
        self.s.reset_input_buffer()
        self.sync()

    def sync(self):
        nonce = str(random.randint(100000, 999999))
        self.s.write(f"SYNC {nonce}\n".encode())
        t0 = time.time()
        buf = b""
        while time.time() - t0 < 5:
            buf += self.s.read(self.s.in_waiting or 1)
            if f"SYNC {nonce}".encode() in buf:
                self.s.readline() if not buf.endswith(b"\n") else None
                return
        raise RuntimeError(f"no SYNC echo, got {buf[-200:]!r}")

    def cmd(self, line):
        self.s.write((line + "\n").encode())
        r = self.s.readline().decode(errors="replace").strip()
        if r.startswith("ERR"):
            raise RuntimeError(f"{line}: {r}")
        return r

    def reopen(self):
        try: self.s.close()
        except Exception: pass
        for _ in range(30):
            try:
                self.s = serial.Serial(self.port, self.baud, timeout=3, exclusive=True)
                break
            except Exception:
                time.sleep(1)
        self.s.dtr = False; self.s.rts = False
        time.sleep(1.5); self.s.reset_input_buffer(); self.sync()
        if self.freq: self.cmd(f"FREQ {self.freq}")

    def tune(self, f):
        self.freq = f
        return self.cmd(f"FREQ {f}")

    def capture(self, n, rate, tries=5):
        for t in range(tries):
            try:
                return self._capture(n, rate)
            except Exception as e:
                print("  capture error:", e, "-> reconnecting"); self.errors += 1
                self.reopen()
        raise RuntimeError("capture failed repeatedly")

    def _capture(self, n, rate):
        r = self.cmd(f"CAP16 {n} {rate}")
        parts = r.split()
        assert parts[0] == "DATA", r
        ns, crc = int(parts[1]), int(parts[2], 16)
        raw = self.s.read(ns * 2)
        if len(raw) != ns * 2:
            raise RuntimeError(f"short read {len(raw)}/{ns*2}")
        if zlib.crc32(raw) & 0xFFFFFFFF != crc:
            raise RuntimeError("CRC mismatch")
        a = np.frombuffer(raw, dtype=np.int8).astype(np.float32)
        return a[0::2] - 1j * a[1::2]


def psd(iq, nfft=1024):
    iq = iq - iq.mean()
    w = np.hanning(nfft)
    segs = len(iq) // nfft
    p = np.zeros(nfft)
    for k in range(segs):
        p += np.abs(np.fft.fft(iq[k * nfft:(k + 1) * nfft] * w)) ** 2
    p /= max(segs, 1) * (w ** 2).sum()
    return np.fft.fftshift(10 * np.log10(p + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["info", "cap", "sweep"])
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=2_000_000)
    ap.add_argument("--freq", type=int, default=2437)
    ap.add_argument("--n", type=int, default=16380)
    ap.add_argument("--rate", type=int, default=1)
    ap.add_argument("--start", type=int, default=2400)
    ap.add_argument("--stop", type=int, default=2490)
    ap.add_argument("--step", type=int, default=10)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--bw", type=int, default=None, help="analog bandwidth MHz, 0 = widest")
    ap.add_argument("--gain", type=int, default=None, help="manual gain index (default hardware AGC)")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    sdr = ESPSDR(a.port, a.baud)
    for c in ["INFO", "CAPS", "VERSION?", "TRANSPORT?", "LIMITS?", "GAIN?"]:
        try:
            print(c, "->", sdr.cmd(c))
        except Exception as e:
            print(c, "->", e)
    if a.mode == "info":
        return
    if a.bw is not None:
        print("BANDWIDTH", a.bw, "->", sdr.cmd(f"BANDWIDTH {a.bw}"))
    if a.gain is not None:
        print("GAIN", a.gain, "->", sdr.cmd(f"GAIN MANUAL {a.gain}"))
    fs = RATES[a.rate]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    if a.mode == "cap":
        print(sdr.tune(a.freq))
        caps = [sdr.capture(a.n, a.rate) for _ in range(a.reps)]
        iq = np.stack(caps)
        fn = os.path.join(OUT, f"cap_{a.freq}MHz_{int(fs/1e6)}Msps_{stamp}.npz")
        np.savez_compressed(fn, iq=iq, freq_mhz=a.freq, fs=fs)
        print("saved", fn, iq.shape, "peak |I|,|Q|:", np.abs(iq.real).max(), np.abs(iq.imag).max())
    else:
        res = {}
        for f in range(a.start, a.stop + 1, a.step):
            print(sdr.tune(f))
            res[f] = np.stack([sdr.capture(a.n, a.rate) for _ in range(a.reps)])
            print(f, "MHz captured", res[f].shape)
        fn = os.path.join(OUT, f"sweep_{a.start}-{a.stop}_{stamp}.npz")
        np.savez_compressed(fn, fs=fs, freqs=np.array(list(res)), iq=np.stack(list(res.values())))
        print("saved", fn)
    print("reconnects:", sdr.errors)
    sdr.cmd("RELEASE")


if __name__ == "__main__":
    main()
