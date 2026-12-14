#!/usr/bin/env python3
"""GUI interaktif: pengosongan tangki (Torricelli) + sensor tekanan MPX5010DP.

Hanya butuh numpy dan matplotlib.  Jalankan di VS Code:  python gui_tangki.py
Model sama dengan simulasi_tangki.py: u = sqrt(h), du/dt = -k, h(t) = (sqrt(h0) - k t)^2.
"""
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.widgets import Button, RadioButtons, Slider

G, RHO = 9.81, 997.0
VS, V_OFF, SENS = 5.0, 0.2, 0.45          # Vref (V), offset (V), sensitivitas (V/kPa)
N_SAMPEL = 300                            # jumlah pembacaan sensor selama pengosongan


# ------------------------------------------------------------------- model
def model(D_cm, d_mm, h0, cd):
    A = np.pi * (D_cm / 100) ** 2 / 4
    a = np.pi * (d_mm / 1000) ** 2 / 4
    k = cd * (a / A) * np.sqrt(G / 2)
    return dict(A=A, a=a, k=k, tk=np.sqrt(h0) / k, ratio=a / A, h0=h0)


def h_analitik(m, t):
    u = np.sqrt(m["h0"]) - m["k"] * np.asarray(t, dtype=float)
    return np.where(u > 0, u**2, 0.0)


def sensor(h, bits, bias_pa, sigma_mv, rng):
    v = V_OFF + SENS * (RHO * G * h + bias_pa) / 1000 + rng.normal(0, sigma_mv / 1000)
    lsb = VS / 2**bits
    kode = int(np.clip(np.round(v / lsb), 0, 2**bits - 1))
    return kode, kode * lsb, ((kode * lsb - V_OFF) / SENS * 1000) / (RHO * G)


# --------------------------------------------------------------------- GUI
class App:
    def __init__(self):
        self.rng = np.random.default_rng()
        self.bits, self.playing, self.t, self.last = 10, False, 0.0, time.perf_counter()
        self.fig = plt.figure(figsize=(13, 7.5))
        self.fig.suptitle("Simulasi pengosongan tangki (Torricelli) dan sensor MPX5010DP")
        self._widgets()
        self._axes()
        self.timer = self.fig.canvas.new_timer(interval=40)
        self.timer.add_callback(self.tick)
        self.timer.start()
        self.reset()

    # --- kontrol
    def _widgets(self):
        spec = [("D tangki (cm)", 10, 40, 20, 1), ("d lubang (mm)", 3, 30, 10, 0.5),
                ("h0 (m)", 0.1, 1.0, 0.5, 0.05), ("Cd", 0.4, 1.0, 0.61, 0.01),
                ("bias (Pa)", -250, 250, 0, 10), ("derau (mV)", 0, 20, 5, 0.5),
                ("kecepatan (x)", 1, 50, 5, 1)]
        self.sl = []
        for i, (lab, lo, hi, v0, st) in enumerate(spec):
            ax = self.fig.add_axes([0.12, 0.88 - i * 0.05, 0.20, 0.03])
            s = Slider(ax, lab, lo, hi, valinit=v0, valstep=st)
            s.label.set_fontsize(9)
            s.on_changed(lambda _v: self.reset())
            self.sl.append(s)
        ax_r = self.fig.add_axes([0.05, 0.30, 0.10, 0.15])
        ax_r.set_title("ADC (bit)", fontsize=9)
        self.radio = RadioButtons(ax_r, ["8", "10", "12", "16"], active=1)
        self.radio.on_clicked(self._set_bits)
        self.b_play = Button(self.fig.add_axes([0.18, 0.42, 0.12, 0.05]), "Mulai")
        self.b_play.on_clicked(self._toggle)
        self.b_reset = Button(self.fig.add_axes([0.18, 0.35, 0.12, 0.05]), "Reset")
        self.b_reset.on_clicked(lambda _e: self.reset())
        self.info = self.fig.text(0.03, 0.04, "", family="monospace", fontsize=9, va="bottom")

    def _axes(self):
        self.ax_t = self.fig.add_axes([0.44, 0.10, 0.16, 0.80])
        ax = self.ax_t
        ax.set_xlim(0, 10), ax.set_ylim(-1.8, 10.8), ax.set_xticks([])
        ax.set_yticks([0, 5, 10]), ax.set_yticklabels(["0", "0,5 m", "1,0 m"])
        ax.plot([2, 2, 6, 6], [10.5, 0, 0, 10.5], "k", lw=3)
        ax.text(4, -1.0, "sensor tekanan", ha="center", fontsize=8)
        ax.add_patch(Rectangle((3.6, -0.55), 0.8, 0.4, color="k"))
        self.water = Rectangle((2, 0), 4, 5, color="#4a90d9")
        ax.add_patch(self.water)
        (self.jet,) = ax.plot([], [], color="#4a90d9")
        (self.read_ln,) = ax.plot([1.7, 6.3], [0, 0], "--", color="tab:red", lw=1.5)

        self.ax_h = self.fig.add_axes([0.68, 0.55, 0.29, 0.35])
        self.ax_h.set_ylabel("h (m)"), self.ax_h.grid(alpha=.3)
        (self.l_ana,) = self.ax_h.plot([], [], color="tab:blue", lw=2, label="analitik")
        (self.l_sen,) = self.ax_h.plot([], [], ".", color="tab:red", ms=3, label="sensor")
        self.v_h = self.ax_h.axvline(0, color="gray", ls=":")
        self.ax_h.legend(loc="upper right", fontsize=8)

        self.ax_e = self.fig.add_axes([0.68, 0.10, 0.29, 0.30])
        self.ax_e.set_xlabel("t (s)"), self.ax_e.set_ylabel("galat level (mm)")
        self.ax_e.grid(alpha=.3)
        (self.l_err,) = self.ax_e.plot([], [], ".", color="tab:red", ms=3)
        self.v_e = self.ax_e.axvline(0, color="gray", ls=":")

    # --- aksi
    def _set_bits(self, label):
        self.bits = int(label)
        self.reset()

    def _toggle(self, _e=None):
        if self.t >= self.m["tk"]:
            self.reset()
        self.playing = not self.playing
        self.last = time.perf_counter()
        self.b_play.label.set_text("Jeda" if self.playing else "Mulai")
        self.fig.canvas.draw_idle()

    def reset(self):
        v = [s.val for s in self.sl]
        self.D, self.d, self.h0, self.cd, self.bias, self.noise, self.speed = v
        self.m = model(self.D, self.d, self.h0, self.cd)
        self.t, self.playing, self.rows, self.next_s = 0.0, False, [], 0.0
        self.b_play.label.set_text("Mulai")
        tk = self.m["tk"]
        tt = np.linspace(0, tk, 200)
        self.l_ana.set_data(tt, h_analitik(self.m, tt))
        marg = abs(self.bias) / (RHO * G) + 0.03
        self.ax_h.set_xlim(0, tk), self.ax_h.set_ylim(-marg, self.h0 * 1.05 + marg)
        lsb_mm = VS / 2**self.bits / SENS * 1000 / (RHO * G) * 1000
        sig_mm = self.noise / 1000 / SENS * 1000 / (RHO * G) * 1000
        em = max(3.0, 1.2 * (abs(self.bias) / (RHO * G) * 1000 + 4 * sig_mm + lsb_mm))
        self.ax_e.set_xlim(0, tk), self.ax_e.set_ylim(-em, em)
        self._sample()
        self.redraw()

    def _sample(self):
        while self.next_s <= self.t + 1e-9:
            h = float(h_analitik(self.m, self.next_s))
            kode, v, hm = sensor(h, self.bits, self.bias, self.noise, self.rng)
            self.rows.append((self.next_s, h, hm, v, kode))
            self.next_s += self.m["tk"] / N_SAMPEL

    def tick(self):
        if not self.playing:
            return
        now = time.perf_counter()
        self.t = min(self.m["tk"], self.t + (now - self.last) * self.speed)
        self.last = now
        self._sample()
        if self.t >= self.m["tk"]:
            self.playing = False
            self.b_play.label.set_text("Ulangi")
        self.redraw()

    def redraw(self):
        r = np.array([x[:3] for x in self.rows])
        ts, hs, hm = r[:, 0], r[:, 1], r[:, 2]
        _, _, hmr, v, kode = self.rows[-1]
        h_now = float(h_analitik(self.m, self.t))
        self.water.set_height(h_now * 10)
        self.read_ln.set_ydata([hmr * 10] * 2)
        if h_now > 0:
            vx = 0.5 + 4 * np.sqrt(h_now)
            tau = np.linspace(0, 1, 40)
            x, y = 6 + vx * tau, 0.15 - 14 * tau**2
            ok = (y > -1.6) & (x < 9.9)
            self.jet.set_data(x[ok], y[ok])
            self.jet.set_linewidth(max(1.5, self.d / 5))
        else:
            self.jet.set_data([], [])
        self.l_sen.set_data(ts, hm)
        self.l_err.set_data(ts, (hm - hs) * 1000)
        self.v_h.set_xdata([self.t] * 2), self.v_e.set_xdata([self.t] * 2)
        lsb_mm = VS / 2**self.bits / SENS * 1000 / (RHO * G) * 1000
        warn = []
        if self.m["ratio"] > 0.01:
            warn.append("a/A > 0,01: asumsi kuasi-tunak melemah")
        if RHO * G * self.h0 + self.bias > 10000:
            warn.append("tekanan > 10 kPa (di luar rentang sensor)")
        self.info.set_text(
            f"t        = {self.t:7.1f} s  (t_kosong {self.m['tk']:.1f} s)\n"
            f"h benar  = {h_now*1000:7.1f} mm\n"
            f"h terbaca= {hmr*1000:7.1f} mm  (galat {(hmr-self.rows[-1][1])*1000:+.1f} mm)\n"
            f"Vout ADC = {v:7.3f} V   kode = {kode}\n"
            f"1 LSB    = {lsb_mm:7.3f} mm   a/A = {self.m['ratio']:.4f}\n"
            + ("\n".join(warn) if warn else ""))
        self.fig.canvas.draw_idle()


def main():
    app = App()          # simpan referensi agar widget tidak dibuang
    plt.show()
    return app


if __name__ == "__main__":
    main()
