#!/usr/bin/env python3
"""Simulasi pengosongan tangki (Torricelli) + sensor tekanan MPX5010DP.

Model : A dh/dt = -Cd a sqrt(2 g h)  (singular di h=0)
Ubah  : u = sqrt(h) -> du/dt = -Cd (a/A) sqrt(g/2) = -k  (linier)
Keluaran (folder ini): tangki.csv, ringkasan.csv, sensitivitas.csv, verifikasi.txt
Jalankan: python3 tangki_sim.py
"""
import csv

import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_ivp

G, RHO = 9.81, 997.0
D_TANGKI = 0.20                      # m (asumsi, ganti dengan tangki Anda)
A = np.pi * D_TANGKI**2 / 4
H0_REF, D_REF, CD_REF = 0.50, 0.010, 0.61
VS, V_OFF, SENS = 5.0, 0.2, 0.45     # MPX5010DP, Vref 5 V (cek datasheet NXP)
BIAS_PA = 250.0                      # +-2.5% x 10 kPa
SIGMA_V = 0.005                      # V, derau rms (ASUMSI)
SEED = 20261214


def luas_lubang(d):
    return np.pi * d**2 / 4


def laju_u(cd, d):
    return cd * (luas_lubang(d) / A) * np.sqrt(G / 2)


def t_kosong_analitik(h0, cd, d):
    return np.sqrt(h0) / laju_u(cd, d)


def h_analitik(t, h0, cd, d):
    u = np.sqrt(h0) - laju_u(cd, d) * np.asarray(t, dtype=float)
    return np.where(u > 0.0, u**2, 0.0)


def solve_u(h0, cd, d):
    """solve_ivp pada u dengan event terminal u=0."""
    k = laju_u(cd, d)

    def ev(t, y):
        return y[0]
    ev.terminal, ev.direction = True, -1
    sol = solve_ivp(lambda t, y: [-k], [0, 2 * t_kosong_analitik(h0, cd, d)], [np.sqrt(h0)],
                    events=ev, rtol=1e-10, atol=1e-12, dense_output=True)
    return sol, float(sol.t_events[0][0])


def h_numerik(sol, t):
    return np.maximum(sol.sol(np.minimum(t, sol.t[-1]))[0], 0.0) ** 2


def rk4(f, y0, t_end, n):
    dt, y, t = t_end / n, y0, 0.0
    for _ in range(n):
        k1 = f(t, y); k2 = f(t + dt / 2, y + dt / 2 * k1)
        k3 = f(t + dt / 2, y + dt / 2 * k2); k4 = f(t + dt, y + dt * k3)
        y += dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4); t += dt
    return y


def rk4_grid(h0, cd, d, t):
    """RK4 langsung pada dh/dt di atas grid t (h dijaga >= 0)."""
    a = luas_lubang(d)

    def f(h):
        return -cd * (a / A) * np.sqrt(2 * G * max(h, 0.0))
    h = np.empty_like(t); h[0] = h0
    for i in range(len(t) - 1):
        dt, y = t[i + 1] - t[i], h[i]
        k1 = f(y); k2 = f(y + dt / 2 * k1); k3 = f(y + dt / 2 * k2); k4 = f(y + dt * k3)
        h[i + 1] = max(y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4), 0.0)
    return h


def konvergensi(frac=0.8, h0=H0_REF, cd=CD_REF, d=D_REF):
    """Galat RK4 (dh/dt) pada t = frac * t_kosong untuk n = 10 * 2^k."""
    a, tk = luas_lubang(d), t_kosong_analitik(h0, cd, d)
    t_uji = frac * tk
    h_eks = float(h_analitik(t_uji, h0, cd, d))
    f = lambda t, h: -cd * (a / A) * np.sqrt(2 * G * max(h, 0.0))
    out, lalu = [], None
    for k in range(8):
        n = 10 * 2**k
        err = abs(rk4(f, h0, t_uji, n) - h_eks)
        out.append((n, t_uji / n, err, lalu / err if lalu and err > 0 else float("nan")))
        lalu = err
    return out


def sensor(h, bits, bias_pa, sigma_v, rng):
    h = np.asarray(h, dtype=float)
    v = V_OFF + SENS * (RHO * G * h + bias_pa) / 1000.0
    if sigma_v > 0:
        v = v + rng.normal(0.0, sigma_v, size=h.shape)
    lsb = VS / 2**bits
    kode = np.clip(np.round(v / lsb), 0, 2**bits - 1)
    return ((kode * lsb - V_OFF) / SENS * 1000.0) / (RHO * G)


def lsb_mm(bits):
    return VS / 2**bits / SENS * 1000.0 / (RHO * G) * 1000.0


def rms_mm(bits, bias, sigma, rng):
    tk = t_kosong_analitik(H0_REF, CD_REF, D_REF)
    h = h_analitik(np.arange(0, tk, 0.5), H0_REF, CD_REF, D_REF)
    return float(np.sqrt(np.mean(((sensor(h, bits, bias, sigma, rng) - h) * 1e3) ** 2)))


def tulis(nama, header, baris):
    with open(nama, "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(baris)


def main():
    rng = np.random.default_rng(SEED)
    V = []

    def lap(s=""):
        print(s); V.append(s)

    h0, cd, d = H0_REF, CD_REF, D_REF
    a, tk = luas_lubang(d), t_kosong_analitik(h0, cd, d)
    sol, tk_num = solve_u(h0, cd, d)

    # ---- tangki.csv : kasus acuan
    t = np.append(np.arange(0, tk, 1.0), tk)
    h_a, h_u, h_r = h_analitik(t, h0, cd, d), h_numerik(sol, t), rk4_grid(h0, cd, d, t)
    Q = cd * a * np.sqrt(2 * G * h_a)
    V_out = cumulative_trapezoid(Q, t, initial=0.0)
    tulis("tangki.csv", ["t_s", "h_analitik_m", "h_solve_ivp_u_m", "h_rk4_dh_m", "Q_m3_s",
                          "V_keluar_m3", "h_sensor_10b_m", "h_sensor_12b_m"],
          zip(t, h_a, h_u, h_r, Q, V_out, sensor(h_a, 10, 0, SIGMA_V, rng), sensor(h_a, 12, 0, SIGMA_V, rng)))

    # ---- sensitivitas.csv
    baris = []
    for dd in (5, 6, 8, 10, 12, 15, 20):
        baris.append(("d", dd, "mm", solve_u(h0, cd, dd / 1e3)[1], t_kosong_analitik(h0, cd, dd / 1e3), ""))
    for hh in (0.1, 0.2, 0.3, 0.5, 0.8):
        baris.append(("h0", hh, "m", solve_u(hh, cd, d)[1], t_kosong_analitik(hh, cd, d), ""))
    for c in (0.50, 0.55, 0.61, 0.80, 0.98):
        baris.append(("Cd", c, "-", solve_u(h0, c, d)[1], t_kosong_analitik(h0, c, d), ""))
    sk = {"adc_ideal": (0, 0), "adc_derau": (0, SIGMA_V), "adc_derau_bias": (BIAS_PA, SIGMA_V)}
    rms_derau = {}
    for nama, (bias, sig) in sk.items():
        for bits in range(6, 17):
            r = rms_mm(bits, bias, sig, rng)
            baris.append((nama, bits, "bit", tk, tk, r))
            if nama == "adc_derau":
                rms_derau[bits] = r
    tulis("sensitivitas.csv", ["parameter", "nilai", "satuan", "t_kosong_numerik_s", "t_kosong_analitik_s",
                               "rms_galat_level_mm"], baris)

    # ---- verifikasi.txt
    lap("=== VERIFIKASI MODEL TANGKI (Torricelli) ===")
    lap(f"Kasus acuan: h0={h0} m, d={d*1e3:.0f} mm, Cd={cd}, D tangki={D_TANGKI} m, a/A={a/A:.4f}")
    lap(f"t_kosong analitik = {tk:.4f} s | solve_ivp (u, event) = {tk_num:.4f} s | selisih = {abs(tk-tk_num):.2e} s")
    lap(f"max|h_solve_ivp - h_analitik| = {np.max(np.abs(h_u-h_a)):.2e} m")
    sd = np.polyfit(np.log10([x[1] for x in baris[:7]]), np.log10([x[3] for x in baris[:7]]), 1)[0]
    sh = np.polyfit(np.log10([x[1] for x in baris[7:12]]), np.log10([x[3] for x in baris[7:12]]), 1)[0]
    lap(f"Kemiringan log-log t_kosong vs d = {sd:.4f} (teori -2); vs h0 = {sh:.4f} (teori +0.5)")
    lap("\n-- Konvergensi RK4 pada dh/dt")
    rasio08 = None
    for frac in (0.5, 0.8, 0.95):
        lap(f"t = {frac} t_kosong")
        for n, dt, err, rs in konvergensi(frac):
            lap(f"   n={n:5d} dt={dt:9.5f} s galat={err:.3e} m rasio={rs:.2f}")
            if frac == 0.8:
                rasio08 = rs
    k_u = laju_u(cd, d)
    lap(f"RK4 pada u (1 langkah, 0.8 t_kosong): galat = "
        f"{abs(rk4(lambda t, u: -k_u, np.sqrt(h0), 0.8*tk, 1) - (np.sqrt(h0) - 0.8*tk*k_u)):.2e} (presisi mesin)")
    sel_v = float(np.max(np.abs(V_out - A * (h0 - h_a))))
    lap(f"\n-- Kekekalan volume: max|V_keluar(trapesium) - A(h0-h)| = {sel_v:.2e} m^3 (V_total {A*h0:.4e} m^3)")
    lap("   Catatan: Q linier terhadap t sehingga trapesium eksak; ini uji konsistensi kode, belum uji fisika.")
    bit_min = next(b for b in sorted(rms_derau) if rms_derau[b] < 0.01 * h0 * 1e3)
    lap(f"\n-- Sensor: 1 LSB 10 bit = {lsb_mm(10):.3f} mm, 12 bit = {lsb_mm(12):.3f} mm; bias maks = {BIAS_PA/(RHO*G)*1e3:.1f} mm")
    lap(f"   galat rms < 1% h0 ({0.01*h0*1e3:.1f} mm) dengan derau {SIGMA_V*1e3:.0f} mV: mulai ADC {bit_min} bit (bias terkalibrasi)")
    lap("   Bias 250 Pa tak terkalibrasi menyisakan galat sekitar 26 mm berapa pun resolusi ADC.")
    lap("Batas klaim: hasil numerik, belum divalidasi eksperimen; derau 5 mV adalah asumsi; Cd dianggap konstan.")
    open("verifikasi.txt", "w").write("\n".join(V) + "\n")

    # ---- ringkasan.csv
    tulis("ringkasan.csv", ["besaran", "nilai", "satuan"], [
        ("A_tangki", A, "m2"), ("a_lubang", a, "m2"), ("rasio_a_per_A", a / A, "-"),
        ("t_kosong_analitik", tk, "s"), ("t_kosong_solve_ivp", tk_num, "s"),
        ("kemiringan_tkosong_vs_d", sd, "-"), ("kemiringan_tkosong_vs_h0", sh, "-"),
        ("rasio_galat_RK4_0.8tk", rasio08, "-"), ("selisih_volume_maks", sel_v, "m3"),
        ("LSB_10bit", lsb_mm(10), "mm"), ("LSB_12bit", lsb_mm(12), "mm"),
        ("rms_galat_10bit_derau", rms_derau[10], "mm"), ("rms_galat_12bit_derau", rms_derau[12], "mm"),
        ("bit_minimum_galat_1persen", bit_min, "bit")])


if __name__ == "__main__":
    main()
