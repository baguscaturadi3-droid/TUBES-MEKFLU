#!/usr/bin/env python3
"""Ekspor data dan buat grafik1-4 (*.png) dengan Gnuplot.

Jalankan setelah tangki_sim.py:  python3 export_gnuplot.py
Jika Gnuplot tidak terpasang, skrip memakai matplotlib sebagai cadangan
(nama berkas sama) dan mencetak peringatan.
"""
import csv
import shutil
import subprocess

import numpy as np

import tangki_sim as ts

LD, LH, LC = (8, 10, 15), (0.3, 0.5, 0.8), (0.55, 0.61, 0.80)


def baca_sens():
    with open("sensitivitas.csv") as f:
        return list(csv.DictReader(f))


def tulis_data():
    # grafik1: tiga panel, tiap kurva satu blok (dua baris kosong antar blok)
    with open("grafik1.dat", "w") as f:
        kasus = [(ts.H0_REF, ts.CD_REF, x / 1e3) for x in LD] + \
                [(x, ts.CD_REF, ts.D_REF) for x in LH] + [(ts.H0_REF, x, ts.D_REF) for x in LC]
        for h0, cd, d in kasus:
            tk = ts.t_kosong_analitik(h0, cd, d)
            t = np.append(np.arange(0, tk, 1.0), tk)
            f.write(f"# h0={h0} cd={cd} d={d}\n")
            for ti, hi in zip(t, ts.h_analitik(t, h0, cd, d)):
                f.write(f"{ti} {hi}\n")
            f.write("\n\n")
    S = baca_sens()
    with open("grafik2.dat", "w") as f:
        f.write("# d_mm t_analitik t_numerik\n")
        for r in S:
            if r["parameter"] == "d":
                f.write(f"{r['nilai']} {r['t_kosong_analitik_s']} {r['t_kosong_numerik_s']}\n")
    with open("grafik3.dat", "w") as f:
        f.write("# bit ideal derau derau_bias (rms mm)\n")
        for b in range(6, 17):
            v = {r["parameter"]: r["rms_galat_level_mm"] for r in S if r["parameter"].startswith("adc") and int(float(r["nilai"])) == b}
            f.write(f"{b} {v['adc_ideal']} {v['adc_derau']} {v['adc_derau_bias']}\n")
    with open("grafik4.dat", "w") as f:
        f.write("# dt galat (t=0.5, 0.8, 0.95 t_kosong; tiga blok)\n")
        for frac in (0.5, 0.8, 0.95):
            for n, dt, err, _ in ts.konvergensi(frac):
                f.write(f"{dt} {max(err, 1e-17)}\n")
            f.write("\n\n")


GP = r"""
set grid
set key top right
set terminal pngcairo size 1500,480 font 'Sans,11'
LD="8 10 15"; LH="0.3 0.5 0.8"; LC="0.55 0.61 0.80"
set output 'grafik1_h_vs_t.png'
set multiplot layout 1,3
set xlabel 't (s)'; set ylabel 'h (m)'
set title 'Variasi diameter lubang'
plot for [i=0:2] 'grafik1.dat' index i using 1:2 with lines lw 2 title sprintf('d = %s mm', word(LD,i+1))
set title 'Variasi tinggi awal'
plot for [i=0:2] 'grafik1.dat' index i+3 using 1:2 with lines lw 2 title sprintf('h_0 = %s m', word(LH,i+1))
set title 'Variasi koefisien debit'
plot for [i=0:2] 'grafik1.dat' index i+6 using 1:2 with lines lw 2 title sprintf('C_d = %s', word(LC,i+1))
unset multiplot
set terminal pngcairo size 800,600 font 'Sans,11'
set output 'grafik2_tkosong_vs_d.png'
set logscale xy; set title 'Waktu kosong vs diameter lubang'
set xlabel 'd (mm)'; set ylabel 't_{kosong} (s)'
f(x)=a+b*x
set fit quiet; set fit logfile '/dev/null'
fit f(x) 'grafik2.dat' using (log10($1)):(log10($3)) via a,b
plot 'grafik2.dat' using 1:2 with lines lw 2 dt 2 title 'analitik', 'grafik2.dat' using 1:3 with points pt 7 ps 1.5 title 'numerik', \
     10**f(log10(x)) with lines title sprintf('kemiringan = %.3f', b)
unset logscale
set output 'grafik3_galat_vs_bit.png'
set logscale y; set title 'Galat level rms vs resolusi ADC'
set xlabel 'ADC (bit)'; set ylabel 'galat rms (mm)'
plot 'grafik3.dat' using 1:2 with linespoints lw 2 title 'kuantisasi', 'grafik3.dat' using 1:3 with linespoints lw 2 title '+ derau 5 mV', \
     'grafik3.dat' using 1:4 with linespoints lw 2 title '+ bias 250 Pa', 5.0 with lines dt 2 lc 'black' title '1% dari h_0'
unset logscale
set output 'grafik4_konvergensi_rk4.png'
set logscale xy; set title 'Konvergensi RK4 pada dh/dt'
set xlabel 'dt (s)'; set ylabel 'galat |h_{num} - h_{eksak}| (m)'
plot for [i=0:2] 'grafik4.dat' index i using 1:2 with linespoints lw 2 title word("0.5 0.8 0.95",i+1).' t_{kosong}', \
     x**4*1e-8 with lines dt 2 lc 'black' title 'acuan orde 4'
"""


def pakai_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    def blok(nama):
        out, cur = [], []
        for baris in open(nama):
            if baris.startswith("#"): continue
            if baris.strip():
                cur.append([float(x) for x in baris.split()])
            elif cur:
                out.append(np.array(cur)); cur = []
        return out + ([np.array(cur)] if cur else [])
    b1 = blok("grafik1.dat")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8))
    for k, (jud, lab) in enumerate([("Variasi diameter lubang", [f"d = {x} mm" for x in LD]),
                                    ("Variasi tinggi awal", [f"h0 = {x} m" for x in LH]),
                                    ("Variasi koefisien debit", [f"Cd = {x}" for x in LC])]):
        for i in range(3):
            ax[k].plot(b1[3*k+i][:, 0], b1[3*k+i][:, 1], lw=2, label=lab[i])
        ax[k].set(title=jud, xlabel="t (s)", ylabel="h (m)"); ax[k].grid(alpha=.3); ax[k].legend()
    fig.tight_layout(); fig.savefig("grafik1_h_vs_t.png", dpi=110); plt.close(fig)
    d = np.loadtxt("grafik2.dat"); sl = np.polyfit(np.log10(d[:, 0]), np.log10(d[:, 2]), 1)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.loglog(d[:, 0], d[:, 1], "--", lw=2, label="analitik"); ax.loglog(d[:, 0], d[:, 2], "o", label="numerik")
    ax.loglog(d[:, 0], 10**np.polyval(sl, np.log10(d[:, 0])), lw=1, label=f"kemiringan = {sl[0]:.3f}")
    ax.set(title="Waktu kosong vs diameter lubang", xlabel="d (mm)", ylabel="t_kosong (s)"); ax.grid(alpha=.3, which="both"); ax.legend()
    fig.savefig("grafik2_tkosong_vs_d.png", dpi=110); plt.close(fig)
    s = np.loadtxt("grafik3.dat")
    fig, ax = plt.subplots(figsize=(8, 6))
    for c, l in zip((1, 2, 3), ("kuantisasi", "+ derau 5 mV", "+ bias 250 Pa")):
        ax.semilogy(s[:, 0], s[:, c], "o-", lw=2, label=l)
    ax.axhline(5.0, ls="--", color="k", label="1% dari h0")
    ax.set(title="Galat level rms vs resolusi ADC", xlabel="ADC (bit)", ylabel="galat rms (mm)"); ax.grid(alpha=.3, which="both"); ax.legend()
    fig.savefig("grafik3_galat_vs_bit.png", dpi=110); plt.close(fig)
    b4 = blok("grafik4.dat")
    fig, ax = plt.subplots(figsize=(8, 6))
    for arr, l in zip(b4, ("0,5", "0,8", "0,95")):
        ax.loglog(arr[:, 0], arr[:, 1], "o-", lw=2, label=f"{l} t_kosong")
    x = np.logspace(-1, 1.3, 20); ax.loglog(x, 1e-8 * x**4, "k--", label="acuan orde 4")
    ax.set(title="Konvergensi RK4 pada dh/dt", xlabel="dt (s)", ylabel="galat (m)"); ax.grid(alpha=.3, which="both"); ax.legend()
    fig.savefig("grafik4_konvergensi_rk4.png", dpi=110); plt.close(fig)


def main():
    tulis_data()
    open("grafik.gp", "w").write(GP)
    if shutil.which("gnuplot"):
        subprocess.run(["gnuplot", "grafik.gp"], check=True)
        print("Grafik dibuat dengan Gnuplot.")
    else:
        pakai_matplotlib()
        print("PERINGATAN: Gnuplot tidak ditemukan; grafik dibuat dengan matplotlib (cadangan).")


if __name__ == "__main__":
    main()
