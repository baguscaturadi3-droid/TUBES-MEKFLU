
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
