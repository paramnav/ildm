set terminal postscript
set output 'output.eps'
splot 'output.dat' using 2:3:4 w l