set terminal postscript eps enhanced color font 'Helvetica,20'
set output 'ildm.eps'

r1 = 2;
r2 = 0.5;

u(x,y) = (r1+r2*cos(y))*cos(x);
v(x,y) = (r1+r2*cos(y))*sin(x);
w(x,y) = r2*sin(y);

set size 1.5,1.5

#set xrange [-5:5]
#set yrange [-5:5]
set zrange [-1:1]

splot "torus.dat" using (u($2,$3)) :  (v($2,$3)): (w($2,$3))  w l t "manifold",\
         "ildm.dat" using 2 : 3 : 4 w lp lw 5 lt 3 t "u'=f(u)"