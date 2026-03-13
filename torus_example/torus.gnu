set terminal postscript
set output 'toruswithoutnn.eps'

r1 = 2;
r2 = 0.5;

u(x,y) = (r1+r2*cos(y))*cos(x);
v(x,y) = (r1+r2*cos(y))*sin(x);
w(x,y) = r2*sin(y);

set zrange [-1:1]

splot "ildmwithoutnn.dat" using (u($2,$3)) :  (v($2,$3)): (w($2,$3))  w l
