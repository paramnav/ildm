set terminal postscript
set output 'toruswithoutnn2d.eps'

r1 = 2;
r2 = 0.5;

u(x,y) = (r1+r2*cos(y))*cos(x);
v(x,y) = (r1+r2*cos(y))*sin(x);
w(x,y) = r2*sin(y);

set zrange [-1:1]

plot "ildmwithoutnn.dat" using $2 :  $3   w l
