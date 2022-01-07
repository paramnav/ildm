from scipy.integrate import ode

#------------------------------------------
# Global variables
#------------------------------------------
r1,r2 = 2.,0.5
w = [0.1,0.53]
#------------------------------------------

def myw(t, state):  return w
     
def jac(t, state): return [ [0.,0.] , [0.,0.]  ]

#------------------------------------------

def torus():
    file = open('torus.dat','w')   
    r = ode(myw, jac).set_integrator('vode', method='bdf', with_jacobian=True)
    y0 = [0.,0.]
    t0, t1 = 0., 1.e4
    r.set_initial_value(y0, t0)
    dt = 1.e-1
    while r.successful() and r.t < t1:
        r.integrate(r.t+dt)
        x, y = r.y
        file.write("%g %g %g\n" % (r.t,x,y))
    file.close()
    
#------------------------------------------

torus()
#u = [-1,-2,3]
#u = [-1.14184, -2.11621, 0.299801]
#t = projection(u)
#print ("Torus 1 = ", t)
#d = testprojection(t)
#print("Differenz ",d)
#xi = toruscoordinates(t)
#print("xi= ",xi)

#t = projection(t)
#print ("Torus 2 = ", t)
#d = testprojection(t)
#print("Differenz ",d)
