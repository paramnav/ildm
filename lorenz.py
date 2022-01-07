from scipy.integrate import ode

t0 = 0

#y0 = [1.0j, 2.0]
#def f(t, y, arg1):
#     return [1j*arg1*y[0] + y[1], -arg1*y[1]**2]
#def jac(t, y, arg1):
#    return [[1j*arg1, 1], [0, -arg1*2*y[1]]]
#r = ode(f, jac).set_integrator('zvode', method='bdf', with_jacobian=True)
#r.set_initial_value(y0, t0).set_f_params(2.0).set_jac_params(2.0)

# Lorenz system
y0 = [1.,1.,1.]
sigma = 10. 
rho = 28.
beta = 8./3.

def f(t, state):
     x, y, z = state
     return [   sigma*(y-x)   ,   rho*x-y-x*z   ,   x*y-beta*z ]
     
def jac(t, state):
    x, y, z = state
    return [ [-sigma,sigma,0.] , [rho-z,-1., -x]  ,   [y,x,-beta] ]

file = open('output.dat','w')
    
r = ode(f, jac).set_integrator('vode', method='bdf', with_jacobian=True)
r.set_initial_value(y0, t0)
t1 = 30
dt = 1.e-4
while r.successful() and r.t < t1:
    r.integrate(r.t+dt)
#    print r.t , r.y[0], r.y[1], r.y[2]
    x, y, z = r.y
    file.write("%g %g %g %g\n" % (r.t,x,y,z))

file.close()