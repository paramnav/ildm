import math
import numpy as np
import matplotlib.pyplot as plt
#from mpl_toolkits.mplot3d import Axes3D
from scipy.integrate import ode
from numpy import linalg as LA
from numpy.linalg import inv
import sys

# sudo python -m ensurepip --default-pip
# python -m pip install -U pip
# python -m pip install -U matplotlib
#------------------------------------------
# Global variables
#------------------------------------------
r1,r2 = 2.,0.5
w = [0.1,0.53]
#------------------------------------------

def testprojection(t):
    x,y,z = t[0],t[1],t[2]
    d = LA.norm([x,y])-r1
    return d*d+z*z - r2*r2

#------------------------------------------

def projection(u):
    x,y,z = u[0], u[1], u[2]
    norm = np.linalg.norm([x,y])
    if norm<1.e-6:
        sys.exit("x=y=0.")
    d = norm-r1 # = r1*(1./a-1.)
    e = np.linalg.norm([z,d])
    if e<1.e-6:
        sys.exit("centerline of torus, z=0.")
        return [x,y,r2]
    a = r1 /  norm
    mu = -1.+e/r2
    lambda1 = (1.+mu*a) / (1.+mu)
    f = r1*(lambda1/a-1.)
    lambda2 = math.sqrt(r2*r2-f*f)
    return [ lambda1*x , lambda1*y , lambda2*np.sign(z) ]

#------------------------------------------

def Psi(xi):
    d = r1+r2*math.cos(xi[1])
    x = d*math.cos(xi[0])
    y = d*math.sin(xi[0])
    z = r2*math.sin(xi[1])
    return [x,y,z]

#------------------------------------------

def InversePsi(t):
    d = testprojection(t)
    if abs(d)>1.e-6: print("Differenz in  Torus coordinates: ",d)
    e = [0,0]
    B = [ e,e,e,e,e ]
    xi1 = math.asin(t[2]/r2)
    a = t[1]/(r1+r2*math.cos(xi1))
    xi0 = math.asin(max(-1.,a)) 
    B[0] = [xi0,xi1]

    pis = np.sign(xi1)*math.pi
    xi11 = pis-xi1
    a = t[0]/(r1+r2*math.cos(xi11))
    a = min(1,max(-1.,a))
    xi0 = -math.acos(a)
    B[1] = [xi0,xi11]
    B[2] = [-xi0,xi11]

    a = t[0]/(r1+r2*math.cos(xi1))
    a = min(1,max(-1.,a))
    xi0 = math.acos(a)
    B[3] = [xi0,xi1]
    B[4] = [-xi0,xi1]
    
    for i in range (0,5):
        xi = B[i]
        d = np.subtract(Psi(xi),t)
        if (np.linalg.norm(d)<1.e-10): return xi
    print ("not found.....")
    sys.exit()
        
#------------------------------------------

def DerivativePsi(pr):
    xi = InversePsi(pr)
    A = np.zeros((3,2))
    s1,c1 = math.sin(xi[0]),math.cos(xi[0])
    s2,c2 = math.sin(xi[1]),math.cos(xi[1])
    a32 = r2*c2
    A[0] = [-(r1+a32)*s1 , - r2*s2*c1 ]
    A[1] = [ (r1+a32)*c1 , - r2*s2*s1 ]
    A[2] = [0.,a32]
    return A

#------------------------------------------

def MatrixInvM(pr):
    A = DerivativePsi(pr)
    At = A.transpose()
    M = np.dot(At,A)
    inv(M)
    return np.dot(M,At)

#------------------------------------------

def F(t,state):
    pr = projection(state)
    A = DerivativePsi(pr)
    gamma = 1.e2
    MatrixInvM(pr)
    return np.dot(A,w) + gamma*(pr-state)

#------------------------------------------

def FJac(t,state):
    a = [0,0,0]
    J = np.array([ a,a,a ])
    v = F(t,state)
    eps = 1.e-6
    for i in range (0, 2):
        dstate = state
        dstate[i] += eps
        dv = (F(t,dstate)-v)/eps
        #J[i] = dv
        for j in range (0,2):
            J[j,i] = dv[j]
    return J
        
#------------------------------------------

def timeintegration(y0):
#    r = ode(F, FJac).set_integrator('vode', method='bdf', with_jacobian=True)
    r = ode(F).set_integrator('vode', method='bdf')
    t0, t1, dt = 0., 1.e2, 1.e-2
    r.set_initial_value(y0, t0)
    file = open('ildm.dat','w')    
    fig = plt.figure()
#    ax = fig.add_subplot(111, projection='3d')
    while r.successful() and r.t < t1:
        yold = r.y
        r.integrate(r.t+dt)
        x, y, z = r.y
        #Axes3D.plot(r.t,x,y,z)
        file.write("%g %g %g %g\n" % (r.t,x,y,z))
        e = np.linalg.norm(r.y-yold)/r.t
        #print "t,|u'| = " , r.t,e
        if (e<1.e-3):
            dt = min(1.,2.*dt)
    return r.y
        
#------------------------------------------

#  initial condition off torus
y0 = [0.,-2.5,-50.]
#y0 = [2.,2.,-2.5]
#  initial condition on torus
#y0 = [-1.14184, -2.11621, 0.299801]

u = timeintegration(y0)
#plt.show()
print("Should be small: ",testprojection(u))

