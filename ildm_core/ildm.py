"""
Author: Malte Braack and Naveen Kumar Parameswaran

Code for defining a projection to a manifold. 
The manifold is normally in a higher dimensional space. And we use a neural network to learn the 
mapping from a low dimensional space to the higer dimensinal manifold. 

the attractor is the projhection on the low dimensional manifold


"""
import numpy as np
import matplotlib.pyplot as plt
#from mpl_toolkits.mplot3d import Axes3D
from scipy.integrate import ode
from numpy import linalg as LA
from numpy.linalg import inv

import math
import numpy as np
import matplotlib.pyplot as plt
#from mpl_toolkits.mplot3d import Axes3D
from scipy.integrate import ode
from numpy import linalg as LA
from numpy.linalg import inv

from torus_example.projectiontorus import DerivativePsiVectorTorus
from torus_example.projectiontorus import DerivativePsiTorus
from torus_example.projectiontorus import projectionTorus

#------------------------------------------
# External functions
#------------------------------------------

def DerivativePsiVector(pr):
    # input: point in projection space, dimension n
    # output: derivative of the map Psi times vector w, dimension N
    return DerivativePsiVectorTorus(pr)

def DerivativePsi(pr):
    # input: point in projection space, dimension n
    # output: derivative of the map Psi times w, dimension N
    return DerivativePsiTorus(pr)
    
def projection(u):
    # input: point with dimension N
    # output: projected point on the manifold with dimension N
    return projectionTorus(u)

#------------------------------------------

def testprojection(t):
    return LA.norm(t-projection(t))
#    return testprojectionTorus(t)
    
#------------------------------------------

def MatrixInvM(pr):
    A = DerivativePsi(pr)
    At = A.transpose()
    M = np.dot(At,A)
    inv(M)
    return np.dot(M,At)

#------------------------------------------

def F(t,state):                                     #state: state variables(mass fractions?)
    pr = projection(state)
    gamma = 1.e2
    MatrixInvM(pr)                                  # what are we doing with this?
    return DerivativePsiVector(pr) + gamma*(pr-state)

#------------------------------------------
# not needed
#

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

def writeoutput(file,e,r):
    x, y, z = r.y
    #Axes3D.plot(r.t,x,y,z)
    file.write("%g %g %g %g\n" % (r.t,x,y,z))
    #print "t,|u'| = " , r.t,e


#------------------------------------------

def timeintegration(y0):
#    r = ode(F, FJac).set_integrator('vode', method='bdf', with_jacobian=True)
    #y0 contains the intial conditions
    
    r = ode(F).set_integrator('vode', method='bdf') #set the integrator for the ode
    t0, t1, dt = 0., 1.e2, 1.e-2                    #set the start, stop and the time step
    r.set_initial_value(y0, t0)                     #set initial values for the ode integrator
    file = open('ildmwithoutnn.dat','w')                     
    # fig = plt.figure()
    # ax = fig.add_subplot(111, projection='3d')
    while r.successful() and r.t < t1:
        yold = r.y
        r.integrate(r.t+dt)
        e = np.linalg.norm(r.y-yold)/r.t            #e is the step 
        writeoutput(file,e,r)
        if (e<1.e-3):                               #if e is too small, then we take a smaller step size, but not too small
            dt = min(1.,2.*dt)
    return r.y
        
#------------------------------------------

#  initial condition off torus
y0 = [0.,-2.5,-50.]                                 #initial conditin and this would get attracted to the torus


#y0 = [2.,2.,-2.5]
#  initial condition on torus
#y0 = [-1.14184, -2.11621, 0.299801]

u = timeintegration(y0)
#plt.show()
print("Should be small: ",testprojection(u))

