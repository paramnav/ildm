#!/usr/bin/env python3
# -*- coding: utf-8 -*-


"""
Author: Malte Braack and Naveen Kumar Parameswaran

Code for defining a projection to a manifold. 
The manifold is normally in a higher dimensional space. And we use a neural network to learn the 
mapping from a low dimensional space to the higer dimensinal manifold. 

the attractor is the projhection on the low dimensional manifold


"""
import math
import numpy as np
import matplotlib.pyplot as plt
#from mpl_toolkits.mplot3d import Axes3D
from scipy.integrate import ode
from numpy import linalg as LA
from numpy.linalg import inv
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from ildm_core.projectionSimple import DerivativePsiVectorSimple
from ildm_core.projectionSimple import DerivativePsiSimple
from ildm_core.projectionSimple import projectionSimple
from ildm_core.projectionSimple import InversePsiSimple


#------------------------------------------
# External functions
#------------------------------------------

def DerivativePsiVector(pr):
    # input: point in projection space, dimension n
    # output: derivative of the map Psi times vector w, dimension N
    return DerivativePsiVectorSimple(pr)

def DerivativePsi(pr):
    # input: point in projection space, dimension n
    # output: derivative of the map Psi times w, dimension N
    return DerivativePsiSimple(pr)
    
def projection(u):
    # input: point with dimension N
    # output: projected point on the manifold with dimension N
    return projectionSimple(u)

#------------------------------------------

def testprojection(t):
    return LA.norm(t-projection(t))
#    return testprojectionTorus(t)
    
#------------------------------------------

def MatrixInvM(pr):
    A = DerivativePsi(pr)
    At = A.transpose()
    M = np.dot(At,A)
    #print(M)
    #inv(M)
    return np.dot(M,At)

#------------------------------------------

def M(pr):
    A = DerivativePsi(pr)
    At = A.transpose()
    M = np.dot(At,A)

    return M

#------------------------------------------

def g(pr):
    v = InversePsiSimple(pr)
    return v * (v - 0.5) * (1 - v)

#------------------------------------------

def F(t,state):                                     #state: state variables(mass fractions?)
    pr = projection(state)
    gamma = 1.e2
    
    return DerivativePsiVector(pr)*M(pr)*g(pr) + gamma*(pr-state)

#------------------------------------------
# not needed
#

# def FJac(t,state):
#     a = [0,0]
#     J = np.array([ a,a ])
#     v = F(t,state)
#     eps = 1.e-6
#     for i in range (0, 2):
#         dstate = state
#         dstate[i] += eps
#         dv = (F(t,dstate)-v)/eps
#         #J[i] = dv
#         for j in range (0,2):
#             J[j,i] = dv[j]
#     return J
        
#------------------------------------------

def writeoutput(file,e,r):
    x, y = r.y
    #Axes3D.plot(r.t,x,y,z)
    file.write("%g %g %g\n" % (r.t,x,y))
    #print "t,|u'| = " , r.t,e
    

#------------------------------------------


def plot_output(file_path):
    """
    Reads the output file and plots the data.

    Parameters:
    - file_path: str, path to the output file

    Returns:
    - None
    """
    with open(file_path, 'r') as file:
        data = file.readlines()

    t_values, x_values, y_values = [0], [xy0[0]], [xy0[1]]
    
    for line in data:
        #print(line)
        t, x, y = map(float, line.split())
        t_values.append(t)
        x_values.append(x)
        y_values.append(y)

    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.plot(x_values, y_values, label='x')
    ax.scatter([x_values[0]], [y_values[0]], color='red', marker='*', label='Initial Point')

    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.legend()
    plt.show()    

    # Plotting the data
    # fig = plt.figure()
    # ax = fig.add_subplot(111)
    # ax.plot(t_values, x_values, label='x')
    # ax.plot(t_values, y_values, label='y')
    # ax.set_xlabel('Time')
    # ax.set_ylabel('Values')
    # ax.scatter([t_values[0]], [x_values[0]], color='red', marker='*', label='Initial Point')
    # ax.scatter([t_values[0]], [y_values[0]], color='red', marker='*', label='Initial Point')

    # ax.legend()
    # plt.show()
    # plt.savefig("plotILDM.png")

#------------------------------------------

def timeintegration(y0):
#    r = ode(F, FJac).set_integrator('vode', method='bdf', with_jacobian=True)
    #y0 contains the intial conditions
    
    r = ode(F).set_integrator('vode', method='bdf') #set the integrator for the ode
    t0, t1, dt = 0., 1.e2, 1.e-2                    #set the start, stop and the time step
    r.set_initial_value(y0, t0)                     #set initial values for the ode integrator
    file = open('/home/sunms498/work/ildm/ildmwithoutnn.dat','w')                     
    # fig = plt.figure()
    # ax = fig.add_subplot(111, projection='3d')
    
   
    
    while r.successful() and r.t < t1:
        yold = r.y
        r.integrate(r.t+dt)
        e = np.linalg.norm(r.y-yold)/r.t            #e is the step 
        writeoutput(file,e,r)
        if (e<1.e-3):                               #if e is too small, then we take a smaller step size, but not too small
            dt = min(1.,2.*dt)
    #plot_output('/home/sunms498/work/ildm/ildmwithoutnn.dat')
    return r.y
    
        
#------------------------------------------

#  initial condition off the semicircle
xy0 = [-0.75, 1.8]                                 #initial conditin and this would get attracted to the torus


#y0 = [2.,2.,-2.5]
#  initial condition on torus
#y0 = [-1.14184, -2.11621, 0.299801]

u = timeintegration(xy0)
#plt.show()
print("Should be small: ",testprojection(u))

plot_output('/home/sunms498/work/ildm/ildmwithoutnn.dat')