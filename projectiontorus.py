import math
import numpy as np
from numpy import linalg as LA
from numpy.linalg import inv
import sys

#------------------------------------------
# Global variables
#------------------------------------------
r1,r2 = 2.,0.5
w = [0.1,0.53]
#------------------------------------------

def testprojectionTorus(t):
    x,y,z = t[0],t[1],t[2]
    d = LA.norm([x,y])-r1
    return d*d+z*z - r2*r2

#------------------------------------------

def projectionTorus(u):
    x,y,z = u[0], u[1], u[2]
    norm = np.linalg.norm([x,y])
    if norm<1.e-6:                                  #why should nt x and y be too close?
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

def PsiTorus(xi):
    d = r1+r2*math.cos(xi[1])
    x = d*math.cos(xi[0])
    y = d*math.sin(xi[0])
    z = r2*math.sin(xi[1])
    return [x,y,z]

#------------------------------------------

def InversePsiTorus(t):
    d = testprojectionTorus(t)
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
        d = np.subtract(PsiTorus(xi),t)
        if (np.linalg.norm(d)<1.e-10): return xi
    print ("not found.....")
    
        
#------------------------------------------

def DerivativePsiVectorTorus(pr):
	return np.dot(DerivativePsiTorus(pr),w)
	
#------------------------------------------

def DerivativePsiTorus(pr):
    xi = InversePsiTorus(pr)
    A = np.zeros((3,2))
    s1,c1 = math.sin(xi[0]),math.cos(xi[0])
    s2,c2 = math.sin(xi[1]),math.cos(xi[1])
    a32 = r2*c2
    A[0] = [-(r1+a32)*s1 , - r2*s2*c1 ]
    A[1] = [ (r1+a32)*c1 , - r2*s2*s1 ]
    A[2] = [0.,a32]
    return A
