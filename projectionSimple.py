#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Nov 28 15:56:39 2023

@author: sunms498
"""

"""
author: Prof. Malte Braack and Naveen Kumar Parameswaran

Please refer to the tex document for the mathematical formulations.

"""
import math
import numpy as np
from numpy import linalg as LA
from numpy.linalg import inv
import sys
import tensorflow as tf
from tensorflow import keras
from pathlib import Path
from os import path, makedirs, environ
model_path = Path("ILDM_models")

#model_name = "ildm_DerivativePsiSimple_64-128-64_epoch5000num_samples1e4_bs500" + ".h5"
#model_DerivativePsiSimple= keras.models.load_model(Path(Path(model_path) / model_name))
#------------------------------------------
# Global variables
#------------------------------------------
#r1,r2 = 2.,0.5
#w = [0.1,0.53]
a = 1
b = 1
#------------------------------------------

def testprojectionSimple(t):
    """
    a test to check if the projection works. the test passes if the function returns 0.

    Parameters
    ----------
    t : 3 dim numpy array for the projected point on the manifold
        't' is the projected point on the manifold, in this case a Simple. Or in other words, 
        t is the projection of a point u to the Simple manifold.

    Returns
    -------
    characteristic condition for the point to be on the Simple: numpy value, should be zero ideally
        equation(9) in the tex document.

    """
    x,y = t[0],t[1]
    d = LA.norm([x,y])
    return d*d

#------------------------------------------

def projectionSimple(u):
    """
    For a point v (outside or inside the Simple manifold), we get the projected point on the Simple,
    or the closest point on the Simple.
    
    Parameters
    ----------
    v : a point in R2: 2 dim numpy array
        v is the initial point, which could be outside the manifold 

    Returns
    -------
    t : projected point: 2 dim numpy array 
        Refer to equation (8) in the tex document.
    """
    x, y = u[0], u[1]
    norm = np.linalg.norm([x, y])  # sqrt(x² + y²)
    
    # if norm < 1.e-6:
    #     sys.exit("x=y=0.")

    mu = 1 / norm
    
    return [a*x*mu, b*y*mu]

#------------------------------------------

def PsiSimple(v):
    """
    the mapping from the R1 v space to the R2 Simple space. 

    Parameters
    ----------
    xi : the point on the R2 space : 2 dim numpy array
      For the case of a Simple, we have [0, 2*pi) vector field, which is repeated to map the whole of R2 space

    Returns
    -------
    manifold parameters: the mapping onto the R3 space
        refer equation (3) fir the mapping from the R2 space to R3 space.
    """

    
    x= a*np.cos(np.pi*v)
    y= b*np.cos(np.pi*v)
    return [x,y]

#------------------------------------------

def InversePsiSimple(u):
    """
    mapping from the R2 space to the R1 v space

    Parameters
    ----------
    t : the projected point in the Simple: 2 dim numpy array
        the projected point on the Simple.

    Returns
    -------
    None.

    """
    d = testprojectionSimple(u)
    #if abs(d)>1.e-6: print("Differenz in  Simple coordinates: ",d)

    v = math.asin(u[1]/a)*(1/np.pi) #or  math.asin(t[1]/b)*(1/np.pi)  #v = (1/np.pi) * np.arccos(u / a)
    #a = t[1]/(r1+r2*math.cos(xi1))
    #xi1 = math.asin(t[1]/b)*(1/np.pi) 
    #xi = np.array([xi0,xi1]) # B[0]
     
    return v
        
#------------------------------------------

def DerivativePsiVectorSimple(pr):
	#return np.dot(DerivativePsiSimple(pr),w)
    #return np.dot(model_DerivativePsiSimple(np.array(pr).reshape([1,3])).numpy().reshape([3,2]), w)
	return DerivativePsiSimple(pr)
#------------------------------------------

def DerivativePsiSimple(pr):
    v = InversePsiSimple(pr)
    A = np.array([-a * np.pi * np.sin(np.pi * v), b * np.pi * np.cos(np.pi * v)])
    return A
