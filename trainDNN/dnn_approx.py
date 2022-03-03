#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jan 11 16:23:50 2022

@author: Naveen

Aproximation of torus by a DNN

Dependencies:
    tensorflowV2 

"""
import numpy as np
#from matplotlib import pyplot as plt
import tensorflow as tf
from tensorflow import keras
import pandas as pd
import matplotlib as mpl
#from mpl_toolkits.mplot3d import Axes3D
#import numpy as np
import matplotlib.pyplot as plt


physical_devices = tf.config.list_physical_devices('GPU') 
#tf.config.experimental.set_memory_growth(physical_devices[0], True) # solves some GPU memory issues 
np.random.seed(42)
tf.random.set_seed(42)

print(physical_devices)

r1,r2 = 2.,0.5
w = [0.1,0.53]
def Psi(xi):
    d = r1+r2*np.cos(xi[1])
    x = d*np.cos(xi[0])
    y = d*np.sin(xi[0])
    z = r2*np.sin(xi[1])
    return [x,y,z]



nx=100000 #number of discretisations

#x=np.linspace(0,2*np.pi,nx) #greater the range, more is the validation loss. 
#x=np.array([x,x])
x=np.random.uniform(0,0.99999,[2,nx])*2*np.pi
# train_data=np.meshgrid(x,x)
y=np.array(Psi(x))
x=x.T
y=y.T





early_stopping_cb = keras.callbacks.EarlyStopping(monitor = "loss", patience = 200, restore_best_weights = True)
lr_scheduler = keras.callbacks.ReduceLROnPlateau(monitor = "loss", factor = 0.8, patience = 50, min_lr = 0.000001)
do_rate = 0.4
    
model = keras.models.Sequential()
model.add(keras.layers.Dense(64, activation = "sigmoid", kernel_initializer = "he_normal"))
#model.add(keras.layers.BatchNormalization())
#model.add(keras.layers.Dropout(do_rate))
model.add(keras.layers.Dense(128, activation = "sigmoid", kernel_initializer = "he_normal"))
#model.add(keras.layers.BatchNormalization())

# model.add(keras.layers.Dense(16, activation = "relu", kernel_initializer = "he_normal"))
# model.add(keras.layers.BatchNormalization())

model.add(keras.layers.Dense(64, activation = "sigmoid", kernel_initializer = "he_normal"))
#model.add(keras.layers.BatchNormalization())
# model.add(keras.layers.Dropout(do_rate))
# model.add(keras.layers.Dense(4, activation = "sigmoid", kernel_initializer = "he_normal"))
#model.add(keras.layers.BatchNormalization())
model.add(keras.layers.Dense(3, activation = "linear")) #3D manifold output


# define the loss function and optimization algorithm
model.compile(loss='mse', optimizer='adam', metrics = [["RootMeanSquaredError"]])




#fit the model on the training dataset
history=model.fit(x,y,  epochs = 5000, batch_size= 5000, validation_split=0.2,
                     callbacks = [early_stopping_cb, lr_scheduler],verbose = 2)#

yhat=model.predict(x)
print(f"Norm: {np.linalg.norm(yhat-y)}")

history_df = pd.DataFrame(history.history)
plt.figure(figsize=[18,5])


plt.subplot(131)
plt.plot(history_df.val_root_mean_squared_error)
plt.plot(history_df.root_mean_squared_error)
plt.legend(["validation rmse", "training rmse"])


plt.subplot(132)
plt.plot(history_df.val_loss)
plt.plot(history_df.loss)
plt.legend(["validation loss", "training loss"])


plt.subplot(133)
plt.plot(history_df.lr)
plt.legend(["learning rate"])



#prediction!!

#%matplotlib inline

#make points to get a spiral
numdisc=40

discretize= np.linspace(0,2*np.pi, numdisc)

y=discretize
x=np.zeros([numdisc,numdisc])
for i in range(len(y)):
    x[i,:]=y[i]+np.linspace(0,np.pi/5,numdisc)
    
x_flat=x.flatten()
y_flat=np.tile(y,numdisc)

plt.figure(figsize=(10,10),dpi=300)
plt.scatter(x_flat,y_flat)

x_test=np.array((x_flat, y_flat))

# nx=1000 #number of discretisations

# # x=np.linspace(0,2*np.pi,nx) #how to predict o/p for unseen i/p?
# # x_test=np.array([x,x])
# x_test=np.random.rand(2,nx)*2*np.pi

# # train_data=np.meshgrid(x,x)
y_test=np.array(Psi(x_test))
x_test=x_test.T
y_test=y_test.T


test_data_model=x_test

# nx=1000
# # x=np.linspace(0,2*np.pi,nx) #how to predict o/p for unseen i/p?
# # x_test=np.array([x,x])
# x_test=np.random.rand(2,nx)*2*np.pi
# # train_data=np.meshgrid(x,x)
# y_test=np.array(Psi(x_test))
# x_test=x_test.T
# y_test=y_test.T


test_data_orig=x_test


X=model.predict(test_data_model)
X_orig=[]
for i in range(numdisc*numdisc):
    X_orig.append(Psi(test_data_orig[i]))
    

X_orig= np.array(X_orig)

# plot_3d_curve(X[:,0], X[:,1], X[:,2], color='blue')

# plot_3d_curve(X_orig[:,0], X_orig[:,1], X_orig[:,2], color = 'red')

mpl.rcParams['legend.fontsize'] = 5

fig = plt.figure(dpi=300, figsize=[10,10])
ax = fig.gca(projection='3d')

#line plot
ax.plot(X[:,0], X[:,1], X[:,2], color='blue', marker= '*', linewidth=0.5, markersize=0.5)#, s=0.01)
ax.plot(X_orig[:,0], X_orig[:,1], X_orig[:,2], color = 'red', marker= '*', linewidth=0.5, markersize=0.5)#, s=0.01)
#scatter plot
# ax.scatter(X[:,0], X[:,1], X[:,2], color='blue', marker= '*', s=0.1)
# ax.scatter(X_orig[:,0], X_orig[:,1], X_orig[:,2], color = 'red', marker= '*', s=0.1)


ax.legend(['Predicted', 'Original'])

ax.set_xlabel('$x$')
ax.set_ylabel('$y$')
ax.set_zlabel('$z$')
plt.show()
#plt.savefig("predvsorig.jpg")
