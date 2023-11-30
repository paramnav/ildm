import numpy as np
#from matplotlib import pyplot as plt
import tensorflow as tf
from tensorflow import keras
import pandas as pd
import matplotlib as mpl
from pathlib import Path
from os import path, makedirs, environ

#from mpl_toolkits.mplot3d import Axes3D
#import numpy as np
import matplotlib.pyplot as plt
from projectiontorus import projectionTorus
from projectiontorus import DerivativePsiTorus
from projectiontorus import DerivativePsiVectorTorus
from projectiontorus import PsiTorus

physical_devices = tf.config.list_physical_devices('GPU') 
#tf.config.experimental.set_memory_growth(physical_devices[0], True) # solves some GPU memory issues 
np.random.seed(42)
tf.random.set_seed(42)

print(physical_devices)

r1,r2 = 2.,0.5
w = [0.1,0.53]

nx=10000 #number of discretisations

# learn derivativepsivectortorus

#x=np.linspace(0,2*np.pi,nx) #greater the range, more is the validation loss. 
#x=np.array([x,x])
x=np.random.uniform(0,1,[3,nx])*2*np.pi
# train_data=np.meshgrid(x,x)
y=np.array(PsiTorus(x[:,0]))
for i in range(1,x.shape[1]):
    y=np.vstack((y,np.array(PsiTorus(x[:,i]))))
#x=x.T
y=y.T

x=y
y=np.array(DerivativePsiTorus(x[:,0]).flatten())
for i in range(1,x.shape[1]):
    y=np.vstack((y,np.array(DerivativePsiTorus(x[:,i])).flatten()))
x=x.T
# y=y.T


early_stopping_cb = keras.callbacks.EarlyStopping(monitor = "loss", patience = 200, restore_best_weights = True)
lr_scheduler = keras.callbacks.ReduceLROnPlateau(monitor = "loss", factor = 0.8, patience = 50, min_lr = 0.001)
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
model.add(keras.layers.Dense(6, activation = "linear")) #3D manifold output


# define the loss function and optimization algorithm
model.compile(loss='mse', optimizer='adam', metrics = [["RootMeanSquaredError"]])




#fit the model on the training dataset
history=model.fit(x,y,  epochs = 5000, batch_size= 500, validation_split=0.2,
                      callbacks = [early_stopping_cb, lr_scheduler],verbose = 2)#

dirname = Path("ILDM_models")
if not path.isdir(dirname):
    makedirs(dirname)

model_name = "ildm_DerivativePsiTorus_64-128-64_epoch5000num_samples1e4_bs500" + ".h5"
model.save(Path(dirname / model_name))

x_test=np.random.rand(3,int(nx/100))*2*np.pi
# train_data=np.meshgrid(x,x)
y_orig=np.array(PsiTorus(x_test[:,0]))
for i in range(1,x_test.shape[1]):
    y_orig=np.vstack((y_orig,np.array(PsiTorus(x_test[:,i]))))
#x=x.T
y_orig=y_orig.T

x_test=y_orig
y_orig=np.array(DerivativePsiTorus(x_test[:,0]).flatten())
for i in range(1,x_test.shape[1]):
    y_orig=np.vstack((y_orig,np.array(DerivativePsiTorus(x_test[:,i])).flatten()))
x_test=x_test.T
# y=y.T

y_pred=model.predict(x_test)
fig, axs = plt.subplots(3, 2, dpi=150)
#plt.figure(figsize=[5,5], dpi=200)
axs[0,0].scatter(y_orig[:,0], y_pred[:,0],s=0.001)
axs[0,1].scatter(y_orig[:,1], y_pred[:,1],s=0.001)
axs[1,0].scatter(y_orig[:,2], y_pred[:,2],s=0.001)
axs[1,1].scatter(y_orig[:,3], y_pred[:,3],s=0.001)
axs[2,0].scatter(y_orig[:,4], y_pred[:,4],s=0.001)
axs[2,1].scatter(y_orig[:,5], y_pred[:,5],s=0.001)


############################################################################################################
"""
#x=np.linspace(0,2*np.pi,nx) #greater the range, more is the validation loss. 
#x=np.array([x,x])
x=np.random.uniform(0,1,[3,nx])*2*np.pi
# train_data=np.meshgrid(x,x)
y=np.array(DerivativePsiTorus(x[:,0]))
for i in range(1,x.shape[1]):
    y=np.vstack((y,np.array(DerivativePsiTorus(x[:,i]))))
x=x.T
#y=y.T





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
"""


"""
#learning the projection: not needed
#x=np.linspace(0,2*np.pi,nx) #greater the range, more is the validation loss. 
#x=np.array([x,x])
x=np.random.rand(3,nx)*10
# train_data=np.meshgrid(x,x)
y=np.array(projectionTorus(x[:,0]))
for i in range(1,x.shape[1]):
    y=np.vstack((y,np.array(projectionTorus(x[:,i]))))
x=x.T
#y=y.T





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

model.save("projectionTorus")


#check if model performs well
x_test=np.random.rand(3,int(nx/100))*10
# train_data=np.meshgrid(x,x)
y_orig=np.array(projectionTorus(x_test[:,0]))
for i in range(1,x_test.shape[1]):
    y_orig=np.vstack((y_orig,np.array(projectionTorus(x_test[:,i]))))
x_test=x_test.T
y_pred=model.predict(x_test)

plt.figure(figsize=[5,5], dpi=200)
plt.scatter(y_orig[:,0], y_pred[:,0])
plt.scatter(y_orig[:,1], y_pred[:,1])
plt.scatter(y_orig[:,2], y_pred[:,2])
"""
