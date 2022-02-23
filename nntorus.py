import numpy as np
#from matplotlib import pyplot as plt
import tensorflow as tf
from tensorflow import keras
import pandas as pd
import matplotlib as mpl
#from mpl_toolkits.mplot3d import Axes3D
#import numpy as np
import matplotlib.pyplot as plt
from projectiontorus import projectionTorus
from projectiontorus import DerivativePsiTorus


physical_devices = tf.config.list_physical_devices('GPU') 
#tf.config.experimental.set_memory_growth(physical_devices[0], True) # solves some GPU memory issues 
np.random.seed(42)
tf.random.set_seed(42)

print(physical_devices)

r1,r2 = 2.,0.5
w = [0.1,0.53]

nx=100000 #number of discretisations

#x=np.linspace(0,2*np.pi,nx) #greater the range, more is the validation loss. 
#x=np.array([x,x])
x=np.random.uniform(0,1,[3,nx])*2*np.pi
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
############################################################################################################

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
