#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jan 11 16:23:50 2022

@author: sunms498

Aproximation of torus by a DNN

"""
import numpy as np
from matplotlib import pyplot as plt
import tensorflow as tf
from tensorflow import keras
import pandas as pd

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



nx=100 #number of discretisations

x=np.linspace(0,2*np.pi,nx)
x=np.array([x,x])
# train_data=np.meshgrid(x,x)
y=np.array(Psi(x))
x=x.T
y=y.T
early_stopping_cb = keras.callbacks.EarlyStopping(monitor = "loss", patience = 200, restore_best_weights = True)
lr_scheduler = keras.callbacks.ReduceLROnPlateau(monitor = "loss", factor = 0.8, patience = 50, min_lr = 0.000001)
do_rate = 0.4
    
model = keras.models.Sequential()
model.add(keras.layers.Dense(8, activation = "sigmoid", kernel_initializer = "he_normal"))
model.add(keras.layers.BatchNormalization())
#model.add(keras.layers.Dropout(do_rate))
model.add(keras.layers.Dense(4, activation = "sigmoid", kernel_initializer = "he_normal"))
model.add(keras.layers.BatchNormalization())
# model.add(keras.layers.Dropout(do_rate))
# model.add(keras.layers.Dense(4, activation = "sigmoid", kernel_initializer = "he_normal"))
#model.add(keras.layers.BatchNormalization())
model.add(keras.layers.Dense(3, activation = "linear"))


# define the loss function and optimization algorithm
model.compile(loss='mse', optimizer='adam')




#fit the model on the training dataset
history=model.fit(x,y,  epochs = 5000, batch_size= 2000, 
                    callbacks = [early_stopping_cb, lr_scheduler], verbose = 1)

yhat=model.predict(x)
print(f"Norm: {np.linalg.norm(yhat-y)}")

history_df = pd.DataFrame(history.history)
plt.figure(figsize=[18,5])
# plt.subplot(131)
# plt.plot(history_df.accuracy)
# plt.legend(["validation accuracy", "training accuracy"])
plt.subplot(132)
plt.plot(history_df.loss)
plt.legend(["validation loss", "training loss"])
plt.subplot(133)
plt.plot(history_df.lr)
plt.legend(["learning rate"])



# print("Correlation Coefficient: "+str(np.sum(corrcoef_per_fold)/len(corrcoef_per_fold)))
# print("MAE: " +str(np.sum(MAE_per_fold)/len(MAE_per_fold)))


#model.build([None,features.shape[1]])


