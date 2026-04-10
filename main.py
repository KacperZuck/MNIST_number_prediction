import os
import struct
import tensorflow as tf
import pandas as pd
import numpy as np
from array import array
import matplotlib.pyplot as plt
import random

from tensorflow.python.keras.layers import Dense
from tensorflow.python.keras.models import Sequential

from clases import Display, Layer_Danse, Activation, Loss_Crossentropy
from dataLoader import MnistData

training_images_filepath = r'C:\Users\zucek\PycharmProjects\Mnist_ML_Prediction\train-images.idx3-ubyte'
training_labels_filepath = r'C:\Users\zucek\PycharmProjects\Mnist_ML_Prediction\train-labels.idx1-ubyte'
test_images_filepath = r'C:\Users\zucek\PycharmProjects\Mnist_ML_Prediction\t10k-images.idx3-ubyte'
test_labels_filepath = r'C:\Users\zucek\PycharmProjects\Mnist_ML_Prediction\t10k-labels.idx1-ubyte'

# Load MINST dataset
mnist_data_hendler = MnistData( training_images_filepath, training_labels_filepath, test_images_filepath, test_labels_filepath)
(x_train, y_train), (x_test, y_test) = mnist_data_hendler.load_data()

# pre_view = Display()
# random_images = pre_view.peek_random_pic(x_train, y_train, x_test, y_test)
# pre_view.show_images(list(map(lambda x: x[0], random_images)), list(map(lambda x: x[1], random_images)))

X_train = mnist_data_hendler.data_normalization(np.array([np.ravel(x) for x in x_train]))
X_test = mnist_data_hendler.data_normalization(np.array([np.ravel(x) for x in x_test]))
Y_train = np.eye(10)[y_train.astype(int)]
Y_test = np.eye(10)[y_test.astype(int)]

print('X_train.shape', X_train.shape)
print('Y_train.shape', Y_train.shape)
input_size = X_train.shape[1]
output_size = Y_train.shape[1]

print( input_size, output_size)

reps = 100000
learning_rate = 0.01

layer_1 = Layer_Danse(input_size, 256)
activation_1 = Activation() # Relu
layer_2 = Layer_Danse(256, 128)
activation_2 = Activation() #Relu
layer_3 = Layer_Danse(128, output_size)
activation_3 = Activation() #Softmax

loss_function = Loss_Crossentropy()

# for epoch in range(reps):
