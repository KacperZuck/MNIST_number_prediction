
import numpy as np
import matplotlib.pyplot as plt
import random

class Layer_Danse:
    def __init__(self, n_input, n_neurons):
        self.output = None
        self.weights = 0.1 * np.random.randn(n_input,n_neurons) # size imput x nuber of neurons
        self.biases = np.zeros((1, n_neurons)) # 1 parametr to shape !!!

    def forward(self, inputs):
        self.output = np.dot(inputs, self.weights) + self.biases

    def backward(self, input, lr, error):
        dz = lr*error
        self.weights += np.dot(dz, input)
        self.biases += np.dot(dz, input)


class Activation:
    def __init__(self):
        self.output = None

    def ReLu(self, inputs):
        self.output = np.maximum(0, inputs)

    def Softmax(self, inputs):
        exp_val = np.exp(inputs - np.max(inputs, axis=1, keepdims=True))
        self.output = exp_val / np.sum(exp_val, axis=1, keepdims=True)

    def calculate_accuracy(self, y):
        predictions = np.axis(self.output, axis=1)
        self.accuracy = np.mean(predictions == y)
        self.error = 1.0 - self.accuracy
        return self.accuracy

class Loss:
    def calculate(self, output,y):
        sample_losses = self.forward(output,y)
        data_loss = np.mean(sample_losses)
        return data_loss

class Loss_Crossentropy(Loss):
    def forward(self, y_pred, y_true):
        samples = len(y_pred)
        y_pred_clipped = np.clip(y_pred, 1e-7, 1-1e-7)
        if len(y_true.shape) == 1:
            confidences = y_pred_clipped[range(samples), y_true]
        elif len(y_true.shape) == 2:
            confidences = np.sum(y_pred_clipped*y_true, axis=1)
        return -np.log(confidences)

class Display:
    def peek_random_pic(self, x_train, x_test, y_train, y_test):
        random_images = []
        for i in range(0, 10):
            r = random.randint(1, 60000)
            random_images.append((x_train[r], 'training image [' + str(r) + '] = ' + str(y_train[r])))
        for i in range(0, 5):
            r = random.randint(1, 10000)
            random_images.append((x_test[r], 'test image [' + str(r) + '] = ' + str(y_test[r])))
        return random_images

    def show_images(self, images, title_texts):
        cols = 5
        rows = int(len(images) / cols) + 1
        plt.figure(figsize=(28, 28))
        index = 1
        for x in zip(images, title_texts):
            image = x[0]
            title_text = x[1]
            plt.subplot(rows, cols, index)
            plt.imshow(image, cmap=plt.cm.gray)
            if (title_text != ''):
                plt.title(title_text, fontsize=15);
            index += 1
        plt.tight_layout()
        plt.show()