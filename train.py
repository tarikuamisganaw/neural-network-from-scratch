
import numpy as np 
import pandas as pd 
from matplotlib import pyplot as plt

#Load data
data=pd.read_csv('train.csv')
data.head()

# Shuffle and split
np.random.shuffle(data)
m, n = data.shape
data_dev = data[0:1000].T
y_dev = data_dev[0]
x_dev = data_dev[1:n]
x_dev = x_dev / 255.0  
data_train = data[1000:m].T
y_train = data_train[0]
x_train = data_train[1:n]
x_train = x_train / 255.0 

# Initialize parameters
def init_params():
    w1 = np.random.rand(10, 784) - 0.5  
    b1 = np.random.rand(10, 1) - 0.5
    w2 = np.random.rand(10, 10) - 0.5  
    b2 = np.random.rand(10, 1) - 0.5
    return w1, b1, w2, b2

# Activation functions
def ReLU(Z):
    return np.maximum(0, Z)

def softmax(Z):
    # Numerical stability: subtract max
    Z_exp = np.exp(Z - np.max(Z, axis=0, keepdims=True))
    return Z_exp / np.sum(Z_exp, axis=0, keepdims=True)

# Forward propagation
def forward_prop(w1, b1, w2, b2, x):
    Z1 = w1.dot(x) + b1
    A1 = ReLU(Z1)
    Z2 = w2.dot(A1) + b2
    A2 = softmax(Z2)
    return Z1, A1, Z2, A2

# One-hot encoding
def one_hot(y):
    one_hot_y = np.zeros((y.size, y.max() + 1))  
    one_hot_y[np.arange(y.size), y] = 1         
    return one_hot_y.T  

# Backpropagation
def back_prop(Z1, A1, Z2, A2, W2, x, y):
    m = y.size
    one_hot_y = one_hot(y)
    
    dZ2 = A2 - one_hot_y
    dW2 = dZ2.dot(A1.T) / m
    db2 = np.sum(dZ2, axis=1, keepdims=True) / m
    
    dA1 = W2.T.dot(dZ2)
    dZ1 = dA1 * (Z1 > 0)  
    dW1 = dZ1.dot(x.T) / m
    db1 = np.sum(dZ1, axis=1, keepdims=True) / m
    
    return dW1, db1, dW2, db2

# Prediction and accuracy
def get_predictions(A2):
    return np.argmax(A2, axis=0)

def get_accuracy(predictions, y):
    return np.sum(predictions == y) / y.size

# Gradient descent
def gradient_descent(x, y, alpha, iterations):
    w1, b1, w2, b2 = init_params()
    
    for i in range(iterations):
        Z1, A1, Z2, A2 = forward_prop(w1, b1, w2, b2, x)
        dW1, db1, dW2, db2 = back_prop(Z1, A1, Z2, A2, w2, x, y)
        
        w1 -= alpha * dW1
        b1 -= alpha * db1
        w2 -= alpha * dW2
        b2 -= alpha * db2
        
        if i % 100 == 0:
            predictions = get_predictions(A2)
            accuracy = get_accuracy(predictions, y)
            print(f"Iteration {i}: Accuracy = {accuracy:.4f}")
    
    return w1, b1, w2, b2
# Train the model
w1, b1, w2, b2 = gradient_descent(x_train, y_train, alpha=0.1, iterations=500)

# Evaluate on dev set
_, _, _, A2_dev = forward_prop(w1, b1, w2, b2, x_dev)
dev_predictions = get_predictions(A2_dev)
dev_accuracy = get_accuracy(dev_predictions, y_dev)
print(f"\nDev Set Accuracy: {dev_accuracy:.4f}")

# Train the model
w1, b1, w2, b2 = gradient_descent(x_train, y_train, alpha=0.1, iterations=500)

# Evaluate on dev set
_, _, _, A2_dev = forward_prop(w1, b1, w2, b2, x_dev)
dev_predictions = get_predictions(A2_dev)
dev_accuracy = get_accuracy(dev_predictions, y_dev)
print(f"\nDev Set Accuracy: {dev_accuracy:.4f}")
