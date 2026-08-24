import numpy as np

#Random input
x = np.round(np.random.rand(4), 2)

#Random weights and bias
w = np.round(np.random.rand(4), 2)
b = np.round(np.random.rand(1), 2)

#ReLU activation function
def relu(x):
    return np.maximum(0, x)

#Forward pass
z = np.dot(x, w) + b
a = relu(z)

print("Network 1")
print("Input (x):", x)
print("Weights (w):", w)
print("Bias (b):", b)
print("Weighted Sum (z):", z)
print("Activation (a):", a)
print("Final Prediction (ŷ):", a)
