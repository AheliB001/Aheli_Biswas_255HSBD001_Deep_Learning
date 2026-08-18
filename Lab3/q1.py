import numpy as np

#ReLU and its derivative
def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return np.where(x > 0, 1, 0)

#Random initialization
np.random.seed(42)
x = np.round(np.random.rand(4), 2)
w = np.round(np.random.rand(4), 2)
b = np.round(np.random.rand(1), 2)

#Forward Pass
z = np.dot(x, w) + b
a = relu(z)
y_hat = a
print("Forward Pass")
print("z =", z)
print("a =", a)
print("Prediction =", y_hat)

#Backward Pass
dy = 1
dz = dy * relu_derivative(z)
dw = x * dz
db = dz
dx = w * dz
print("\nBackward Pass")
print("Gradient wrt Output (dy):", dy)
print("Gradient wrt z (dz):", dz)
print("Gradient wrt Weights (dw):", dw)
print("Gradient wrt Bias (db):", db)
print("Gradient wrt Inputs (dx):", dx)

#ReLU
def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return np.where(x > 0, 1, 0)

np.random.seed(42)
x = np.round(np.random.rand(4), 2)

#Layer 1
W1 = np.round(np.random.rand(4,3),2)
b1 = np.round(np.random.rand(3),2)
z1 = np.dot(x,W1) + b1
a1 = relu(z1)

#Layer 2
W2 = np.round(np.random.rand(3,2),2)
b2 = np.round(np.random.rand(2),2)
z2 = np.dot(a1,W2) + b2
a2 = relu(z2)

#Output Layer
W3 = np.round(np.random.rand(2,1),2)
b3 = np.round(np.random.rand(1),2)
z3 = np.dot(a2,W3) + b3
a3 = relu(z3)

print("Forward Pass")
print("a1 =", a1)
print("a2 =", a2)
print("a3 =", a3)

#Backward Pass
da3 = np.array([1.0])
dz3 = da3 * relu_derivative(z3)
dW3 = np.outer(a2, dz3)
db3 = dz3
da2 = np.dot(W3, dz3).flatten()
dz2 = da2 * relu_derivative(z2)
dW2 = np.outer(a1, dz2)
db2 = dz2
da1 = np.dot(W2, dz2)
dz1 = da1 * relu_derivative(z1)
dW1 = np.outer(x, dz1)
db1 = dz1
dx = np.dot(W1, dz1)

print("\nBackward Pass")
print("\nOutput Layer")
print("dz3 =", dz3)
print("dW3 =\n", dW3)
print("db3 =", db3)
print("\nHidden Layer 2")
print("dz2 =", dz2)
print("dW2 =\n", dW2)
print("db2 =", db2)
print("\nHidden Layer 1")
print("dz1 =", dz1)
print("dW1 =\n", dW1)
print("db1 =", db1)
print("\nGradient wrt Input")
print("dx =", dx)