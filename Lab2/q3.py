import numpy as np

#ReLU Activation Function
def relu(x):
    return np.maximum(0, x)

#Forward Pass (vectorized)
np.random.seed(42)

#Input vector
x = np.round(np.random.rand(4), 2)

#Layer 1
W1 = np.round(np.random.rand(4, 3), 2)
b1 = np.round(np.random.rand(3), 2)
z1 = np.dot(x, W1) + b1
a1 = relu(z1)

#Layer 2
W2 = np.round(np.random.rand(3, 2), 2)
b2 = np.round(np.random.rand(2), 2)
z2 = np.dot(a1, W2) + b2
a2 = relu(z2)

#Output Layer
W3 = np.round(np.random.rand(2, 1), 2)
b3 = np.round(np.random.rand(1), 2)
z3 = np.dot(a2, W3) + b3
a3 = relu(z3)

print("Input Vector (x):", x)
print("\nLayer 1")
print("z1 =", z1)
print("a1 =", a1)
print("\nLayer 2")
print("z2 =", z2)
print("a2 =", a2)
print("\nOutput Layer")
print("z3 =", z3)
print("a3 =", a3)
print("\nFinal Prediction (ŷ):", a3)
print("\nForward pass completed using vectorized NumPy operations (no loops).")