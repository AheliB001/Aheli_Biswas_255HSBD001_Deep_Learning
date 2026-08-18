import numpy as np

#ReLU activation function
def relu(x):
    return np.maximum(0, x)

#ensures reproducibility
np.random.seed(42)

x = np.round(np.random.rand(4), 2)
print("Network 2")
print("Input (x):", x)

#Hidden Layer 1
w1 = np.round(np.random.rand(4, 3), 2)
b1 = np.round(np.random.rand(3), 2)
z1 = np.dot(x, w1) + b1
a1 = relu(z1)
print("\nHidden Layer 1")
print("z1 =", z1)
print("a1 =", a1)

#Hidden Layer 2
w2 = np.round(np.random.rand(3, 2), 2)
b2 = np.round(np.random.rand(2), 2)
z2 = np.dot(a1, w2) + b2
a2 = relu(z2)
print("\nHidden Layer 2")
print("z2 =", z2)
print("a2 =", a2)

#Output Layer
w3 = np.round(np.random.rand(2, 1), 2)
b3 = np.round(np.random.rand(1), 2)
z3 = np.dot(a2, w3) + b3
a3 = relu(z3)
print("\nOutput Layer")
print("z3 =", z3)
print("a3 =", a3)

print("\nFinal Prediction (ŷ):", a3)