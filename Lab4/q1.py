import numpy as np

#activation fn and its derivative
def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return np.where(x > 0, 1, 0)

#network architecture
x = np.round(np.random.rand(4), 2)

#4 input neurons, 3 hidden neurons, 2 output neurons
input_layer = [4, 3, 2]
num_layer = len(input_layer) - 1

#True output: 2 classes
y_true = np.array([1, 0])

weights = []
biases = []
z_values = []
a_values = []

#forward pass-------
a = x

for i in range(num_layer):
    n_input = input_layer[i]
    n_output = input_layer[i + 1]
    W = np.round(np.random.randn(n_input, n_output), 2)
    b = np.round(np.random.randn(n_output), 2)
    z = np.dot(a, W) + b
    a = relu(z)
    weights.append(W)
    biases.append(b)
    z_values.append(z)
    a_values.append(a)
    print(f"Layer {i + 1}:")
    print("  z =", z)
    print("  a =", a)

#loss------

y_hat = a_values[-1]
loss = np.mean((y_hat - y_true) ** 2)
print("\nFinal prediction (y_hat):", y_hat)
print("Loss:", loss)

#backward pass
# dL/dy_hat
dL_da = (2 / len(y_true)) * (y_hat - y_true)

grads_w = [None] * num_layer
grads_b = [None] * num_layer
grads_z = [None] * num_layer

for i in reversed(range(num_layer)):
    dL_dz = dL_da * relu_derivative(z_values[i])        # dL/dz
    grads_z[i] = dL_dz

    if i == 0:
        a_prev = x
    else:
        a_prev = a_values[i - 1]

    grads_w[i] = np.outer(a_prev, dL_dz)        # dL/dW
    grads_b[i] = dL_dz           # dL/db

    #propagating the gradient backwards
    if i > 0:
        dL_da = np.dot(weights[i], dL_dz)

print("\nGradients per layer")
for i in range(num_layer):
    print(f"\nLayer {i + 1}:")
    for neuron_idx in range(input_layer[i + 1]):
        print(
            f"  Neuron {neuron_idx + 1}: "
            f"dL/dz = {grads_z[i][neuron_idx]:.4f}, "
            f"dL/db = {grads_b[i][neuron_idx]:.4f}, "
            f"dL/dw = {grads_w[i][:, neuron_idx]}"
        )