import numpy as np

#XOR input and output
X = np.array([[0, 0], [0, 1], [1, 0],[1, 1]])

y = np.array([[0],[1],[1],[0]])

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

#random seed so results are reproducible
np.random.seed(1)

#random initialization of weights
#2 input neurons -> 2 hidden neurons
W1 = np.random.randn(2, 2)

#2 hidden neurons -> 1 output neuron
W2 = np.random.randn(2, 1)

#biases
b1 = np.zeros((1, 2))
b2 = np.zeros((1, 1))

learning_rate = 0.5

for epoch in range(10000):
    #forward pass
    hidden_input = np.dot(X, W1) + b1
    hidden_output = sigmoid(hidden_input)
    output_input = np.dot(hidden_output, W2) + b2
    output = sigmoid(output_input)

    #backward pass
    error = y - output
    output_delta = error * sigmoid_derivative(output)
    hidden_error = np.dot(output_delta, W2.T)
    hidden_delta = hidden_error * sigmoid_derivative(hidden_output)

    W2 += learning_rate * np.dot(hidden_output.T, output_delta)
    b2 += learning_rate * np.sum(output_delta, axis=0, keepdims=True)

    W1 += learning_rate * np.dot(X.T, hidden_delta)
    b1 += learning_rate * np.sum(hidden_delta, axis=0, keepdims=True)

# Print final predictions
print("Predictions:")
print(output)

# Convert probabilities to 0 or 1
print("\nFinal XOR output:")
print((output > 0.5).astype(int))