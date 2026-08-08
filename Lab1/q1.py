import numpy as np
import matplotlib.pyplot as plt

#Generate 100 equally spaced values between -10 and 10
z=np.linspace(-10,10,100)

#Sigmoid and its derivative
def sigmoid(x):
    return 1/(1 + np.exp(-x))

def sigmoid_derivative(x):
    s=sigmoid(x)
    return s*(1 - s)

#Tanh and its derivative
def tanh(x):
    exp_pos=np.exp(x)
    exp_neg=np.exp(-x)
    return (exp_pos-exp_neg)/(exp_pos+exp_neg)

def tanh_derivative(x):
    t=tanh(x)
    return 1-t**2

#ReLU and its derivative
def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return np.where(x>0,1,0)

#Leaky ReLU and its derivative
def leaky_relu(x, alpha=0.01):
    return np.where(x>0,x,alpha*x)

def leaky_relu_derivative(x,alpha=0.01):
    return np.where(x>0,1,alpha)

#Softmax
def softmax(x):
    exp_values=np.exp(x-np.max(x))
    return exp_values/np.sum(exp_values)

def plot_activation(x, y, dy, title):
    plt.figure(figsize=(6,4))
    plt.plot(x, y, label='Function', linewidth=2)
    plt.plot(x, dy, label='Derivative', linewidth=2)
    plt.title(title)
    plt.xlabel("z")
    plt.ylabel("Output")
    plt.grid(True)
    plt.legend()
    plt.show()

if __name__ == "__main__":
    plot_activation(z, sigmoid(z), sigmoid_derivative(z), "Sigmoid")
    plot_activation(z, tanh(z), tanh_derivative(z), "Tanh")
    plot_activation(z, relu(z), relu_derivative(z), "ReLU")
    plot_activation(z, leaky_relu(z), leaky_relu_derivative(z), "Leaky ReLU")
    softmax_output = softmax(z)
    print("Softmax Output:")
    print(softmax_output)
    print("\nSum of Softmax =", np.sum(softmax_output))


