import matplotlib.pyplot as plt

layers = 20

vanishing_gradient = 1.0
exploding_gradient = 1.0

vanishing = [vanishing_gradient]
exploding = [exploding_gradient]

#Calculate gradient values for each layer
for i in range(layers):

    #Gradient becomes smaller in a deep network
    vanishing_gradient *= 0.5
    vanishing.append(vanishing_gradient)

    #Gradient becomes larger in a deep network
    exploding_gradient *= 2
    exploding.append(exploding_gradient)


#Plot gradient values
plt.plot(vanishing, label="Vanishing Gradient")
plt.plot(exploding, label="Exploding Gradient")
plt.xlabel("Number of Layers")
plt.ylabel("Gradient Value")
plt.title("Gradient Values in a Very Deep Network")
plt.legend()
plt.grid()
plt.show()

"""Vanishing gradient: gradient approaches 0 as the number of layers increases.

Exploding gradient: gradient becomes very large as the number of layers increases.

This demonstrates why training very deep networks can become difficult."""