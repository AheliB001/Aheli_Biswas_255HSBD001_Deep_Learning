import matplotlib.pyplot as plt

layers = 20

vanishing_gradient = 1.0
exploding_gradient = 1.0

vanishing = [vanishing_gradient]
exploding = [exploding_gradient]


#Simulate gradients through layers
for i in range(layers):

    #Gradient becomes smaller → vanishing gradient
    vanishing_gradient *= 0.5
    vanishing.append(vanishing_gradient)

    #Gradient becomes larger → exploding gradient
    exploding_gradient *= 2
    exploding.append(exploding_gradient)


#Plot the gradients
plt.plot(vanishing, label="Vanishing")
plt.plot(exploding, label="Exploding")

plt.xlabel("Number of Layers")
plt.ylabel("Gradient Value")
plt.title("Vanishing and Exploding Gradient")
plt.legend()
plt.grid()

plt.show()