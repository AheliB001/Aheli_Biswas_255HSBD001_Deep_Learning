import numpy as np
import matplotlib.pyplot as plt

#Create a random 32 x 32 grayscale image
image = np.random.rand(32, 32)


#Simple edge-detection kernel
kernel = np.array([
    [-1, -1, -1],
    [ 0,  0,  0],
    [ 1,  1,  1]
])

#CONV

#Output size
# 32 - 3 + 1 = 30
output = np.zeros((30, 30))

#Slide the 3 x 3 kernel over the image
for i in range(30):
    for j in range(30):
        region = image[i:i+3, j:j+3]        #Take a 3 x 3 region from the image
        output[i, j] = np.sum(region * kernel)      #Multiply region with kernel and add all values


#display input and output
plt.figure(figsize=(8, 4))
plt.subplot(1, 2, 1)
plt.imshow(image, cmap="gray")
plt.title("Input Image")
plt.axis("off")
plt.subplot(1, 2, 2)
plt.imshow(output, cmap="gray")
plt.title("After Convolution")
plt.axis("off")
plt.show()