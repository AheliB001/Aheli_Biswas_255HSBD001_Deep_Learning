import numpy as np
import matplotlib.pyplot as plt

#Create a random 32 x 32 image
image = np.random.rand(32, 32)

#Max pooling

#Use a 2 x 2 pooling window
pool_size = 2

#Output size becomes 16 x 16
output = np.zeros((16, 16))


#Slide the 2 x 2 window over the image
for i in range(16):
    for j in range(16):
        #Take a 2 x 2 region
        region = image[
            i * 2:i * 2 + 2,
            j * 2:j * 2 + 2
        ]

        #Select the maximum value
        output[i, j] = np.max(region)


plt.figure(figsize=(8, 4))
plt.subplot(1, 2, 1)
plt.imshow(image, cmap="gray")
plt.title("Input Image")
plt.axis("off")
plt.subplot(1, 2, 2)
plt.imshow(output, cmap="gray")
plt.title("After Max Pooling")
plt.axis("off")
plt.show()