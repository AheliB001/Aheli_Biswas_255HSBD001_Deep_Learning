import torch

#Input tensor
x = torch.tensor([1., 2., 3., 4., 5.])

#Probability of dropping a value
p = 0.5

#Random mask:
#1 keeps the value, 0 drops the value
mask = (torch.rand(x.shape) > p).float()

#Inverted dropout:
#Apply mask and scale the remaining values
output = (x * mask) / (1 - p)

print("Input:", x)
print("Output:", output)