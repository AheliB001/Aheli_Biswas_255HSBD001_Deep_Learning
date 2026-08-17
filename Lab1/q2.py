"""

Sigmoid function:
- min~0, max~1
- not zero-centred
- For very large positive or negative inputs, the gradient approaches 0

Tanh:
- min~(-1), max~1
- zero-centred
- for very large positive or negative inputs, the gradient approaches 0

ReLU:
- min=0, max=infinity
- not zero-centred
- gradient = 0 for negative inputs and 1 for positive inputs

Leaky ReLU:
- for z = [-10, 10] and alpha = 0.01:
- min = -0.1, max = 10
- not strictly zero-centred
- gradient = alpha (0.01) for negative inputs and 1 for positive inputs

Softmax:
- min ~ 0, max ~ 1.
- not zero-centred.
- outputs represent probabilities and their sum is 1.

Relationship between Sigmoid and Tanh:
- tanh is a scaled & shifted version of sigmoid
- both are S-shaped functions
- both can suffer from vanishing gradients.
- tanh(z) = 2 * sigmoid(2*z) - 1

"""