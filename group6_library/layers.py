import numpy as np #as our layers will be written in numpy

#this python file initialises layers of a neural network
#depending on the activation functions of each neural network


#layer_sizes[0] will be input layer, thus requiring no activation function
#layer_sizes[-1] will be output layer

SUPPORTED_ACTIVATIONS = {'relu', 'sigmoid', 'swish', 'tanh', 'softmax', 'linear'}#will add other activations later





def _validate_architecture(layer_sizes, activations):
    #layer_sizes should be a list or a tuple 
    if not isinstance(layer_sizes, (list, tuple)):
        raise TypeError("layer_sizes must be a list or tuple")
        #input validation, layer_sizes should necessarily be 2 layers or more
        #one input and one output layer
    if len(layer_sizes) < 2:
        raise ValueError('Neural network must have atleast one input and one output layer')
    
        #check each element is positive integer
    for size in layer_sizes:
        if not isinstance(size, int) or isinstance(size, bool):
            raise TypeError(f"Layer size {size} is either not integer or is boolean")
        if size <= 0:
            raise ValueError(f"Size {size} is not positive integer, which is not possible, size must be greater than 0")
    if not isinstance(activations, (list, tuple)):
        raise TypeError("activations must be a list or tuple")
        #activations must be a list or tuple
    l = len(layer_sizes) - 1
    if len(activations) != l:
        raise ValueError(f'Expected {l} activation functions for {len(layer_sizes)} layer sizes, got {len(activations)}')
    for a in activations:
        if not isinstance(a, str):
            raise TypeError(f'Expected activation to be string, got {a} which is {type(a).__name__}')
        a_name = a.lower()
        if a_name not in SUPPORTED_ACTIVATIONS:
            raise ValueError(
                f"Unsupported activation {a}."
                f'Supported options: {SUPPORTED_ACTIVATIONS}'
            )

#now all layers and activations are validated, we can create layers

class _DenseLayer:
    def __init__(self, input_size, output_size, activation):
        activation = activation.lower()
        if activation in ('relu', 'swish'):
            self.weights = np.random.randn(input_size, output_size) * np.sqrt(2.0/input_size)# in relu, approx half of the neurons are negative so they die
            #which cuts the variance in half, resulting in vanishing gradients. so weights are multiplied by root2
            #so gradients dont vanish
        else:
            self.weights = np.random.randn(input_size, output_size) * np.sqrt(1.0/input_size)

        #we multiply each weight with sqrt(1/input_size) so that in z = x1w1+ .... + xnwn, their variances add up and the numbers can blow up each layer
        #multiplying this ensures variance stays at 1, and we do not face vanishing or exploding gradients
        self.biases = np.zeros((1, output_size))
        self.activation = activation
        self.dweights = None
        self.dbiases = None
    def forward(self, inputs):
        self.inputs = np.asarray(inputs, dtype = float)
        self.output = np.dot(self.inputs, self.weights) + self.biases
        return self.output
    def backward(self, dvalues):
        self.dweights = np.dot(self.inputs.T, dvalues)
        self.dbiases = np.sum(dvalues, axis = 0, keepdims = True)
        self.dinputs = np.dot(dvalues, self.weights.T)
        return self.dinputs
    def layer(self):
        return self.weights, self.biases
#_validate_architecture and _DenseLayers are internal components not meant to be imported
def create_layers(layer_sizes, activations):
    #before creating layers, we need to validate the architecture of the layers
    _validate_architecture(layer_sizes, activations)

    #now we can create denselayers in a list called layers[]
    layers = []
    for i in range(len(layer_sizes) - 1):
        layer = _DenseLayer(layer_sizes[i], layer_sizes[i + 1], activations[i])
        layers.append(layer)
    return layers