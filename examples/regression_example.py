import neuralpy

model = neuralpy.NeuralNetwork(
    layer_sizes = [2, 8, 1], 
    activations = ['tanh', 'sigmoid'], 
    optimizer = 'adam', 
    loss = 'mse', 
    learning_rate = 0.05
)

