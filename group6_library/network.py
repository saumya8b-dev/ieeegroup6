import numpy as np
from .activations import Relu, Softmax, Sigmoid, Tanh, Swish, Linear
from .optimizers import create_optimizer
from .layers import create_layers
from .losses import Loss, MSE, RMSE, MAE


ACTIVATIONS = {'relu': Relu, 'softmax' : Softmax, 'sigmoid' : Sigmoid, 'tanh': Tanh, 'swish': Swish, 'linear': Linear}
LOSSES = {'mse': MSE, 'rmse': RMSE, 'mae': MAE}
def _create_loss(loss):
    if isinstance(loss, Loss):
        return loss
    if isinstance(loss, str) and loss.strip().lower() in LOSSES:
        return LOSSES[loss.strip().lower()]()
    raise ValueError(f'Unsupported loss type. Supported losses: {list(LOSSES)}')

class NeuralNetwork:
    def __init__(self, layer_sizes, activations, optimizer, loss, **kwargs):
        self.Layers = create_layers(layer_sizes, activations)
        self.Activations = [ACTIVATIONS[layer.activation]() for layer in self.Layers]
        self.Optimizer = create_optimizer(optimizer, **kwargs)
        self.Loss = _create_loss(loss)
    def forward(self, X):
        output = np.asarray(X, dtype = float)
        for layer, activation in zip(self.Layers, self.Activations):
            output = activation.forward(layer.forward(output))
        return output
    def backward(self):
        dvalues = self.Loss.backward()
        for layer, activation in zip(reversed(self.Layers), reversed(self.Activations)):
            dvalues = layer.backward(activation.backward(dvalues))
    def update(self):
        self.Optimizer.pre_update_params()
        for layer in self.Layers:
            self.Optimizer.update_params(layer)
    def train(self, X, y, epochs = 1000, print_every = 100):
        history = []
        for epoch in range(1, epochs+1):
            loss = self.Loss.forward(self.forward(X), y)
            history.append(loss)
            self.backward()
            self.update()
            if print_every and epoch % print_every == 0:
                print(f'epoch {epoch}/{epochs} => LOSS {loss:.5f}')
        return history
    def predict(self, X):
        return self.forward(X)