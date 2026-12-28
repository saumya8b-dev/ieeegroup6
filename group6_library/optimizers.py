import numpy as np


def validate_optimizer(optimizer):
    if not isinstance(optimizer, str):
        raise TypeError(f'optimizer must be a string, got {optimizer}')
    optimizer = optimizer.strip().lower()
    if optimizer not in SUPPORTED_OPTIMIZERS:
        raise ValueError(f'unsupported optimizer {optimizer}. Supported ones: {SUPPORTED_OPTIMIZERS}')
    return optimizer

class sgd:
    def __init__(self, learning_rate = 0.01):
        if not (learning_rate > 0):
            raise ValueError(f'Learning rate must be greater than 0')
        self.learning_rate = learning_rate
    def pre_update_params(self):
        pass
    def update_params(self, layer):
        layer.weights -= self.learning_rate * layer.dweights
        layer.biases -= self.learning_rate * layer.dbiases
class sgd_momentum:
    def __init__(self, learning_rate = 0.001, momentum = 0.9):
        if not (learning_rate > 0):
            raise ValueError(f'Learning rate must be greater than 0')
        if not (0 <= momentum < 1):
            raise ValueError(f'momentum must be in [0, 1)')
        self.learning_rate = learning_rate
        self.momentum = momentum
    def pre_update_params(self):
        pass
    def update_params(self, layer):
        if not hasattr(layer, 'v_weights'):
            layer.v_weights = np.zeros_like(layer.weights)
            layer.v_biases = np.zeros_like(layer.biases)
        layer.v_weights = self.momentum * layer.v_weights + layer.dweights
        layer.v_biases = self.momentum * layer.v_biases + layer.dbiases

        layer.weights -= self.learning_rate * layer.v_weights
        layer.biases -= self.learning_rate * layer.v_biases
class adam:
    def __init__(self, learning_rate = 0.001, b1 = 0.9, b2 = 0.999, epsilon = 1e-8):
        if not (learning_rate > 0):
            raise ValueError(f'Learning rate must be greater than 0')
        if not (0 <= b1 < 1):
            raise ValueError(f'b1 must be in [0, 1)')
        if not (0 <= b2 < 1):
            raise ValueError(f'b2 must be in [0, 1)')
        if not (epsilon > 0):
            raise ValueError(f'Epsilon must be greater than 0')
        self.learning_rate = learning_rate
        self.b1 = b1
        self.b2 = b2
        self.epsilon = epsilon
        self.iterations = 0
    def pre_update_params(self):
        self.iterations += 1
    def update_params(self, layer):
        if not hasattr(layer, 'm_weights'):
            layer.m_weights = np.zeros_like(layer.weights)
            layer.m_biases = np.zeros_like(layer.biases)
            layer.v_weights = np.zeros_like(layer.weights)
            layer.v_biases = np.zeros_like(layer.biases)
        layer.m_weights = self.b1 * layer.m_weights + (1 - self.b1) *layer.dweights
        layer.m_biases = self.b1 * layer.m_biases + (1 - self.b1) *layer.dbiases
        layer.v_weights = self.b2 * layer.v_weights + (1 - self.b2) * (layer.dweights**2)
        layer.v_biases = self.b2 * layer.v_biases + (1 - self.b2) * (layer.dbiases**2)
        corrected_m_weights = layer.m_weights / ( 1 - self.b1 ** self.iterations)
        corrected_m_biases = layer.m_biases / ( 1 - self.b1 ** self.iterations)
        corrected_v_weights = layer.v_weights / ( 1 - self.b2 ** self.iterations)
        corrected_v_biases = layer.v_biases / ( 1 - self.b2 ** self.iterations)

        layer.weights -= self.learning_rate * corrected_m_weights / (np.sqrt(corrected_v_weights) + self.epsilon)
        layer.biases -= self.learning_rate * corrected_m_biases / (np.sqrt(corrected_v_biases) + self.epsilon)
SUPPORTED_OPTIMIZERS = {'sgd': sgd, 'sgd_momentum':sgd_momentum, 'adam': adam}
def create_optimizer(name, **kwargs):
    name = validate_optimizer(name)
    return SUPPORTED_OPTIMIZERS[name](**kwargs)