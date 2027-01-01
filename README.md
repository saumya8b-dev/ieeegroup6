# Neural Network using Numpy
```neuralpy``` is a python library written in numpy, which can make,  train and test neural networks.

### Requirements
- Python 3.8 or later
- numpy (```pip install numpy```)

### Files
This library has the following file and folder structure:

```text 
neural_network/
|
|--neuralpy/
|
|  |--__init__.py
|  |--network.py
|  |--layers.py
|  |--activation.py
|  |--losses.py
|  |--optimizers.py
|
|--examples/
|
|  |--regression_example.py
|  |--classification.example.py
|
|--README.md
|--requirements.txt

```
---
### Features and implementation

#### Layers
```layers.py``` is the name of the file in neuralpy, which creates and manages the layers of the neural network.
It accepts layers as a list or a tuple ```layer_sizes``` whose first element is the input layer and last layer is the output layer.

Layers in this file are in the form of classes defined under class ```_DenseLayer```with the following attributes:
- ```layer.weights```
- ```layer.biases```
- ```layer.activation```

and the following functions in the class ```_DenseLayer```:
- ```layer.__init___(input_size, output_size, activation)```: This function initiates a dense layer, by initiating random weights and zero biases dependent on its input size, output size and activation function. For activation functions ```relu``` and ```swish```, He initialisation is used, while for other activations, that is, ```sigmoid``` and ```softmax``` Xavier initialisation of weights is used. There is another option called ```linear``` which simply means the layer is linear and has no activation function, for which Xavier initialisation is used as well.
The choice of initialisations is as such to ensure that the signal variance remains constant, preventing vanshing (which turns all gradients to near 0) or exploding gradients (causing NaN or inf errors).

- ```layer.forward(inputs)```: This function does the first half of forward propagation, passing the input ```x``` through a linear function ```wx + b``` where w is the weight and b is the biases (in this case, w is the matrix of weights and b is the matrix of biases). It gives a pre-activation linear output ```a```.

- ```layer.backward(inputs)```: This function does the second half of backward propagation, passing the error ```dvalues``` through a function where ```dw``` is  ```inputs.T * dvalues ``` and ```db``` is basically sum of ```dvalues``` where dw is the error in weights and b is the error in biases. This function updates dw and db and returns ```dinputs``` which is ```dvalues * weights.T```.
- ```layer.layer()```: This function returns the weights and biases of the layer.

Apart from these functions, there are two other functions outside the ```_DenseLayer``` class. These are:

- ```_validate_architecture(layer_sizes, activations)```: This function validates ```layer_sizes``` and ```activations``` and raises error if anything is wrong with their types and values.
- ```create_layers(layer_sizes, activations)```: This function combines _validate_architecture and makes the required number of dense layers with activations one by one.

#### Optimizers
```optimizers.py``` is the name of the file in neuralpy, which creates the optimizer classes of the neural network, which in turn optimize the weights and biases of the neural network.
```optimizers.py``` supports three optimizers, sgd (Stochastic Gradient Descent), sgd_momentum (Stochastic Gradient Descent with momentum) and adam (Adaptive moment estimation) optimizer, with classes for each type of optimizer.
This file has two functions outside classes: 
- ```validate_optimizer```: this function validates optimizer name and checks whether it is one of the supported optimizers.
- ```create_optimizer``` : this function validates, and then creates the optimizer from the optimizer classes.
Optimiser classes and methods:


**`sgd`** steps directly against the gradient.

```
w = w - lr * g
```

**`sgd_momentum`** keeps a velocity `v`, which speeds up movement in consistent directions and damps zig-zags.

```
v = momentum * v + g
w = w - lr * v
```

**`adam`** keeps an average of gradients `m` and of squared gradients `v`, so each weight gets its own step size. `t` is the step number.

```
m = b1 * m + (1 - b1) * g
v = b2 * v + (1 - b2) * g^2
m_hat = m / (1 - b1^t)
v_hat = v / (1 - b2^t)
w = w - lr * m_hat / (sqrt(v_hat) + epsilon)
```

| Method | Description |
|---|---|
| `pre_update_params()` | Call once per training step, before updating the layers. Adam uses it to count steps. |
| `update_params(layer)` | Updates `layer.weights` and `layer.biases` from `layer.dweights` and `layer.dbiases`. |

`create_optimizer(name, **kwargs)` returns an optimizer object for the given name.

A `TypeError` is raised if the name is not a string. A `ValueError` is raised for an unknown name, a learning rate or `epsilon` that is not positive, or `momentum`, `b1` or `b2` outside `[0, 1)`.


#### Losses 
#### Activations

### Setup and Usage
Install the ```neuralpy``` package using this command:
```bash
git clone https://github.com/saumya8b-dev/ieeegroup6.git
 ```

Then, move into the directory ieeegroup6.
```bash
cd ieeegroup6
```
Now, install the module neuralpy so that it can be used as a python module.

```bash
python -m pip install .
```

Import the module ```neuralpy``` in your python file to use the functionalities of the module.

```python
import neuralpy
```

Create a Neural Network model from the neuralpy module:

```python
model = neuralpy.NeuralNetwork(
    layer_sizes = [2, 8, 1], 
    activations = ['tanh', 'sigmoid'], 
    optimizer = 'adam', 
    loss = 'mse', 
    learning_rate = 0.05
)

model.train(X, y, epochs = 500)
print(model.predict(X).round(3))
```
To use this library, there are a few simple steps:
**defining and building your model**

we can define our model as: 
```python
model = neuralpy.NeuralNetwork(
    layer_sizes, activations, optimizer, loss, **kwargs
)
```
where the ```**kwargs``` are the keyword arguments of the optimizer chosen to optimize the weights of the neural network.

### Results

#### `regression_example.py`

Test set performance on the California Housing dataset:

| Model | Test R² | Test RMSE | Test MAE |
|---|---|---|---|
| This library | 0.766 | $54,747 | $37,095 |
| scikit-learn | 0.772 | $53,979 | $35,233 |
| PyTorch | 0.777 | $53,458 | $35,726 |

All models use two hidden layers (64 and 32 units), ReLU, Adam and MSE loss. All the three libraries trained on the training set for 2,000 epochs with a learning rate of 0.01. scikit-learn used mini-batches of 64.