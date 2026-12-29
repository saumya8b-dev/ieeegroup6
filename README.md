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
```layers.py``` is the name of the file which manages layers of the neural network.

#### Optimizers
#### Losses 
#### Activations

### Usage

Import the module ```neuralpy``` in your file to use the functionalities of the module.

```python
import neuralpy
```

Create a Neural Network model from the neuralpy module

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
where the ```**