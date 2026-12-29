import numpy as np
class Relu:
    def forward(self, inputs):
        self.inputs=np.array(inputs)
        self.output = np.maximum(0, self.inputs)
        return self.output
<<<<<<< HEAD
    def backward(self, dvalues):
        self.dinputs = dvalues * (self.inputs > 0)
        return self.dinputs
=======
    def backward(self,gradient):
        return gradient*(self.inputs>0)
>>>>>>> 1a3286d9cf1f4e49850aa7f188b728eed19190ad
class Softmax:
    def forward(self,inputs):
        self.inputs=np.array(inputs)
        exp_values=np.exp(self.inputs-np.max(self.inputs, axis=1, keepdims=True))
        probabilities= exp_values/np.sum(exp_values,axis=1,keepdims=True)
        self.output=probabilities
        return self.output 
<<<<<<< HEAD
    def backward(self, dvalues):
        self.dinputs = self.output * (dvalues - np.sum(dvalues * self.output, axis = 1, keepdims = True))
        return self.dinputs
=======
    def backward(self,gradient):
        weighted=np.sum(gradient*self.output,axis=1,keepdims=True)
        return self.output*(gradient-weighted)
>>>>>>> 1a3286d9cf1f4e49850aa7f188b728eed19190ad
class Sigmoid:
    def forward(self,inputs):
        self.inputs=np.array(inputs)
        worked_values=np.exp(-self.inputs)+1
        self.output=np.reciprocal(worked_values)
        return self.output
<<<<<<< HEAD
    def backward(self, dvalues):
        self.dinputs = dvalues * self.output * (1 - self.output)
        return self.dinputs
=======
    def backward(self,gradient):
        o=self.output*(1-self.output)
        return gradient*o
>>>>>>> 1a3286d9cf1f4e49850aa7f188b728eed19190ad
class Tanh:
    def forward(self,inputs):
        self.inputs=np.array(inputs)
        self.output=np.tanh(self.inputs)
        return self.output
<<<<<<< HEAD
    def backward(self, dvalues):
        self.dinputs = dvalues * (1 - self.output ** 2)
        return self.dinputs
=======
    def backward(self,gradient):
        return gradient*(1-self.output**2)
>>>>>>> 1a3286d9cf1f4e49850aa7f188b728eed19190ad
class Swish:
    def __init__(self):
        self.sigmoid=Sigmoid()
    def forward(self,inputs):
        self.inputs=np.array(inputs)
        self.output=self.inputs*self.sigmoid.forward(self.inputs)
        return self.output
<<<<<<< HEAD
    def backward(self, dvalues):
        x = self.sigmoid.output
        self.dinputs = dvalues * (x + self.inputs * x * (1 - x))
        return self.dinputs
=======
    def backward(self,gradient):
        return gradient*(self.sigmoid.forward(self.inputs)+self.output*(1-self.sigmoid.forward(self.inputs)))
>>>>>>> 1a3286d9cf1f4e49850aa7f188b728eed19190ad
class Linear:
    def forward(self,inputs):
        self.inputs=np.array(inputs)
        self.output=self.inputs
        return self.output
<<<<<<< HEAD
    def backward(self, dvalues):
        self.dinputs = dvalues
        return self.dinputs
=======
    def backward(self,gradient):
        return gradient
>>>>>>> 1a3286d9cf1f4e49850aa7f188b728eed19190ad
