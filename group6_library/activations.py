import numpy as np
class Relu:
    def forward(self, inputs):
        self.inputs=np.array(inputs)
        self.output = np.maximum(0, self.inputs)
        return self.output
class Softmax:
    def forward(self,inputs):
        self.inputs=np.array(inputs)
        exp_values=np.exp(self.inputs-np.max(self.inputs, axis=1, keepdims=True))
        probabilities= exp_values/np.sum(exp_values,axis=1,keepdims=True)
        self.output=probabilities
        return self.output 
class Sigmoid:
    def forward(self,inputs):
        self.inputs=np.array(inputs)
        worked_values=np.exp(-self.inputs)+1
        self.output=np.reciprocal(worked_values)
        return self.output
class Tanh:
    def forward(self,inputs):
        self.inputs=np.array(inputs)
        self.output=np.tanh(self.inputs)
        return self.output
class Swish:
    def __init__(self):
        self.sigmoid=Sigmoid()
    def forward(self,inputs):
        self.inputs=np.array(inputs)
        self.output=self.inputs*self.sigmoid.forward(self.inputs)
        return self.output
class Linear:
    def forward(self,inputs):
        self.inputs=np.array(inputs)
        self.output=self.inputs
        return self.output