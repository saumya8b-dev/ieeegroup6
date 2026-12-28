'''Loss functions- MSE, RMSE, MAE and Categorical Cross Entropy'''
import numpy as np
class Loss:
    '''base class for all subclasses'''
    def check_inputs(self,prediction,true_values):
        '''converts prediction, true_values into array forms and checks them and raises value error for different shapes'''
        self.prediction= np.asarray(prediction,dtype=float)
        self.true_values=np.asarray(true_values,dtype=float)
        if np.shape(self.prediction)!=np.shape(self.true_values):
            raise ValueError(f"shape mismatch: {self.prediction.shape=},{self.true_values.shape=}")
    def forward(self,prediction,true_values):
        '''to return the loss as a single value and raise error if forward from the subclass not called'''
        raise NotImplementedError("Subclass must implement forward()")
    def backward(self):
        '''to return gradient of the loss in the same shape as prediction wrt prediction'''
        raise NotImplementedError("subclass must implement backward()")

class MSE(Loss):

    def forward(self,prediction, true_values):
        '''forward propagation - gives error in one value'''
        self.check_inputs(prediction,true_values)
        self.error= np.mean(np.subtract(self.true_values,self.prediction)**2)
        return self.error
    def backward(self):
        '''backward propagation- gives gradient with same shape as of prediction
            forward() should be called first'''
        gradient= np.subtract(self.prediction,self.true_values)*2/len(self.prediction.reshape(-1,))
        return gradient
    
class RMSE(Loss):
    def forward(self,prediction, true_values):
        '''forward propagation - gives error in one value'''
        self.check_inputs(prediction, true_values)
        self.error= np.mean(np.subtract(self.true_values,self.prediction)**2)**0.5
        return self.error
    def backward(self):
        '''backward propagation- gives gradient with same shape as of prediction
            forward() should be called first'''
        if self.error==0:
            return np.zeros(np.shape(self.prediction))
        gradient=np.subtract(self.prediction,self.true_values)/(len(self.prediction.reshape(-1,))*(self.error))
        return gradient
    
class MAE(Loss):
    def forward(self,prediction, true_values):
        '''forward propagation - gives error in one value'''
        self.check_inputs(prediction, true_values)
        self.error=np.mean(np.abs(self.prediction-self.true_values))
        return self.error
    def backward(self):
        '''backward propagation- gives gradient with same shape as of prediction
            forward() should be called first'''
        gradient=np.sign(np.subtract(self.prediction,self.true_values))/len(self.prediction.reshape(-1,))
        return gradient

class CategoricalCrossEntropy(Loss):
    def forward(self,prediction, true_values):
        '''forward propagation - gives error in one value'''
        self.check_inputs(prediction,true_values)
        if self.prediction.ndim!=2:
            raise ValueError("inputs must be 2D")
        self.clipped=np.clip(self.prediction,1e-7,1-1e-7)
        self.error=-np.sum(self.true_values*np.log(self.clipped))/len(self.prediction)
        return self.error
    def backward(self):
        '''backward propagation- gives gradient with same shape as of prediction
            forward() should be called first'''
        gradient= -(self.true_values/self.clipped)/len(self.prediction)
        return gradient
