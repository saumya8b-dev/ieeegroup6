import pandas as pd
import neuralpy
import numpy as np

df = pd.read_csv('sample_data/california_housing_train.csv')
df.head()

df_test = pd.read_csv('sample_data/california_housing_test.csv')
df_test.head()


data = df.to_numpy(dtype=np.float64)
data_test = df_test.to_numpy(dtype=np.float64)

X_train = data[:, :-1]
y_train = data[:, -1:]  

X_test = data_test[:, :-1]
y_test = data_test[:, -1:]  


x_mean, x_std = X_train.mean(axis=0), X_train.std(axis=0)
y_mean, y_std = y_train.mean(), y_train.std()
X_train = (X_train - x_mean) / x_std
X_test = (X_test - x_mean) / x_std
y_train = (y_train - y_mean) / y_std


input_features = X_train.shape[1]
output_features = y_train.shape[1]
model = neuralpy.NeuralNetwork(
    layer_sizes = [input_features, 64, 32, output_features], 
    activations = ['relu', 'relu', 'linear'], 
    optimizer = 'adam', 
    loss = 'mse', 
    learning_rate = 0.001
)

model.train(X_train, y_train, epochs = 2000)

pred = model.predict(X_test) * y_std + y_mean   # back to dollars
mse = np.mean((pred - y_test) ** 2)
print(f'Test RMSE: {np.sqrt(mse):.0f}')
print(f'Test MAE:  {np.mean(np.abs(pred - y_test)):.0f}')
print(f'Test R^2:  {1 - mse / np.var(y_test):.3f}')

