import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

dataset = pd.read_csv("/Users/naveenkumar/Desktop/test_YCcRUnU.csv")
x = dataset.iloc[:, :-1].values
y = dataset.iloc[:, -1].values

from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.25, random_state = 0)
print(x_train)
print(y_train)
