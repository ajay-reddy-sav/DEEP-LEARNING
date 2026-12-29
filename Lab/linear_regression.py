
# Experiment 5: Linear Regression

import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# Step 1: Generate sample datase
np.random.seed(42)

X = 2 * np.random.rand(100, 1)
y = 5 + 3 * X[:, 0] + np.random.randn(100)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()


model.fit(X_train, y_train)


y_pred = model.predict(X_test)

print("Linear Regression Results")

print("Mean Absolute Error:",
      mean_absolute_error(y_test, y_pred))

print("Mean Squared Error:",
      mean_squared_error(y_test, y_pred))

print("R2 Score:",
      r2_score(y_test, y_pred))


plt.scatter(X_test, y_test, label="Actual Values")
plt.scatter(X_test, y_pred, label="Predicted Values")
plt.plot(X_test, y_pred, color="red", label="Regression Line")

plt.xlabel("Input Values")
plt.ylabel("Output Values")
plt.title("Linear Regression")
plt.legend()
plt.show()
