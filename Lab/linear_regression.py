
# Experiment 5: Linear Regression

import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# Step 1: Generate sample dataset
np.random.seed(42)

X = 2 * np.random.rand(100, 1)
y = 5 + 3 * X[:, 0] + np.random.randn(100)

# Step 2: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 3: Create Linear Regression model
model = LinearRegression()

# Step 4: Train model
model.fit(X_train, y_train)

# Step 5: Predict test data
y_pred = model.predict(X_test)

# Step 6: Evaluate performance
print("Linear Regression Results")

print("Mean Absolute Error:",
      mean_absolute_error(y_test, y_pred))

print("Mean Squared Error:",
      mean_squared_error(y_test, y_pred))

print("R2 Score:",
      r2_score(y_test, y_pred))

# Step 7: Display graph
plt.scatter(X_test, y_test, label="Actual Values")
plt.scatter(X_test, y_pred, label="Predicted Values")
plt.plot(X_test, y_pred, color="red", label="Regression Line")

plt.xlabel("Input Values")
plt.ylabel("Output Values")
plt.title("Linear Regression")
plt.legend()
plt.show()
