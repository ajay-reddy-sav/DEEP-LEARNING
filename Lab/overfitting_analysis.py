
# Experiment 4: Overfitting Analysis

import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Step 1: Load dataset
data = load_breast_cancer()

X = data.data
y = data.target

# Step 2: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Step 3: Create Decision Tree model
model = DecisionTreeClassifier(random_state=42)

# Step 4: Train the model
model.fit(X_train, y_train)

# Step 5: Predict training and testing data
train_pred = model.predict(X_train)
test_pred = model.predict(X_test)

# Step 6: Calculate accuracy
train_accuracy = accuracy_score(y_train, train_pred)
test_accuracy = accuracy_score(y_test, test_pred)

# Step 7: Display results
print("Training Accuracy:", train_accuracy * 100, "%")
print("Testing Accuracy:", test_accuracy * 100, "%")

# Step 8: Analyse overfitting
if train_accuracy > test_accuracy + 0.05:
    print("\nThe model is Overfitting.")
else:
    print("\nNo significant overfitting detected.")

# Step 9: Visualize performance
labels = ["Training Accuracy", "Testing Accuracy"]
values = [train_accuracy * 100, test_accuracy * 100]

plt.bar(labels, values)
plt.ylabel("Accuracy (%)")
plt.title("Training vs Testing Performance")
plt.ylim(0, 110)
plt.show()
