
# Confusion Matrix Implementation

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score, classification_report

# Step 1: Load dataset
data = pd.read_csv("data.csv")

# Step 2: Remove unnecessary columns
data = data.drop(columns=["id", "Unnamed: 32"], errors="ignore")

# Step 3: Separate input and output
X = data.drop("diagnosis", axis=1)
y = data["diagnosis"]

# Step 4: Convert diagnosis into numerical values
y = y.map({"M": 1, "B": 0})

# Step 5: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 6: Standardize the data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Step 7: Train classification model
model = LogisticRegression(max_iter=5000)
model.fit(X_train, y_train)

# Step 8: Predict test data
y_pred = model.predict(X_test)

# Step 9: Generate confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("Confusion Matrix:")
print(cm)

# Step 10: Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:", accuracy * 100, "%")

# Step 11: Display classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Step 12: Visualize confusion matrix
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Benign", "Malignant"],
            yticklabels=["Benign", "Malignant"])

plt.xlabel("Predicted Values")
plt.ylabel("Actual Values")
plt.title("Confusion Matrix")
plt.show()
