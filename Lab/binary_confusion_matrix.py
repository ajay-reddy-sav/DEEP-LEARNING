
# Binary Confusion Matrix

from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
import matplotlib.pyplot as plt
import seaborn as sns

# Actual values
actual = [1, 0, 1, 1, 0, 0, 1, 0, 1, 0]

# Predicted values
predicted = [1, 0, 1, 0, 0, 1, 1, 0, 1, 0]

# Generate confusion matrix
cm = confusion_matrix(actual, predicted)

print("Confusion Matrix:")
print(cm)

# Calculate performance
print("\nAccuracy:", accuracy_score(actual, predicted))
print("Precision:", precision_score(actual, predicted))
print("Recall:", recall_score(actual, predicted))
print("F1 Score:", f1_score(actual, predicted))

# Display confusion matrix
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Negative", "Positive"],
            yticklabels=["Negative", "Positive"])

plt.xlabel("Predicted Values")
plt.ylabel("Actual Values")
plt.title("Binary Confusion Matrix")
plt.show()
