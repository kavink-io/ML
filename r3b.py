# 2.	A fraud detection system has been trained using customer transaction data.
# Implement a classifier in Python and compare training accuracy and testing accuracy to identify overfitting or underfitting.
# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("fraud_data.csv")

# Display dataset
print("Dataset:")
print(data)

# Separate features and target
X = data.iloc[:, :-1]
y = data.iloc[:, -1]

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Create classifier
model = LogisticRegression()

# Train model
model.fit(X_train, y_train)

# Predict training data
train_pred = model.predict(X_train)

# Predict testing data
test_pred = model.predict(X_test)

# Calculate accuracies
train_accuracy = accuracy_score(y_train, train_pred)
test_accuracy = accuracy_score(y_test, test_pred)

# Display accuracies
print("\nTraining Accuracy:", train_accuracy)
print("Testing Accuracy :", test_accuracy)

# Identify overfitting or underfitting
if train_accuracy > test_accuracy:
    print("\nModel may be Overfitting")
elif train_accuracy < test_accuracy:
    print("\nModel may be Underfitting")
else:
    print("\nModel performance is Balanced")