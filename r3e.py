# 5.	A retail company created a customer prediction model but observed inconsistent results during deployment.
# Implement a machine learning algorithm and analyze training and testing errors to evaluate model generalization.
# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("retail_data.csv")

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

# Create Logistic Regression model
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

# Calculate errors
training_error = 1 - train_accuracy
testing_error = 1 - test_accuracy

# Display results
print("\nTraining Accuracy:", train_accuracy)
print("Testing Accuracy :", test_accuracy)

print("\nTraining Error:", training_error)
print("Testing Error :", testing_error)

# Analyze generalization
print("\nModel Generalization Analysis:")

if training_error < testing_error:
    print("Model may be Overfitting")
elif training_error > testing_error:
    print("Model may be Underfitting")
else:
    print("Model Generalizes Well")