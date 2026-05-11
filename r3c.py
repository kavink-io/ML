# 3.	A weather forecasting application predicts rainfall using historical climate data.
# Develop a machine learning model and calculate the percentage of misclassified samples in both training and testing datasets.
# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("weather_data.csv")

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

# Predict training and testing data
train_pred = model.predict(X_train)
test_pred = model.predict(X_test)

# Calculate accuracies
train_accuracy = accuracy_score(y_train, train_pred)
test_accuracy = accuracy_score(y_test, test_pred)

# Calculate misclassification percentages
train_error = (1 - train_accuracy) * 100
test_error = (1 - test_accuracy) * 100

# Display results
print("\nTraining Accuracy:", train_accuracy)
print("Testing Accuracy :", test_accuracy)

print("\nTraining Misclassification Percentage:", train_error, "%")
print("Testing Misclassification Percentage :", test_error, "%")