# 4.	A college administration wants to predict student pass or fail status based on attendance and internal marks.
# Write a Python script to train and test a Logistic Regression classifier and display classification accuracy.


# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("student_result_data.csv")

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

# Train the model
model.fit(X_train, y_train)

# Predict testing data
y_pred = model.predict(X_test)

# Display predicted values
print("\nPredicted Output:")
print(y_pred)

# Display actual values
print("\nActual Output:")
print(y_test.values)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nClassification Accuracy:", accuracy)