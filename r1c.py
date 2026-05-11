# 3.	An online shopping company collected customer purchase history data to predict buying behavior.
# Write a Python script to perform train-test splitting and explain the importance of using random_state during dataset division.


# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split

# Load dataset
data = pd.read_csv("customer_data.csv")

# Display dataset
print("Original Dataset:")
print(data)

# Separate features and target
X = data.iloc[:, :-1]
y = data.iloc[:, -1]

# Split dataset into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Display dimensions
print("\nTraining Data Shape:")
print(X_train.shape)

print("\nTesting Data Shape:")
print(X_test.shape)

# Display sample records
print("\nTraining Data Sample:")
print(X_train.head())

print("\nTesting Data Sample:")
print(X_test.head())