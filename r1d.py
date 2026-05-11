# 4.	A university research team is analyzing placement data to predict whether students will get placed or not.
# Develop a Python program to split the dataset into training and testing sets and display sample records from both datasets.


# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split

# Load dataset
data = pd.read_csv("placement_data.csv")

# Display original dataset
print("Original Dataset:")
print(data.shape)

# Separate features and target
X = data.iloc[:, :-1]
y = data.iloc[:, -1]

# Split dataset into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Display dataset shapes
print("\nTraining Data Shape:")
print(X_train.shape)

print("\nTesting Data Shape:")
print(X_test.shape)

# Display sample records
print("\nSample Training Records:")
print(X_train.head())

print("\nSample Testing Records:")
print(X_test.head())