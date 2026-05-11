# 1.	A school management system has collected student academic performance data for predicting final exam results.
# Write a Python program to load the dataset and split it into 80% training data and 20% testing data using Scikit-learn. Display the size of each dataset after splitting.


# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split

# Load dataset
data = pd.read_csv("student_data.csv")

# Display original dataset
print("Original Dataset:")
print(data)

# Separate features and target
X = data.iloc[:, :-1]   # Input features
y = data.iloc[:, -1]    # Output label

# Split dataset into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Display dataset sizes
print("\nTraining Data Size:")
print(X_train.shape)

print("\nTesting Data Size:")
print(X_test.shape)