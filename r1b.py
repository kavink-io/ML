# 2.	A hospital wants to build a predictive model using patient medical records to identify disease risk.
# Implement a Python program to divide the dataset into training and testing sets with an 80:20 ratio and print the dataset dimensions before and after splitting.


import pandas as pd
from sklearn.model_selection import train_test_split

data = pd.read_csv("student_data.csv")

print("Original Dataset Dimension: ")
print(data.shape)

X = data.iloc[:,:-1]
y = data.iloc[:,-1]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Display dataset sizes
print("\nTraining Data Dimension:")
print(X_train.shape)

print("\nTesting Data Dimension:")
print(X_test.shape)

print("\nTraining Output Dimension: ")
print(y_train.shape)

print("\nTesting Output Dimension: ")
print(y_test.shape)