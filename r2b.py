# 2.	A healthcare organization collected patient records to classify whether a patient has diabetes or not.
# Develop a Logistic Regression model using Python and display the predicted output for the testing dataset.

# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Load dataset
data = pd.read_csv("diabetes_data.csv")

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

# Predict testing data
y_pred = model.predict(X_test)

# Display predicted output
print("\nPredicted Output:")
print(y_pred)

# Display actual output
print("\nActual Output:")
print(y_test.values)