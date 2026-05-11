# 5.	A telecom company collected customer usage data to identify whether users are likely to churn.
# Implement a Logistic Regression model in Python and compare actual and predicted outputs.


# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Load dataset
data = pd.read_csv("customer_churn_data.csv")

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

# Compare actual and predicted outputs
comparison = pd.DataFrame({
    "Actual Output": y_test.values,
    "Predicted Output": y_pred
})

print("\nActual vs Predicted Outputs:")
print(comparison)