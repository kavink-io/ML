# 3.	An email service provider aims to detect spam emails automatically using machine learning techniques.
# Implement Logistic Regression using Scikit-learn and generate the confusion matrix for classification results.


# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score

# Load dataset
data = pd.read_csv("spam_data.csv")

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

# Display predictions
print("\nPredicted Output:")
print(y_pred)

# Generate confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

# Display accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)