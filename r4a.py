# 1.	A botanist wants to classify Iris flower species automatically based on petal and sepal measurements.
# Write a Python program to train a classifier using the Iris dataset and generate the confusion matrix.
# Import libraries
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score

# Load Iris dataset
iris = load_iris()

# Features and target
X = iris.data
y = iris.target

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Create classifier
model = LogisticRegression(max_iter=200)

# Train classifier
model.fit(X_train, y_train)

# Predict testing data
y_pred = model.predict(X_test)

# Generate confusion matrix
cm = confusion_matrix(y_test, y_pred)

# Display results
print("Confusion Matrix:")
print(cm)

# Display accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)