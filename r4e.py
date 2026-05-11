# 5.	A data scientist wants to compare the performance of KNN and Logistic Regression classifiers on the Iris dataset.
# Implement both models and generate confusion matrices for comparison.
# Import libraries
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import confusion_matrix, accuracy_score

# Load Iris dataset
iris = load_iris()

# Features and target
X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# KNN Classifier
# -----------------------------
knn = KNeighborsClassifier(n_neighbors=3)

# Train KNN model
knn.fit(X_train, y_train)

# Predict using KNN
knn_pred = knn.predict(X_test)

# KNN confusion matrix
knn_cm = confusion_matrix(y_test, knn_pred)

# KNN accuracy
knn_accuracy = accuracy_score(y_test, knn_pred)

# -----------------------------
# Logistic Regression Classifier
# -----------------------------
lr = LogisticRegression(max_iter=200)

# Train Logistic Regression model
lr.fit(X_train, y_train)

# Predict using Logistic Regression
lr_pred = lr.predict(X_test)

# Logistic Regression confusion matrix
lr_cm = confusion_matrix(y_test, lr_pred)

# Logistic Regression accuracy
lr_accuracy = accuracy_score(y_test, lr_pred)

# -----------------------------
# Display Results
# -----------------------------
print("KNN Confusion Matrix:")
print(knn_cm)

print("\nKNN Accuracy:", knn_accuracy)

print("\n--------------------------------")

print("\nLogistic Regression Confusion Matrix:")
print(lr_cm)

print("\nLogistic Regression Accuracy:", lr_accuracy)