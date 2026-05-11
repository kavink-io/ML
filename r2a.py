# 1.	A bank wants to predict whether a customer is eligible for a loan based on income, credit score, and repayment history.
# Write a Python program to implement Logistic Regression for loan approval prediction and evaluate the model accuracy.


import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

data = pd.read_csv("loan_data.csv")

X = data.iloc[:,:-1]
y = data.iloc[:,-1]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Predicted output: ")
print(y_pred)

accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy: ", accuracy)