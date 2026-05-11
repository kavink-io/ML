# 5.	A traffic monitoring department collected vehicle movement data for accident prediction analysis.
# Implement dataset splitting using Python and verify whether the training and testing ratio is maintained correctly.


# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split

# Load dataset
data = pd.read_csv("traffic_data.csv")

# Display original dataset size
print("Original Dataset Shape:")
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

# Display training and testing sizes
print("\nTraining Data Shape:")
print(X_train.shape)

print("\nTesting Data Shape:")
print(X_test.shape)

# Verify ratio
total_records = len(data)

training_ratio = len(X_train) / total_records
testing_ratio = len(X_test) / total_records

print("\nTraining Ratio:", training_ratio)
print("Testing Ratio :", testing_ratio)

# Check whether ratio is maintained
if round(training_ratio, 1) == 0.8 and round(testing_ratio, 1) == 0.2:
    print("\n80:20 ratio maintained correctly.")
else:
    print("\nRatio not maintained correctly.")