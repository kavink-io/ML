# 4.	A machine learning engineer needs to visualize high-dimensional data in two dimensions for analysis.
# Write a Python program to perform PCA transformation and visualize the reduced dataset using Matplotlib.
# Import libraries
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Load dataset
data = pd.read_csv("high_dimensional_data.csv")

# Display dataset
print("Original Dataset:")
print(data.head())

# Separate features and target
X = data.iloc[:, :-1]
y = data.iloc[:, -1]

# -----------------------------
# Feature Scaling
# -----------------------------
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# -----------------------------
# Apply PCA
# -----------------------------

# Reduce dimensions to 2
pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

# Create DataFrame for transformed data
pca_df = pd.DataFrame(
    X_pca,
    columns=["Principal_Component_1", "Principal_Component_2"]
)

# Display transformed dataset
print("\nPCA Transformed Dataset:")
print(pca_df.head())

# -----------------------------
# Visualization using Matplotlib
# -----------------------------
plt.figure(figsize=(8, 6))

plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=y
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.title("PCA Visualization of High-Dimensional Data")

plt.show()