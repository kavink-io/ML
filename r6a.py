# 1.	A research laboratory collected a dataset containing hundreds of features, making model training slow and complex.
# Write a Python program to preprocess the dataset and apply PCA for dimensionality reduction.
# Import libraries
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Load dataset
data = pd.read_csv("research_data.csv")

# Display original dataset
print("Original Dataset:")
print(data.head())

# Separate features and target
X = data.iloc[:, :-1]

# Display original dimensions
print("\nOriginal Shape:", X.shape)

# -----------------------------
# Data Preprocessing
# -----------------------------

# Feature Scaling
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# -----------------------------
# Apply PCA
# -----------------------------

# Reduce dimensions to 2 principal components
pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

# Display reduced dimensions
print("\nReduced Shape:", X_pca.shape)

# Display transformed dataset
print("\nPCA Transformed Data:")
print(X_pca[:5])