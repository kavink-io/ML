# 5.	A company wants to improve model training speed by reducing unnecessary features from the dataset.
# Implement dimensionality reduction using PCA and compare dataset dimensions before and after transformation.
# Import libraries
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Load dataset
data = pd.read_csv("company_data.csv")

# Display original dataset
print("Original Dataset:")
print(data.head())

# Separate features and target
X = data.iloc[:, :-1]

# Display original dimensions
print("\nOriginal Dataset Shape:")
print(X.shape)

# -----------------------------
# Feature Scaling
# -----------------------------
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# -----------------------------
# Apply PCA
# -----------------------------

# Reduce dimensions to 2 principal components
pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

# Display transformed dimensions
print("\nReduced Dataset Shape:")
print(X_pca.shape)

# Display transformed dataset
print("\nPCA Transformed Dataset:")
print(X_pca[:5])

# Display explained variance ratio
print("\nExplained Variance Ratio:")
print(pca.explained_variance_ratio_)