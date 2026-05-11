# 2.	An image processing application stores high-dimensional image feature data for object recognition.
# Implement PCA using Python and reduce the number of dimensions while preserving maximum variance.


# Import libraries
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Load dataset
data = pd.read_csv("image_features.csv")

# Display dataset
print("Original Dataset:")
print(data.head())

# Separate features and target
X = data.iloc[:, :-1]

# Display original dimensions
print("\nOriginal Shape:", X.shape)

# -----------------------------
# Feature Scaling
# -----------------------------
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# -----------------------------
# Apply PCA
# -----------------------------

# Reduce dimensions while preserving variance
pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

# Display reduced dimensions
print("\nReduced Shape:", X_pca.shape)

# Display transformed data
print("\nPCA Transformed Data:")
print(X_pca[:5])

# Display variance retained
print("\nExplained Variance Ratio:")
print(pca.explained_variance_ratio_)