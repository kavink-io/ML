# 3.	A healthcare analytics team wants to simplify patient datasets with many correlated features.
# Develop a Python script to apply feature scaling followed by PCA and display the transformed dataset.
# Import libraries
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Load dataset
data = pd.read_csv("patient_data.csv")

# Display original dataset
print("Original Dataset:")
print(data.head())

# Separate features and target
X = data.iloc[:, :-1]

# -----------------------------
# Feature Scaling
# -----------------------------
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("\nScaled Dataset:")
print(X_scaled[:5])

# -----------------------------
# Apply PCA
# -----------------------------

# Reduce dimensions to 2 principal components
pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

# Convert transformed data into DataFrame
pca_df = pd.DataFrame(
    X_pca,
    columns=["Principal_Component_1", "Principal_Component_2"]
)

# Display transformed dataset
print("\nPCA Transformed Dataset:")
print(pca_df.head())

# Display variance retained
print("\nExplained Variance Ratio:")
print(pca.explained_variance_ratio_)