# Practical 6 :
# Perform density-based clustering algorithm on a downloaded dataset and evaluate the cluster quality by changing the algorithm's parameters

# Practical 6: Density-Based Clustering using DBSCAN

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score

# Step 1: Load dataset
df = pd.read_csv(
    r"C:\Users\LENOVO\Downloads\Wholesale customers data.csv"
)

print("Dataset loaded successfully!")
print("\nFirst five rows:")
print(df.head())

# Step 2: Select numerical attributes
X = df[[
    "Fresh",
    "Milk",
    "Grocery",
    "Frozen",
    "Detergents_Paper",
    "Delicassen"
]]

# Check for missing values
if X.isnull().sum().sum() > 0:
    X = X.fillna(X.median())

# Step 3: Standardize the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 4: Try different DBSCAN parameters
results = []

eps_values = [0.5, 1.0, 1.5, 2.0]
min_samples_values = [4, 5, 6, 7]

for eps in eps_values:
    for min_samples in min_samples_values:

        model = DBSCAN(
            eps=eps,
            min_samples=min_samples
        )

        labels = model.fit_predict(X_scaled)

        # Count clusters excluding noise
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)

        # Count noise points
        noise = list(labels).count(-1)

        # Calculate silhouette score excluding noise
        mask = labels != -1

        if n_clusters >= 2 and len(set(labels[mask])) >= 2:
            score = silhouette_score(
                X_scaled[mask],
                labels[mask]
            )
        else:
            score = -1

        results.append({
            "Epsilon": eps,
            "Min Samples": min_samples,
            "Clusters": n_clusters,
            "Noise Points": noise,
            "Silhouette Score": score
        })

# Step 5: Display comparison
result_df = pd.DataFrame(results)

print("\nDBSCAN Performance Comparison")
print("---------------------------------------------")
print(result_df.round(4).to_string(index=False))

# Step 6: Apply DBSCAN using selected parameters
model = DBSCAN(
    eps=1.5,
    min_samples=5
)

labels = model.fit_predict(X_scaled)

# Display final cluster information
final_clusters = len(set(labels)) - (1 if -1 in labels else 0)
final_noise = list(labels).count(-1)

print("\nFinal DBSCAN Results")
print("Number of clusters:", final_clusters)
print("Number of noise points:", final_noise)

# Step 7: Visualize clusters
plt.figure(figsize=(8, 5))

plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=labels,
    cmap="rainbow",
    s=30
)

plt.xlabel("Fresh (standardized)")
plt.ylabel("Milk (standardized)")
plt.title("DBSCAN Clustering of Wholesale Customers")

plt.colorbar(label="Cluster Label")
plt.grid(True)
plt.tight_layout()
plt.show()
