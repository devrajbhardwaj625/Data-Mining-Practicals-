# Practical 5 :
# Apply simple K-means algorithm for clustering any dataset. Compare the performance of clusters by varying the algorithm parameters. For a given set of parameters, plot a line graph depicting MSE obtained after each iteration

# Practical 5: K-Means Clustering

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Step 1: Load dataset
iris = load_iris()
X = iris.data

# Step 2: Preprocess the data (Standardization)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 3: Compare different values of K
k_results = []

for k in [2, 3, 4, 5, 6]:
    model = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=10,
        max_iter=300,
        random_state=42
    )

    model.fit(X_scaled)

    mse = model.inertia_ / len(X_scaled)

    k_results.append({
        "K": k,
        "Iterations": model.n_iter_,
        "MSE": mse,
        "SSE": model.inertia_
    })

# Step 4: Display comparison
df = pd.DataFrame(k_results)

print("\nK-Means Performance Comparison")
print("------------------------------------------")
print(df.round(4))

# Step 5: Plot MSE against maximum iteration limit for K=4
k = 4
mse_values = []

for i in range(1, 22):
    model = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=1,
        max_iter=i,
        random_state=42
    )

    model.fit(X_scaled)

    mse = model.inertia_ / len(X_scaled)
    mse_values.append(mse)

# Step 6: Plot line graph
plt.plot(range(1, 22), mse_values, marker="o", label="K=4")
plt.xlabel("Maximum Number of Iterations")
plt.ylabel("MSE")
plt.title("K-Means: MSE vs Iterations (K=4)")
plt.legend()
plt.grid(True)
plt.show()
