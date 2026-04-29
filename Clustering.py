
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

data=pd.read_csv(r"C:\Python_Projects\Clustering-Assignment\archive\Mall_Customers.csv",usecols=['Age','Annual Income (k$)','Spending Score (1-100)'])

X=data[['Age','Annual Income (k$)','Spending Score (1-100)']]
#printing Missing values
print(data.isnull().sum())

scaler=StandardScaler()
X=scaler.fit_transform(X)




# =========================
# 2) Choosing k — Elbow Method (Inertia)
# =========================
inertias = []
K = range(1, 11)

for k in K:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X)
    inertias.append(km.inertia_)

plt.figure()
plt.plot(list(K), inertias, marker="o")
plt.title("Elbow Method (Inertia)")
plt.xlabel("k")
plt.ylabel("Inertia")
plt.show()


# =========================
# 3) Choosing k — Silhouette Score
# =========================
scores = []
K2 = range(2, 11)

for k in K2:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X)
    scores.append(silhouette_score(X, labels))

plt.figure()
plt.plot(list(K2), scores, marker="o")
plt.title("Silhouette Score vs K")
plt.xlabel("k")
plt.ylabel("Silhouette Score")
plt.show()


# The elbow method shows a noticeable bend around k=5–6.
# The silhouette score is highest at k=6 (~0.43).
# Therefore, k=6 is selected as the optimal number of clusters.
k = 6

# Train final K-Means model with the chosen k
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X)

data["Cluster"] = clusters

# Convert centroids back to original feature scale
centers_scaled = kmeans.cluster_centers_
centers_original = scaler.inverse_transform(centers_scaled)

plt.figure(figsize=(8, 6))

plt.scatter(
    data["Annual Income (k$)"],
    data["Spending Score (1-100)"],
    c=data["Cluster"]
)

# Plot centroids
plt.scatter(
    centers_original[:, 1],   # Annual Income
    centers_original[:, 2],   # Spending Score
    marker="X",
    s=300
)

plt.title(f"Mall Customer Segmentation (K-Means, k={k})")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.show()
    