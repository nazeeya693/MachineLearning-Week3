
# Step 1: Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Step 2: Load the Dataset
df = pd.read_csv("Mall_Customers.csv")

print("Dataset Shape:", df.shape)
print(df.head())
df.info()

# Step 3: Select Features
X = df[['Annual Income (k$)', 'Spending Score (1-100)']].values
print("Selected Features:")
print(X[:5])

# Step 4: Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("Scaled Mean:", X_scaled.mean(axis=0))
print("Scaled Std:", X_scaled.std(axis=0))

# Step 5: Train K-Means Model
kmeans = KMeans(
    n_clusters=5,
    init='k-means++',
    n_init=10,
    random_state=42
)

clusters = kmeans.fit_predict(X_scaled)

# Step 6: Assign Cluster Labels
df['Cluster'] = clusters

print("Cluster Counts:")
print(df['Cluster'].value_counts())

# Step 7: Visualize Clusters
plt.figure(figsize=(8, 5))
plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=clusters,
    cmap='rainbow'
)
plt.xlabel('Annual Income')
plt.ylabel('Spending Score')
plt.title('Customer Segmentation using K-Means')
plt.colorbar(label='Cluster')
plt.show()

# Step 8: Evaluate Model
score = silhouette_score(X_scaled, clusters)
print("Silhouette Score:", score)

# Step 9: Cluster Summary
cluster_summary = df.groupby('Cluster')[
    ['Annual Income (k$)', 'Spending Score (1-100)']
].mean()

print("Cluster Summary:")
print(cluster_summary)

