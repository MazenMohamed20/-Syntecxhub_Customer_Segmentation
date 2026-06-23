import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score , davies_bouldin_score, calinski_harabasz_score
data=pd.read_csv(r'E:\SYNTECXHUB\Task_3_Customer Segmentation\Mall_Customers.csv')
print("Dataset loaded successfully.")
#print(f"First 5 rows of the dataset:\n{data.head()}")
#print(f"\nDataset information:\n{data.info()}")
#print(f"\nDataset description:\n{data.describe()}")
#print(f"\nDataset columns:\n{data.columns.tolist()}")

features = data[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']]
#print(f"\nDataset features:\n{features}")

#print(f"\nDataset shape:\n{data.shape}") # (200, 5)

scaler = StandardScaler()
x=scaler.fit_transform(features)
print("Features standardized successfully.")

# ELBOW Method to find the optimal number of clusters
wcss = []

for i in range(1,11):
    kmeans = KMeans(n_clusters=i,
                    init='k-means++',
                    random_state=42)

    kmeans.fit(x)

    wcss.append(kmeans.inertia_)

# Plotting the Elbow Method graph
#plt.figure(figsize=(8,5))

#plt.plot(range(1,11), wcss, marker='o')

#plt.title('Elbow Method')
#plt.xlabel('Number of Clusters')
#plt.ylabel('WCSS')

#plt.show()

kmeans = KMeans(
    n_clusters=5, 
    init='k-means++', 
    random_state=42
    )
cluster_labels = kmeans.fit_predict(x)
data['Cluster'] = cluster_labels
print("KMeans clustering completed successfully.")

#print(f"\nClustered dataset:\n{data.head()}")

cluster_profiles = data.groupby('Cluster').mean(numeric_only=True)
print(f"\nCluster profiles:\n{cluster_profiles}")

# Visualizing the clusters
plt.figure(figsize=(10,6))

plt.scatter(
    data['Annual Income (k$)'],
    data['Spending Score (1-100)'],
    c=data['Cluster'],
    cmap='viridis'
)

plt.xlabel('Annual Income')
plt.ylabel('Spending Score')
plt.title('Customer Segments')

plt.show()

centroids = scaler.inverse_transform(
    kmeans.cluster_centers_
)

print(f"Centroids:\n{centroids}")

pd.set_option('display.max_columns', None)
print(cluster_profiles)

# Visualizing the clusters with centroids
plt.figure(figsize=(10,6))

plt.scatter(
    data['Annual Income (k$)'],
    data['Spending Score (1-100)'],
    c=data['Cluster'],
    cmap='viridis'
)

centroids = scaler.inverse_transform(kmeans.cluster_centers_)

plt.scatter(
    centroids[:,1],
    centroids[:,2],
    s=300,
    marker='X'
)

plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.title('Customer Segmentation using K-Means')

plt.show()

# Saving the clustered dataset to a CSV file
data.to_csv('Customer_Segmentation_Result.csv', index=False)
print("Clustered dataset saved to 'Customer_Segmentation_Result.csv'.")

# Calculating silhouette score
silhouette_avg = silhouette_score(x, cluster_labels)
print(f"Silhouette Score: {silhouette_avg:.4f}") # 0.4085

# Calculating Davies-Bouldin score
davies_bouldin_avg = davies_bouldin_score(x, cluster_labels)
print(f"Davies-Bouldin Score: {davies_bouldin_avg:.4f}") # 0.8890

# Calculating Calinski-Harabasz score
calinski_harabasz_avg = calinski_harabasz_score(x, cluster_labels)
print(f"Calinski-Harabasz Score: {calinski_harabasz_avg:.4f}") # 123.4187