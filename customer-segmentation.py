import pandas as pd
from sklearn.cluster import KMeans

# Sample dataset
data = {
    "Annual_Income": [15, 16, 17, 18, 19, 60, 62, 65, 70],
    "Spending_Score": [39, 40, 42, 43, 44, 80, 82, 85, 90]
}

df = pd.DataFrame(data)

# KMeans clustering
kmeans = KMeans(n_clusters=2, random_state=42)
df["Cluster"] = kmeans.fit_predict(df)

print("Customer Segmentation Result:")
print(df)
