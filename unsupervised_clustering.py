import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


from sklearn.preprocessing import StandardScaler
from sklearn.cluster import k_means, KMeans
from sklearn.decomposition import PCA


# loading dataset
data = pd.read_csv("Telco-Customer-Churn.csv")

# drop target variable and customer id
data = data.drop(["Churn","customerID"],axis=1)

# cleaning data and handling missing values
data[data["TotalCharges"]==" "].shape
data["TotalCharges"] = data["TotalCharges"].replace(" ",np.nan)
data["TotalCharges"] = pd.to_numeric(data["TotalCharges"],errors="coerce")
data = data.dropna(subset=["TotalCharges"])


# Encode binary category variables which have two categories like yes or no, male or female
binary_cols = ["gender","Partner","Dependents","PhoneService","PaperlessBilling"]
for col in binary_cols:
    data[col] = data[col].map({"Yes":1, "No":0,"Male":1,"Female":0})

#finding multi-category columns
cat_cols = data.select_dtypes(include=["object",'string']).columns
data = pd.get_dummies(data,columns=cat_cols,drop_first=True)

#scaling the data
scaler = StandardScaler()
scaled_data = scaler.fit_transform(data)

# using Elbow method to find best k
inertia = []

for k in range(1,11):
    kmeans_temp = KMeans(n_clusters=k,random_state=42)
    kmeans_temp.fit(scaled_data)
    inertia.append(kmeans_temp.inertia_)
plt.plot(range(1, 11), inertia, marker='s')
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Inertia (sum of squared distances)")
plt.title("Elbow Method")
plt.show()

# apply kmeans = 4
kmeans = KMeans(n_clusters=4,random_state=42)
#assign clusters
data["Cluster"] = kmeans.fit_predict(scaled_data)
print(data["Cluster"].value_counts())

# PCA for Visualization
pca = PCA(n_components=2)
pca_data = pca.fit_transform(scaled_data)

pca_df = pd.DataFrame(pca_data,columns=["PC1","PC2"])
pca_df["Cluster"] = data["Cluster"]

plt.figure(figsize=(8,6))
sns.scatterplot(
    x="PC1",
    y ="PC2",
    hue = "Cluster",
    data=pca_df,
    palette="Set1"
)
plt.title("Customer Segmentation using kmeans")
plt.show()

# cluster interpretation
cluster_summary = data.groupby("Cluster").mean()

print(cluster_summary)

data.to_csv("preprocessed_clustered_data.csv", index=False)