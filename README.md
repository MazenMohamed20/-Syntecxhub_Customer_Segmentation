# 🛍️ Customer Segmentation Using K-Means Clustering

![Python](https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge\&logo=python)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Clustering-orange?style=for-the-badge\&logo=scikit-learn)
![Status](https://img.shields.io/badge/Status-Complete-success?style=for-the-badge)
![Clusters](https://img.shields.io/badge/Optimal%20K-5-brightgreen?style=for-the-badge)

> Customer segmentation using **K-Means Clustering** based on customer age, annual income, and spending behavior.
>
> Built as part of the **SyntecxHub Data Science Track — Task 3**.

---

## 📌 Project Overview

This project applies **K-Means Clustering** to group mall customers into meaningful segments based on their demographic and spending characteristics.

The goal is to identify customer groups and provide actionable marketing recommendations that help businesses improve targeting, engagement, and revenue generation.

| Metric                      | Value                  |
| --------------------------- | ---------------------- |
| **Algorithm**               | K-Means Clustering     |
| **Optimal K**               | 5                      |
| **Silhouette Score**        | 0.4085                 |
| **Davies-Bouldin Score**    | 0.8890                 |
| **Calinski-Harabasz Score** | 123.4187               |
| **Dataset**                 | Mall Customers Dataset |
| **Samples**                 | 200 Customers          |

---

## 📂 Project Structure

```text
Customer-Segmentation-KMeans/
│
├── Mall_Customers.csv
├── Customer_Segmentation_Result.csv
├── customer_segmentation.py
├── Customer_Segmentation_Report.pdf
├── images/
│   ├── elbow_method.png
│   └── customer_segments.png
│
└── README.md
```

---

## 🔄 Pipeline

```text
Load Dataset
      ↓
Select Features
      ↓
Feature Scaling
      ↓
Elbow Method
      ↓
K-Means Clustering
      ↓
Cluster Visualization
      ↓
Cluster Profiling
      ↓
Model Evaluation
      ↓
Business Recommendations
```

---

## ⚙️ Methodology

### 1. Load Dataset

```python
data = pd.read_csv("Mall_Customers.csv")
```

### 2. Select Features

```python
features = data[
    ['Age',
     'Annual Income (k$)',
     'Spending Score (1-100)']
]
```

### 3. Feature Scaling

```python
scaler = StandardScaler()
x = scaler.fit_transform(features)
```

### 4. Determine Optimal K

The Elbow Method was used to identify the optimal number of clusters.

```python
for i in range(1,11):
    kmeans = KMeans(
        n_clusters=i,
        random_state=42
    )
```

Result:

```text
Optimal Number of Clusters = 5
```

### 5. Apply K-Means

```python
kmeans = KMeans(
    n_clusters=5,
    init='k-means++',
    random_state=42
)

cluster_labels = kmeans.fit_predict(x)
```

### 6. Evaluate Clustering Performance

```python
silhouette_score(x, cluster_labels)
davies_bouldin_score(x, cluster_labels)
calinski_harabasz_score(x, cluster_labels)
```

---

## 📊 Results

### Clustering Metrics

| Metric                  | Score    |
| ----------------------- | -------- |
| Silhouette Score        | 0.4085   |
| Davies-Bouldin Score    | 0.8890   |
| Calinski-Harabasz Score | 123.4187 |

### Interpretation

* Silhouette Score indicates reasonably separated clusters.
* Davies-Bouldin Index below 1 suggests compact and distinct clusters.
* Calinski-Harabasz Score confirms good cluster quality.

---

## 👥 Customer Segments

### Cluster 0 — Older Conservative Customers

* Average Age: 55.28
* Average Income: 47.62k$
* Spending Score: 41.71

### Cluster 1 — VIP Customers

* Average Age: 32.88
* Average Income: 86.10k$
* Spending Score: 81.53

### Cluster 2 — Young Active Shoppers

* Average Age: 25.77
* Average Income: 26.12k$
* Spending Score: 74.85

### Cluster 3 — Moderate Customers

* Average Age: 26.73
* Average Income: 54.31k$
* Spending Score: 40.91

### Cluster 4 — High Income, Low Spending Customers

* Average Age: 44.39
* Average Income: 89.77k$
* Spending Score: 18.48

---

## 📈 Business Insights

### VIP Customers

* Premium memberships
* Exclusive rewards
* Personalized offers

### High Income Low Spending Customers

* Targeted promotions
* Product recommendations
* Retargeting campaigns

### Young Active Shoppers

* Student discounts
* Social media campaigns
* Bundle offers

### Moderate Customers

* Loyalty programs
* Cross-selling opportunities

### Older Conservative Customers

* Family-oriented promotions
* Long-term customer retention programs

---

## 🚀 How to Run

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Customer-Segmentation-KMeans.git
cd Customer-Segmentation-KMeans
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the project

```bash
python customer_segmentation.py
```

---

## 🧰 Tech Stack

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-Learn

---

## 📊 Visualizations

* Elbow Method
* Customer Segmentation Scatter Plot
* Cluster Centroids Visualization

---

## 🔮 Future Improvements

* Apply Hierarchical Clustering
* Compare multiple clustering algorithms
* Use additional customer features
* Build an interactive dashboard using Streamlit

---

## 👤 Author

**Mazen Mohamed**

Data Science Trainee — SyntecxHub

[![GitHub](https://img.shields.io/badge/GitHub-Profile-black?style=flat\&logo=github)](https://github.com/MazenMohamed20)

---

## 📜 License

This project is open-source and available under the MIT License.
