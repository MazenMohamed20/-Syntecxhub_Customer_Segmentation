<p align="center">
  <img src="https://raw.githubusercontent.com/MazenMohamed20/MazenMohamed20/main/assets/25-repo-customer-segmentation.png" alt="customer-segmentation" width="100%">
</p>

# Customer Segmentation with K-Means

Group 200 mall customers into five segments by age, annual income and spending score.

This is an unsupervised-learning project from the SyntecxHub data science track (Task 3). It is a learning project on a small public dataset.

## What it does

`main.py` loads the Mall Customers dataset, standardises `Age`, `Annual Income (k$)` and `Spending Score (1-100)`, runs the elbow method over k = 1 to 10, fits K-Means with k = 5, profiles each cluster, plots the segments with their centroids, and saves the labelled data to `Customer_Segmentation_Result.csv`.

The elbow plot code is present but commented out in the script, so the choice of k = 5 is the author's reading of that plot, not something the script prints.

## Results

Cluster quality on the scaled features (re-running `main.py` on the included data reproduces these):

| Metric | Value |
| --- | --- |
| Silhouette score | 0.4085 |
| Davies-Bouldin index | 0.8890 |
| Calinski-Harabasz index | 123.4187 |

Cluster profiles (means). The segment names are the author's interpretation, not model output. Cluster numbering can differ between scikit-learn versions.

| Cluster | Segment | Avg. age | Avg. income (k$) | Avg. spending score |
| --- | --- | --- | --- | --- |
| 0 | Older, moderate spenders | 55.3 | 47.6 | 41.7 |
| 1 | High income, high spending | 32.9 | 86.1 | 81.5 |
| 2 | Young, low income, high spending | 25.8 | 26.1 | 74.9 |
| 3 | Young, mid income, moderate spending | 26.7 | 54.3 | 40.9 |
| 4 | High income, low spending | 44.4 | 89.8 | 18.5 |

Two PDF reports with the plots and the business write-up are in the repository: `Customer_Segmentation_Report_1.pdf` and `Customer_Segmentation_Report_2.pdf`.

## Stack

Python, pandas, NumPy, scikit-learn, matplotlib.

## Repository layout

```
main.py                              full pipeline
Mall_Customers.csv                   input data (200 customers)
Customer_Segmentation_Result.csv     data with the assigned cluster
Customer_Segmentation_Report_1.pdf   report
Customer_Segmentation_Report_2.pdf   report
requirements.txt
```

## Run it locally

```bash
git clone https://github.com/MazenMohamed20/-Syntecxhub_Customer_Segmentation.git
cd -Syntecxhub_Customer_Segmentation
pip install -r requirements.txt
```

`main.py` reads the data from an absolute Windows path on the author's machine (`E:\SYNTECXHUB\...`). Change that line to `Mall_Customers.csv` before running, then:

```bash
python main.py
```

The script opens matplotlib windows, so it needs a display.

## Limitations

- 200 rows and three features. K-Means assumes roughly round clusters and the silhouette score of about 0.41 is moderate, not strong.
- No stability check across seeds or values of k beyond the elbow method.
- Hardcoded local path (see above).

## Author

Mazen Mohamed Fayez, [@MazenMohamed20](https://github.com/MazenMohamed20)


