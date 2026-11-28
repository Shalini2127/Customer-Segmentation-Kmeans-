# Customer Segmentation Using K-Means Clustering

## Overview
This Python mini project groups customers with similar characteristics using K-Means clustering. It uses age, annual income, monthly visit frequency, and average spending.

## Technologies
- Python
- Pandas and NumPy
- Matplotlib
- Scikit-learn
- K-Means Clustering

## Files
- `customers.csv` — illustrative dataset containing 200 customer records
- `customer_segmentation.py` — main source code
- `requirements.txt` — required Python packages
- `Project_Report.txt` — project report
- `outputs/` — generated graphs and result CSV files

## Run the project
1. Install Python 3.10 or later.
2. Open a terminal in this folder.
3. Install packages: `pip install -r requirements.txt`
4. Run: `python customer_segmentation.py`

## Outputs
The program creates an `outputs` folder with the elbow-method graph, customer-segment graph, cluster profile, and customer records with cluster labels.

## Method
Load data → select features → standardize data → inspect elbow curve → apply K-Means with five clusters → evaluate using silhouette score → save results.

## Note
The included dataset is synthetic and intended for academic demonstration only. Cluster numbers are labels, not rankings.
