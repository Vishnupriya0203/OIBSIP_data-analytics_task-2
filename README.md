# OIBSIP_data-analytics_task-2
Customer Segmentation using K-Means Clustering | Oasis Infobyte Data Analytics Internship Task 2
---

# Customer Segmentation using K-Means Clustering

## Project Overview

This project performs **Exploratory Data Analysis (EDA)** and **Customer Segmentation** on the **iFood marketing dataset** using Python. The main objective is to analyze customer behavior and group customers into different segments based on their purchasing patterns.

The analysis uses **data visualization and machine learning techniques** to identify meaningful patterns in the data.

This project was completed as part of the **Data Analytics Internship at Oasis Infobyte**.

---

## Objectives

* To explore and understand the customer dataset
* To clean and preprocess the data
* To visualize important patterns in customer income and spending
* To perform **customer segmentation using K-Means clustering**
* To evaluate clustering performance using **Silhouette Score**

---

## Technologies Used

* **Python**
* **Jupyter Notebook**
* **Pandas** – Data manipulation
* **NumPy** – Numerical operations
* **Matplotlib** – Data visualization
* **Seaborn** – Statistical visualization
* **Scikit-learn** – Machine learning (K-Means clustering)

---

## Dataset

The dataset used in this project is **iFood Marketing Dataset** which contains customer information such as:

* Income
* Recency (last purchase)
* Spending on products (wine, meat, etc.)
* Total amount spent
* Customer demographics

---

## Project Workflow

### 1. Importing Libraries

The required Python libraries were imported for data analysis and machine learning.

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
```

---

### 2. Loading the Dataset

The dataset was loaded using Pandas.

```python
df = pd.read_csv("ifood_df.csv")
```

---

### 3. Data Exploration

Basic data exploration was performed using:

* `df.head()`
* `df.info()`
* `df.describe()`

This helped in understanding the dataset structure and variables.

---

### 4. Data Cleaning

The dataset was checked for missing and duplicate values.

```python
df.isnull().sum()
df.duplicated().sum()
df = df.drop_duplicates()
```

---

### 5. Data Visualization

#### Income Distribution

A histogram was used to analyze how income is distributed among customers.

```python
sns.histplot(df['Income'], bins=30)
```

#### Income vs Total Spending

A scatter plot was used to visualize the relationship between income and total spending.

```python
sns.scatterplot(x=df['Income'], y=df['MntTotal'])
```

---

### 6. Feature Selection

Important features were selected for clustering:

* Income
* Recency
* MntWines
* MntMeatProducts

```python
X = df[['Income', 'Recency', 'MntWines', 'MntMeatProducts']]
```

---

### 7. Data Standardization

Standardization was performed using **StandardScaler** to normalize the features.

```python
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

---

### 8. Finding Optimal Clusters (Elbow Method)

The **Elbow Method** was used to determine the optimal number of clusters.

```python
for i in range(1,11):
    kmeans = KMeans(n_clusters=i)
```

This helps in identifying the best value of **K** for clustering.

---

### 9. K-Means Clustering

The **K-Means algorithm** was applied to segment customers into clusters.

```python
kmeans = KMeans(n_clusters=4, random_state=42)
df['Cluster'] = kmeans.fit_predict(X_scaled)
```

---

### 10. Cluster Visualization

Clusters were visualized using a scatter plot.

```python
sns.scatterplot(x=df['Income'], y=df['MntTotal'], hue=df['Cluster'])
```

This visualization helps understand different customer groups based on spending behavior.

---

### 11. Cluster Evaluation

The clustering performance was evaluated using **Silhouette Score**.

```python
from sklearn.metrics import silhouette_score
silhouette_score(X_scaled, df['Cluster'])
```

---

## Key Insights

* Customers were successfully grouped into **four distinct clusters**.
* Income and product spending play an important role in segmentation.
* Clustering helps businesses understand different types of customers and target them with personalized marketing strategies.

---

## Conclusion

Customer segmentation using **K-Means clustering** provides valuable insights into customer purchasing behavior. Businesses can use these insights to improve **marketing strategies, product recommendations, and customer engagement**.

---

## Author

**Kaviya N**
MBA Student
Data Analytics Intern – **Oasis Infobyte**

---



---
