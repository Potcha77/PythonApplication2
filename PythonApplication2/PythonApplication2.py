
# Import required libraries
import pandas as pd
import matplotlib.pyplot as plt


# 1. Load the Dataset

# The Iris dataset can be downloaded from:
# https://archive.ics.uci.edu/ml/datasets/iris
# But pandas has a built-in version we can use directly.

from sklearn.datasets import load_iris

# Load the dataset
iris = load_iris()
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df["species"] = pd.Categorical.from_codes(iris.target, iris.target_names)

print("===== First 10 Rows of the Iris Dataset =====")
print(df.head(10), "\n")

# 2. Explore the Dataset

print("===== Dataset Summary =====")
print(df.info(), "\n")

print("===== Basic Statistics =====")
print(df.describe(), "\n")


# 3. Data Cleaning

# Check for missing values
print("===== Missing Values per Column =====")
print(df.isnull().sum(), "\n")

# Ensure data types are correct
print("===== Data Types =====")
print(df.dtypes, "\n")


# 4. Data Analysis

# Mean and median for each numerical column
print("===== Mean of Each Numerical Feature =====")
print(df.mean(numeric_only=True), "\n")

print("===== Median of Each Numerical Feature =====")
print(df.median(numeric_only=True), "\n")

# Correlation between numerical features
print("===== Correlation Matrix =====")
print(df.corr(numeric_only=True), "\n")

# Group by species and calculate the mean for each feature
print("===== Mean Values Grouped by Species =====")
print(df.groupby("species").mean(numeric_only=True), "\n")

# Plot Histograms for Each Numerical Feature

df.hist(figsize=(10, 8), bins=15, color="skyblue", edgecolor="black")
plt.suptitle("Histograms of Iris Dataset Features", fontsize=14)
plt.tight_layout()
plt.show()

