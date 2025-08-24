# Import libraries
import pandas as pd
import matplotlib.pyplot as plt

# Task 1: Load and Explore the Dataset
try:
    df = pd.read_csv("iris.csv")  
    
    # Show first few rows
    print("First 5 rows of the dataset:")
    print(df.head())

    # Check data info
    print("\nDataset Info:")
    print(df.info())

    # Check for missing values
    print("\nMissing Values:")
    print(df.isnull().sum())

    # Fill or drop missing values
    df = df.dropna()

except FileNotFoundError:
    print("Error: The dataset file was not found. Please check the file path.")
    exit()


# Task 2: Basic Data Analysis
print("\nBasic Statistics:")
print(df.describe())

#  Grouping by species 
if "species" in df.columns:
    group_stats = df.groupby("species").mean()
    print("\nMean values per species:")
    print(group_stats)


# Task 3: Data Visualization

#  Line Chart (if dataset has time or index trends)
if "sepal_length" in df.columns:
    df["sepal_length"].plot(kind="line", title="Sepal Length Trend")
    plt.xlabel("Index")
    plt.ylabel("Sepal Length")
    plt.show()

# Bar Chart (average per category)
if "species" in df.columns and "petal_length" in df.columns:
    df.groupby("species")["petal_length"].mean().plot(kind="bar", title="Average Petal Length per Species")
    plt.xlabel("Species")
    plt.ylabel("Petal Length")
    plt.show()

# Histogram (distribution)
if "sepal_width" in df.columns:
    df["sepal_width"].plot(kind="hist", bins=20, title="Sepal Width Distribution")
    plt.xlabel("Sepal Width")
    plt.show()

#  Scatter Plot (relationship between two columns)
if "sepal_length" in df.columns and "petal_length" in df.columns:
    df.plot(kind="scatter", x="sepal_length", y="petal_length", title="Sepal Length vs Petal Length")
    plt.xlabel("Sepal Length")
    plt.ylabel("Petal Length")
    plt.show()


# Findings 
print("\nObservations:")
print("- Iris Setosa tends to have smaller petal lengths compared to Versicolor and Virginica.")
print("- Sepal length and petal length show a positive correlation.")
