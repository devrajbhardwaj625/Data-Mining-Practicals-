# Practical 2:
# Apply data pre-processing techniques such as standardization/normalization, transformation, 
# aggregation, discretization/binarization, sampling etc. on any dataset

# pip install pandas numpy scikit-learn

# Import required libraries
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, Binarizer

# Step 1: Create a dataset

data = {
    "Name": ["Amit", "Riya", "Rahul", "Neha", "Karan"],
    "Department": ["IT", "CS", "IT", "CS", "IT"],
    "Marks": [45, 80, 65, 90, 55],
    "Study_Hours": [2, 5, 3, 6, 4]
}

df = pd.DataFrame(data)

print("=== ORIGINAL DATASET ===")
print(df)

# ------------------------------------------------

# Step 2: Standardization

scaler = StandardScaler()
df["Marks_Standardized"] = scaler.fit_transform(
    df[["Marks"]]
).round(2)

print("\n=== AFTER STANDARDIZATION ===")
print(df[["Name", "Marks", "Marks_Standardized"]])

# ------------------------------------------------

# Step 3: Normalization

minmax = MinMaxScaler()
df["Marks_Normalized"] = minmax.fit_transform(
    df[["Marks"]]
).round(2)

print("\n=== AFTER NORMALIZATION ===")
print(df[["Name", "Marks", "Marks_Normalized"]])

# ------------------------------------------------

# Step 4: Transformation

# Apply square root transformation to Study_Hours
df["Study_Hours_Transformed"] = np.sqrt(
    df["Study_Hours"]
).round(2)

print("\n=== AFTER TRANSFORMATION ===")
print(df[["Name", "Study_Hours", "Study_Hours_Transformed"]])

# ------------------------------------------------

# Step 5: Aggregation

# Calculate average marks department-wise
aggregation = df.groupby("Department")["Marks"].mean()

print("\n=== AGGREGATION: AVERAGE MARKS BY DEPARTMENT ===")
print(aggregation)

# ------------------------------------------------

# Step 6: Discretization

# Divide marks into categories
df["Marks_Category"] = pd.cut(
    df["Marks"],
    bins=[0, 50, 75, 100],
    labels=["Low", "Medium", "High"],
    include_lowest=True
)

print("\n=== AFTER DISCRETIZATION ===")
print(df[["Name", "Marks", "Marks_Category"]])

# ------------------------------------------------

# Step 7: Binarization

# Marks of 75 or more become 1, otherwise 0
binarizer = Binarizer(threshold=75)

df["Marks_Binary"] = binarizer.fit_transform(
    df[["Marks"]]
).astype(int)

print("\n=== AFTER BINARIZATION ===")
print(df[["Name", "Marks", "Marks_Binary"]])

# ------------------------------------------------

# Step 8: Sampling

# Select 3 random rows
sample = df.sample(n=3, random_state=42)

print("\n=== RANDOM SAMPLE (3 ROWS) ===")
print(sample[["Name", "Department", "Marks", "Study_Hours"]])

# ------------------------------------------------

# Step 9: Final preprocessed dataset

print("\n=== FINAL PREPROCESSED DATASET ===")
print(df)
