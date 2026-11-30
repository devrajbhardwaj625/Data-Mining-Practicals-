# pip install pandas numpy

# Import required libraries
import pandas as pd
import numpy as np

# Step 1: Create a small dataset for data cleaning

data = {
    "Name": ["Train", "Aeroplane", "Yacht", "Car", "Cycle"],
    "Company": ["Mitsubishi", "Airbus", "Benetti", "Toyota", "Hero"],
    "Age": [34, 7, np.nan, 89, 49],
    "Marks": [57, 84, 67, np.nan, 105],
    "Fuel Type": ["electric", "aviation fuel", "diesel", "electric", "unknown"],
}

df = pd.DataFrame(data)

print("=== ORIGINAL DATASET ===")
print(df)

# ------------------------------------------------

# Step 2: Check missing values

print("\n=== MISSING VALUES ===")
print(df.isnull().sum())

print("\n=== TOTAL MISSING VALUES ===")
print(df.isnull().sum().sum())

# ------------------------------------------------

# Step 3: Handle missing values

# Replace missing Age with mean age
df["Age"] = df["Age"].fillna(df["Age"].mean())

# Replace missing Marks with mean marks
df["Marks"] = df["Marks"].fillna(df["Marks"].mean())

# Round values to 1 decimal place
df["Age"] = df["Age"].round(1)
df["Marks"] = df["Marks"].round(1)

print("\n=== DATASET AFTER HANDLING MISSING VALUES ===")
print(df)

# ------------------------------------------------

# Step 4: Handle inconsistent values

# Convert Fuel Type values into a consistent format
df["Fuel Type"] = df["Fuel Type"].replace(
    {
        "electric": "Electric",
        "aviation fuel": "Aviation Fuel",
        "diesel": "Diesel",
        "unknown": np.nan
    }
)

# Fill unknown Fuel Type with the mode
df["Fuel Type"] = df["Fuel Type"].fillna(df["Fuel Type"].mode()[0])

print("\n=== DATASET AFTER HANDLING INCONSISTENT VALUES ===")
print(df)

# ------------------------------------------------

# Step 5: Handle outliers

# Use IQR method to detect outliers in Age
Q1 = df["Age"].quantile(0.25)
Q3 = df["Age"].quantile(0.75)

print("\nQ1:")
print(Q1)

print("\nQ3:")
print(Q3)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

print("\n=== AGE OUTLIER LIMITS ===")
print("Lower Limit:", lower_limit)
print("Upper Limit:", upper_limit)

# Remove rows containing Age outliers
df = df[(df["Age"] >= lower_limit) & (df["Age"] <= upper_limit)]

print("\n=== DATASET AFTER OUTLIER REMOVAL ===")
print(df)

# ------------------------------------------------

# Step 6: Validation rules

# Rule 1: Vehicle age should be between 0 and 100 years
df = df[(df["Age"] >= 0) & (df["Age"] <= 100)]

# Rule 2: Marks should be between 0 and 100
df = df[(df["Marks"] >= 0) & (df["Marks"] <= 100)]

# Rule 3: Fuel Type should be one of the valid fuel categories
df = df[df["Fuel Type"].isin(
    ["Electric", "Aviation Fuel", "Diesel", "Petrol"]
)]

# ------------------------------------------------

# Step 7: Display final cleaned dataset

print("\n=== FINAL CLEANED DATASET ===")
print(df)

# ------------------------------------------------

# Step 8: Final validation checks

print("\n=== FINAL VALIDATION CHECK ===")

print("Missing values:", df.isnull().sum().sum())
print("Duplicate rows:", df.duplicated().sum())

print("Age valid:", df["Age"].between(0, 100).all())
print("Marks valid:", df["Marks"].between(0, 100).all())

print("Fuel Type valid:", df["Fuel Type"].isin(
    ["Electric", "Aviation Fuel", "Diesel", "Petrol"]
).all())
