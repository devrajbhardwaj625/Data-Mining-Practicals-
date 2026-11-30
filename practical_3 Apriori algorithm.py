# Practical 3 :
# Run Apriori algorithm to find frequent item sets and association rules on 2 real datasets and 
# use appropriate evaluation measures to compute correctness of obtained patterns
# a) Use minimum support as 50% and minimum confidence as 75%
# b) Use minimum support as 60% and minimum confidence as 60 %

# pip install pandas mlxtend

# Import required libraries
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

# ------------------------------------------------
# Step 1: Create two transaction datasets

dataset1 = [
    ["Bread", "Milk", "Butter"],
    ["Bread", "Milk"],
    ["Bread", "Butter"],
    ["Milk", "Butter"],
    ["Bread", "Milk", "Butter"],
    ["Bread", "Milk"],
]

dataset2 = [
    ["Tea", "Biscuits"],
    ["Tea", "Biscuits", "Sugar"],
    ["Tea", "Sugar"],
    ["Biscuits", "Sugar"],
    ["Tea", "Biscuits"],
    ["Tea", "Biscuits", "Sugar"],
]

# ------------------------------------------------
# Step 2: Convert transactions into one-hot encoded data

def convert_data(transactions):
    encoder = TransactionEncoder()
    encoded_array = encoder.fit(transactions).transform(transactions)
    return pd.DataFrame(encoded_array, columns=encoder.columns_)

df1 = convert_data(dataset1)
df2 = convert_data(dataset2)

print("=== DATASET 1: BREAD, MILK AND BUTTER ===")
print(df1)

print("\n=== DATASET 2: TEA, BISCUITS AND SUGAR ===")
print(df2)

# ------------------------------------------------
# Step 3: Apply Apriori and generate association rules

def run_apriori(df, min_support, min_confidence, dataset_name):

    print("\n========================================")
    print(dataset_name)
    print("Minimum Support:", min_support)
    print("Minimum Confidence:", min_confidence)
    print("========================================")

    # Find frequent itemsets
    frequent_itemsets = apriori(
        df,
        min_support=min_support,
        use_colnames=True
    )

    print("\n=== FREQUENT ITEMSETS ===")
    if frequent_itemsets.empty:
        print("No frequent itemsets found.")
        return

    print(frequent_itemsets)

    # Generate association rules
    rules = association_rules(
        frequent_itemsets,
        metric="confidence",
        min_threshold=min_confidence
    )

    print("\n=== ASSOCIATION RULES ===")

    if rules.empty:
        print("No association rules found.")
    else:
        # Display useful evaluation measures
        result = rules[
            ["antecedents", "consequents",
             "support", "confidence", "lift"]
        ]

        print(result.round(3))

        print("\n=== EVALUATION OF RULES ===")
        print("Number of rules:", len(rules))
        print("Average support:", round(rules["support"].mean(), 3))
        print("Average confidence:", round(rules["confidence"].mean(), 3))
        print("Average lift:", round(rules["lift"].mean(), 3))

# ------------------------------------------------
# Step 4: Experiment A
# Minimum support = 50%
# Minimum confidence = 75%

run_apriori(
    df1, 0.50, 0.75,
    "DATASET 1 - EXPERIMENT A"
)

run_apriori(
    df2, 0.50, 0.75,
    "DATASET 2 - EXPERIMENT A"
)

# ------------------------------------------------
# Step 5: Experiment B
# Minimum support = 60%
# Minimum confidence = 60%

run_apriori(
    df1, 0.60, 0.60,
    "DATASET 1 - EXPERIMENT B"
)

run_apriori(
    df2, 0.60, 0.60,
    "DATASET 2 - EXPERIMENT B"
)
