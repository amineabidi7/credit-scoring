import pandas as pd
import numpy as np

# 1. Load the dataset
print("Loading data...")
df = pd.read_csv("accepted_2007_to_2018Q4.csv", low_memory=False)

# 2. Check the raw size
print(f"Original shape: {df.shape}")

# 3. Inspect the Target Column: 'loan_status'
print("\nUnique Loan Statuses:")
print(df['loan_status'].value_counts())

# 4. Filter the data
target_statuses = ['Fully Paid', 'Charged Off']
df_clean = df[df['loan_status'].isin(target_statuses)].copy()

# 5. Create the Binary Target Column
df_clean['target'] = df_clean['loan_status'].apply(lambda x: 1 if x == 'Charged Off' else 0)

print(f"\nCleaned shape: {df_clean.shape}")
print("\nTarget Distribution (0 = Paid, 1 = Default ):")
print(df_clean['target'].value_counts(normalize=True))

df_clean.to_csv('lending_club_cleaned.csv', index=False)
