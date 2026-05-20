import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# charger le fichier

df = pd.read_csv('lending_club_cleaned.csv')

# columns to keep

keep_cols = [
    'loan_amnt', 'term', 'int_rate', 'installment', 'grade', 'sub_grade',
    'emp_length', 'home_ownership', 'annual_inc', 'verification_status',
    'purpose', 'dti', 'earliest_cr_line', 'open_acc', 'pub_rec',
    'revol_bal', 'revol_util', 'total_acc', 'mort_acc',
    'pub_rec_bankruptcies', 'application_type', 'target' # Our target variable
]

df_selected = df[keep_cols].copy()

# Missing values

print("Missing values per column:")
print(df_selected.isnull().sum().sort_values(ascending=False))

# fill mort_acc and pub_rec_bankruptcies with 0
df_selected['mort_acc'] = df_selected['mort_acc'].fillna(0)
df_selected['pub_rec_bankruptcies'] = df_selected['pub_rec_bankruptcies'].fillna(0)

# drop rows where essential data is missing
df_selected = df_selected.dropna(subset=['revol_util','dti'])

# handle emp_length
df_selected['emp_length'] = df_selected['emp_length'].fillna(' < 1 year')

# check
print("\n Remaining Missing values:")
print(df_selected.isnull().sum().sum())

# clean 'term' column
df_selected['term']= df_selected['term'].apply(lambda x : int(x.split()[0]))

# convert 'emp_length' to numeric
emp_map = {
    '< 1 year': 0, '1 year': 1, '2 years': 2, '3 years': 3, '4 years': 4,
    '5 years': 5, '6 years': 6, '7 years': 7, '8 years': 8, '9 years': 9,
    '10+ years': 10
}
# Replace using the map. If the string doesn't match, map to 0
df_selected['emp_length'] = df_selected['emp_length'].replace(emp_map)
# Force any remaining non-numeric issues to 0
df_selected['emp_length'] = pd.to_numeric(df_selected['emp_length'], errors='coerce').fillna(0)

# One-Hot Encoding
print("Debut de l'encodage")

# selectioner les colonnes textuelles
categorical_cols = df_selected.select_dtypes(include=['object']).columns

# encodage
df_final = pd.get_dummies(df_selected, columns=categorical_cols, drop_first=True)

# Train/Test Split
print("Division en Train/Test")
X = df_final.drop('target', axis=1)
y = df_final['target']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"Données d'entraînement (Train) : {X_train.shape}")
print(f"Données de test (Test) : {X_test.shape}")


print("Sauvegarde des fichiers...")
X_train.to_csv('X_train.csv', index=False)
X_test.to_csv('X_test.csv', index=False)
y_train.to_csv('y_train.csv', index=False)
y_test.to_csv('y_test.csv', index=False)