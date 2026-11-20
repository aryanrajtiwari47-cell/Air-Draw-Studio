import pandas as pd
import numpy as np

filename = "brest_cancer.csv"

print(f"[*] Running diagnostics on '{filename}'...\n")

try:
    df = pd.read_csv(filename)
except FileNotFoundError:
    print(f"[!] Error: File '{filename}' not found in the current folder.")
    print("    Check the filename spelling and ensure it ends with .csv.")
    exit()

# -------------------------------------------------------------
# Check 1: Dimensions
# -------------------------------------------------------------
rows, cols = df.shape
print(f"1. Dataset Shape: {rows} rows, {cols} columns")
if rows == 569 and cols == 31:
    print("   [PASS] Expected 569 rows and 31 columns detected.")
else:
    print(f"   [WARNING] Expected (569, 31). Found ({rows}, {cols}).")

# -------------------------------------------------------------
# Check 2: Diagnosis Column & Binary Values
# -------------------------------------------------------------
if 'diagnosis' in df.columns:
    unique_vals = set(df['diagnosis'].dropna().unique())
    print(f"\n2. 'diagnosis' Column Values: {unique_vals}")
    if unique_vals.issubset({0, 1}):
        counts = df['diagnosis'].value_counts()
        print("   [PASS] Target variable is properly encoded as binary (0 and 1).")
        print(f"          Class 0 (Benign):    {counts.get(0, 0)}")
        print(f"          Class 1 (Malignant): {counts.get(1, 0)}")
    else:
        print("   [FAIL] Target contains non-binary values. Found:", unique_vals)
else:
    print("\n2. [FAIL] Column 'diagnosis' was not found.")
    print(f"   First row columns detected: {list(df.columns[:5])}")

# -------------------------------------------------------------
# Check 3: Missing / Null Values
# -------------------------------------------------------------
total_nulls = df.isnull().sum().sum()
print(f"\n3. Missing (NaN) Values: {total_nulls}")
if total_nulls == 0:
    print("   [PASS] 0 missing values detected.")
else:
    print("   [FAIL] Missing values found in following columns:")
    print(df.isnull().sum()[df.isnull().sum() > 0])

# -------------------------------------------------------------
# Check 4: Data Types (All features must be numeric)
# -------------------------------------------------------------
features = df.drop(columns=['diagnosis'], errors='ignore')
non_numeric_cols = features.select_dtypes(exclude=[np.number]).columns.tolist()

print(f"\n4. Feature Types (30 Clinical Predictors):")
if len(non_numeric_cols) == 0:
    print("   [PASS] All 30 features are numeric (float/int). Ready for model training.")
else:
    print("   [FAIL] Found non-numeric text columns in features:", non_numeric_cols)

print("\n" + "=" * 55)
if rows == 569 and cols == 31 and total_nulls == 0 and len(non_numeric_cols) == 0:
    print(" ALL CHECKS PASSED: Dataset is ready for training.")
else:
    print(" ISSUES DETECTED: Review the failed checks above.")
print("=" * 55)

