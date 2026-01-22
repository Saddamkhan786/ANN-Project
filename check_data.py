# check_data.py
import pandas as pd
import os

print("Checking Nepal Census CSV files...")
print("=" * 60)

raw_path = 'data/raw'
files = [
    'educational_attainment (1).csv',
    'household_amenities (1).csv',
    'migrated_population_nphc_2021.csv',
    'population_occupation.csv',
    'population_migration.csv',
    'housing_ownership (1).csv'
]

for filename in files:
    filepath = os.path.join(raw_path, filename)
    print(f"\n📄 File: {filename}")
    print("-" * 40)
    
    if os.path.exists(filepath):
        try:
            df = pd.read_csv(filepath)
            print(f"Shape: {df.shape}")
            print(f"Columns: {list(df.columns)}")
            
            # Check for AREA_NAME or similar columns
            area_cols = [col for col in df.columns if 'area' in col.lower() or 'district' in col.lower()]
            if area_cols:
                print(f"Area columns: {area_cols}")
                print(f"Unique values in '{area_cols[0]}': {df[area_cols[0]].nunique()}")
                print(f"Sample values: {df[area_cols[0]].dropna().unique()[:5]}")
            
            # Check data types
            print(f"\nData types:")
            for col in df.columns[:5]:  # Show first 5 columns
                print(f"  {col}: {df[col].dtype}")
            
            # Show first few rows
            print(f"\nFirst 3 rows:")
            print(df.head(3))
            
        except Exception as e:
            print(f"Error reading file: {e}")
    else:
        print(f"File not found: {filepath}")

print("\n" + "=" * 60)
print("Data check complete!")