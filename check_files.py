import os

print("🔍 CHECKING DATA FILES")
print("=" * 50)

# List all files in data directory
data_dir = 'data'
if os.path.exists(data_dir):
    print(f"Contents of '{data_dir}' directory:")
    print("-" * 40)
    
    for root, dirs, files in os.walk(data_dir):
        for file in files:
            filepath = os.path.join(root, file)
            print(f"  {file}")
            if file.endswith('.csv'):
                try:
                    import pandas as pd
                    df = pd.read_csv(filepath)
                    print(f"    -> Shape: {df.shape}, Columns: {len(df.columns)}")
                    
                    # Check for district/area columns
                    area_cols = [col for col in df.columns if 'area' in col.lower() or 'district' in col.lower() or 'name' in col.lower()]
                    if area_cols:
                        print(f"    -> District column: {area_cols[0]}")
                    
                    # Check migration columns
                    mig_cols = [col for col in df.columns if 'migration' in col.lower() or 'migrat' in col.lower()]
                    if mig_cols:
                        print(f"    -> Migration columns: {mig_cols}")
                        
                except Exception as e:
                    print(f"    -> Error reading: {e}")
            print()
else:
    print(f"❌ Directory '{data_dir}' not found!")
    
# Check for processed data
processed_path = 'data/processed'
if os.path.exists(processed_path):
    print(f"\nContents of '{processed_path}' directory:")
    print("-" * 40)
    for file in os.listdir(processed_path):
        if file.endswith('.csv'):
            filepath = os.path.join(processed_path, file)
            print(f"  {file}")
            try:
                import pandas as pd
                df = pd.read_csv(filepath)
                print(f"    -> Shape: {df.shape}")
                print(f"    -> Columns: {list(df.columns)[:10]}...")
            except Exception as e:
                print(f"    -> Error: {e}")
            print()