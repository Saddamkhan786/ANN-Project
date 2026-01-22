import pandas as pd
import numpy as np
import os

def analyze_processed_data():
    """Analyze the processed data"""
    
    print("🔍 ANALYZING PROCESSED DATA")
    print("=" * 50)
    
    # Check processed data
    processed_path = 'data/processed/processed_migration_data_fixed.csv'
    
    if not os.path.exists(processed_path):
        print(f"❌ Processed data not found at: {processed_path}")
        print("\nLooking for other processed files...")
        
        processed_dir = 'data/processed'
        if os.path.exists(processed_dir):
            for file in os.listdir(processed_dir):
                if file.endswith('.csv'):
                    print(f"Found: {file}")
                    processed_path = os.path.join(processed_dir, file)
                    break
    
    if not os.path.exists(processed_path):
        print("❌ No processed CSV files found!")
        return
    
    # Load data
    df = pd.read_csv(processed_path)
    print(f"✅ Loaded processed data: {df.shape}")
    
    # Check for target column
    target_candidates = ['Migration_Rate', 'Migration_Rate_Calculated', 'migration_rate']
    target_col = None
    
    for candidate in target_candidates:
        if candidate in df.columns:
            target_col = candidate
            break
    
    if target_col:
        print(f"\n🎯 Found target column: '{target_col}'")
        print("-" * 30)
        
        # Basic statistics
        print(f"Target values range: {df[target_col].min():.6f} to {df[target_col].max():.6f}")
        print(f"Target mean: {df[target_col].mean():.6f}")
        print(f"Target std: {df[target_col].std():.6f}")
        print(f"Target NaN count: {df[target_col].isna().sum()}")
        print(f"Target Inf count: {np.isinf(df[target_col]).sum()}")
        
        # Check distribution
        print(f"\n📊 Target distribution:")
        print(df[target_col].describe())
        
        # Check for migration columns
        mig_cols = [col for col in df.columns if 'migration' in col.lower()]
        print(f"\n📋 Migration-related columns ({len(mig_cols)}):")
        for col in mig_cols[:10]:
            print(f"  {col}")
        if len(mig_cols) > 10:
            print(f"  ... and {len(mig_cols) - 10} more")
        
        # Show sample rows with target values
        print(f"\n📋 Sample data with target values:")
        sample_cols = ['AREA_NAME', target_col] + mig_cols[:3]
        if 'TOTAL' in df.columns:
            sample_cols.append('TOTAL')
        print(df[sample_cols].head(10))
        
    else:
        print(f"\n❌ No target column found!")
        print(f"Looking for migration-related columns...")
        
        mig_cols = [col for col in df.columns if 'migration' in col.lower()]
        if mig_cols:
            print(f"Found migration columns: {mig_cols}")
            
            # Check if we have TOTAL and migration columns for calculation
            if 'TOTAL' in df.columns:
                total_mig_cols = [col for col in mig_cols if 'total' in col.lower()]
                if total_mig_cols:
                    total_mig_col = total_mig_cols[0]
                    print(f"\nCan calculate migration rate using: {total_mig_col} / TOTAL")
                    
                    # Calculate migration rate
                    df['Migration_Rate_Manual'] = np.where(
                        df['TOTAL'] > 0,
                        df[total_mig_col] / df['TOTAL'],
                        0
                    )
                    
                    print(f"\n📊 Calculated Migration Rate:")
                    print(f"Range: {df['Migration_Rate_Manual'].min():.6f} to {df['Migration_Rate_Manual'].max():.6f}")
                    print(f"Mean: {df['Migration_Rate_Manual'].mean():.6f}")
                    print(f"Sample values:")
                    print(df[['AREA_NAME', 'TOTAL', total_mig_col, 'Migration_Rate_Manual']].head(10))
        else:
            print(f"No migration columns found!")
    
    # Check for NaN in features
    print(f"\n🔍 Checking for NaN in all columns...")
    nan_counts = df.isna().sum()
    nan_cols = nan_counts[nan_counts > 0]
    
    if len(nan_cols) > 0:
        print(f"⚠️  Found {len(nan_cols)} columns with NaN:")
        for col, count in nan_cols.head(20).items():
            percentage = (count / len(df)) * 100
            print(f"  {col}: {count} NaN ({percentage:.1f}%)")
    else:
        print("✅ No NaN values found!")
    
    # Check data types
    print(f"\n🔍 Data types:")
    print(f"Numeric columns: {len(df.select_dtypes(include=[np.number]).columns)}")
    print(f"Object columns: {len(df.select_dtypes(include=['object']).columns)}")
    
    obj_cols = df.select_dtypes(include=['object']).columns
    if len(obj_cols) > 0:
        print(f"Object columns: {list(obj_cols)}")
        for col in obj_cols:
            print(f"  {col}: {df[col].nunique()} unique values")

def check_raw_data_files():
    """Check raw data files"""
    
    print("\n🔍 CHECKING RAW DATA FILES")
    print("=" * 50)
    
    data_files = [
        ('educational_attainment (1).csv', 'AREA_LEVEL'),
        ('household_amenities (1).csv', 'AREA_TYPE'),
        ('migrated_population_nphc_2021.csv', 'AREA_TYPE'),
        ('population_occupation.csv', 'AREA_TYPE'),
        ('population_migration.csv', 'AREA_TYPE'),
        ('housing_ownership (1).csv', 'AREA')
    ]
    
    for filename, district_col in data_files:
        filepath = f'data/{filename}'
        
        if os.path.exists(filepath):
            try:
                df = pd.read_csv(filepath, nrows=5)  # Read only first 5 rows
                print(f"\n✅ {filename}:")
                print(f"   Shape: {pd.read_csv(filepath).shape}")
                print(f"   District column: '{district_col}' - Present: {district_col in df.columns}")
                print(f"   Columns ({len(df.columns)}): {list(df.columns)[:10]}...")
                
                if district_col in df.columns:
                    # Read full file for district info
                    df_full = pd.read_csv(filepath)
                    unique_districts = df_full[district_col].dropna().unique()[:5]
                    print(f"   Sample districts: {list(unique_districts)}...")
                    
            except Exception as e:
                print(f"❌ Error reading {filename}: {e}")
        else:
            print(f"❌ File not found: {filename}")

if __name__ == "__main__":
    check_raw_data_files()
    analyze_processed_data()