import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import warnings
warnings.filterwarnings('ignore')

class NepalCensusDataProcessor:
    """Process Nepal Census data for migration prediction"""
    
    def __init__(self, data_dir='data'):
        self.data_dir = data_dir
        self.dataframes = {}
        
    def load_data(self):
        """Load all census datasets"""
        print("🚀 Starting Data Preparation Pipeline")
        print("=" * 60)
        print("📂 Loading Nepal Census Data...")
        print("-" * 50)
        
        # Define file paths
        data_files = {
            'education': 'educational_attainment.csv',
            'amenities': 'household_amenities.csv',
            'migration': 'migrated_population_nphc_2021.csv',
            'occupation': 'population_occupation.csv',
            'migration_details': 'population_migration.csv',
            'housing': 'housing_ownership.csv'
        }
        
        # Try multiple locations
        possible_paths = [
            os.path.join(self.data_dir, 'raw'),
            self.data_dir,
            'raw',
            ''
        ]
        
        # Load each dataset
        for name, filename in data_files.items():
            file_found = False
            
            for base_path in possible_paths:
                filepath = os.path.join(base_path, filename)
                if os.path.exists(filepath):
                    try:
                        df = pd.read_csv(filepath, encoding='utf-8')
                        self.dataframes[name] = df
                        print(f"✅ Loaded {filename}: {df.shape[0]} rows, {df.shape[1]} columns")
                        print(f"   From: {filepath}")
                        
                        # Show first few column names
                        cols = list(df.columns)[:5]
                        print(f"   Columns ({len(df.columns)}): {cols}...")
                        file_found = True
                        break
                        
                    except Exception as e:
                        print(f"❌ Error loading {filename}: {e}")
                        # Try with different encoding
                        try:
                            df = pd.read_csv(filepath, encoding='latin-1')
                            self.dataframes[name] = df
                            print(f"✅ Loaded {filename} with latin-1 encoding")
                            file_found = True
                            break
                        except:
                            continue
            
            if not file_found:
                print(f"❌ File not found: {filename}")
        
        if not self.dataframes:
            print("\n⚠️ No data loaded!")
            return {}
        
        return self.dataframes
    
    def preprocess_individual_datasets(self):
        """Preprocess individual datasets before merging"""
        print("\n🔧 Preprocessing individual datasets...")
        print("-" * 50)
        
        processed_dfs = {}
        
        for name, df in self.dataframes.items():
            print(f"\nProcessing {name} dataset...")
            print(f"  Initial shape: {df.shape}")
            
            # Make a copy
            df = df.copy()
            
            # Find district column - check different possible names
            possible_district_cols = ['AREA_NAME', 'AREA_LEVEL', 'AREA_TYPE', 'AREA', 'District', 'DISTRICT']
            district_col = None
            
            for col in possible_district_cols:
                if col in df.columns:
                    district_col = col
                    break
            
            if not district_col:
                # Try to find any column with 'area' or 'district' in name
                for col in df.columns:
                    if 'area' in col.lower() or 'district' in col.lower():
                        district_col = col
                        break
            
            if district_col:
                print(f"  Found district column: '{district_col}'")
                
                # Rename to AREA_NAME for consistency
                if district_col != 'AREA_NAME':
                    df = df.rename(columns={district_col: 'AREA_NAME'})
                    print(f"  Renamed '{district_col}' to 'AREA_NAME'")
                
                # Clean AREA_NAME - FIXED: Check if column exists and is not empty
                if 'AREA_NAME' in df.columns and len(df) > 0:
                    # Convert to string and clean
                    df['AREA_NAME'] = df['AREA_NAME'].astype(str)
                    df['AREA_NAME'] = df['AREA_NAME'].str.strip()
                    df['AREA_NAME'] = df['AREA_NAME'].str.title()
                else:
                    print(f"  ⚠️ AREA_NAME column missing or empty after rename")
            else:
                print(f"  ⚠️ No district column found in {name}")
                print(f"  Available columns: {list(df.columns)}")
                processed_dfs[name] = df
                continue
            
            # Handle gender/sex breakdown if exists
            gender_cols = [col for col in df.columns if 'gender' in col.lower() or 'sex' in col.lower()]
            
            if gender_cols:
                gender_col = gender_cols[0]
                print(f"  Found gender column: '{gender_col}'")
                
                # Check if we need to aggregate (multiple gender values)
                unique_genders = df[gender_col].nunique()
                if unique_genders > 1:
                    print(f"  Aggregating by AREA_NAME (removing gender breakdown)...")
                    
                    # Get numeric columns
                    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
                    
                    if numeric_cols and 'AREA_NAME' in df.columns:
                        # Group by AREA_NAME and sum numeric columns
                        try:
                            df_agg = df.groupby('AREA_NAME')[numeric_cols].sum().reset_index()
                            df = df_agg
                            print(f"  After aggregation: {df.shape}")
                        except Exception as e:
                            print(f"  Error during aggregation: {e}")
            
            # Remove unwanted columns
            unwanted_cols = ['Unnamed: 0', 'Unnamed:0', 'index', 'S.N.', 'SN', 'S.N', 'ID', 'id', 
                            'OBJECTID', 'FID', 'Shape__Area', 'Shape__Length']
            cols_to_drop = [col for col in df.columns if any(unwanted in str(col) for unwanted in unwanted_cols)]
            
            if cols_to_drop:
                df = df.drop(columns=cols_to_drop, errors='ignore')
                print(f"  Dropped {len(cols_to_drop)} unwanted columns")
            
            # Remove duplicate rows
            initial_rows = len(df)
            df = df.drop_duplicates()
            if len(df) < initial_rows:
                print(f"  Removed {initial_rows - len(df)} duplicate rows")
            
            processed_dfs[name] = df
            print(f"  Final shape: {df.shape}")
        
        return processed_dfs
    
    def merge_datasets(self):
        """Merge all datasets on AREA_NAME"""
        print("\n🔗 Merging datasets...")
        print("-" * 50)
        
        processed_dfs = self.preprocess_individual_datasets()
        
        if not processed_dfs:
            print("❌ No processed datasets!")
            return None
        
        # Start with the dataset with most districts
        dataset_sizes = {name: len(df) for name, df in processed_dfs.items()}
        base_dataset = max(dataset_sizes, key=dataset_sizes.get)
        
        merged_df = processed_dfs[base_dataset].copy()
        print(f"Starting with {base_dataset} dataset: {merged_df.shape}")
        
        # Define merge order (exclude base dataset)
        merge_order = ['education', 'amenities', 'migration', 'occupation', 'migration_details', 'housing']
        merge_order = [d for d in merge_order if d in processed_dfs and d != base_dataset]
        
        for dataset in merge_order:
            df_to_merge = processed_dfs[dataset]
            original_shape = merged_df.shape
            
            if 'AREA_NAME' in merged_df.columns and 'AREA_NAME' in df_to_merge.columns:
                # Clean AREA_NAME in both
                for df in [merged_df, df_to_merge]:
                    if 'AREA_NAME' in df.columns:
                        df['AREA_NAME'] = df['AREA_NAME'].astype(str).str.strip().str.title()
                
                print(f"\nMerging with {dataset}...")
                print(f"  Current districts: {merged_df['AREA_NAME'].nunique()}")
                print(f"  {dataset} districts: {df_to_merge['AREA_NAME'].nunique()}")
                
                # Find common districts
                merged_districts = set(merged_df['AREA_NAME'].unique())
                to_merge_districts = set(df_to_merge['AREA_NAME'].unique())
                common_districts = merged_districts.intersection(to_merge_districts)
                
                print(f"  Common districts: {len(common_districts)}")
                
                if len(common_districts) > 0:
                    # Merge with inner join
                    merged_df = pd.merge(
                        merged_df,
                        df_to_merge,
                        on='AREA_NAME',
                        how='inner',
                        suffixes=('', f'_{dataset}')
                    )
                    
                    new_cols = merged_df.shape[1] - original_shape[1]
                    print(f"  After merge: {merged_df.shape} (added {new_cols} columns)")
                else:
                    print(f"  ⚠️ No common districts! Using left join...")
                    merged_df = pd.merge(
                        merged_df,
                        df_to_merge,
                        on='AREA_NAME',
                        how='left',
                        suffixes=('', f'_{dataset}')
                    )
                    print(f"  After left join: {merged_df.shape}")
            else:
                print(f"  ⚠️ AREA_NAME not found in {dataset}")
        
        print(f"\n✅ Final merged dataset: {merged_df.shape}")
        print(f"   Unique districts: {merged_df['AREA_NAME'].nunique() if 'AREA_NAME' in merged_df.columns else 0}")
        print(f"   Total columns: {merged_df.shape[1]}")
        
        # Show sample
        if len(merged_df) > 0:
            print("\n📋 Sample data:")
            sample_cols = ['AREA_NAME'] + [col for col in merged_df.columns if 'TOTAL' in col][:3]
            print(merged_df[sample_cols].head())
        
        return merged_df
    
    def feature_engineering(self, df):
        """Create new features from existing data"""
        print("\n🔧 Engineering features...")
        print("-" * 50)
        
        if df is None or len(df) == 0:
            print("❌ Empty dataframe!")
            return None
        
        df = df.copy()
        
        # Clean column names
        df.columns = [str(col).strip().replace(' ', '_').replace('(', '').replace(')', '') for col in df.columns]
        
        # 1. Find or create TOTAL column
        if 'TOTAL' not in df.columns:
            total_cols = [col for col in df.columns if 'total' in col.lower() and 'migration' not in col.lower()]
            if total_cols:
                df['TOTAL'] = df[total_cols[0]]
                print(f"  Using '{total_cols[0]}' as TOTAL column")
            else:
                # Try to sum education columns
                education_keywords = ['primary', 'secondary', 'slc', 'intermediate', 'graduate', 'post_graduate']
                education_cols = [col for col in df.columns if any(keyword in col.lower() for keyword in education_keywords)]
                if education_cols:
                    df['TOTAL'] = df[education_cols].sum(axis=1)
                    print(f"  Created TOTAL from {len(education_cols)} education columns")
                else:
                    print(f"  ⚠️ Could not find or create TOTAL column")
        
        # 2. Create Education Index
        education_cols = [col for col in df.columns if any(keyword in col.lower() for keyword in 
                        ['primary', 'secondary', 'slc', 'intermediate', 'graduate', 'post_graduate', 'early_childhood'])]
        
        if education_cols and 'TOTAL' in df.columns and df['TOTAL'].sum() > 0:
            # Calculate percentages
            for col in education_cols:
                if col != 'TOTAL':
                    pct_col = f'{col}_PCT'
                    df[pct_col] = df[col] / df['TOTAL'].clip(lower=1)
            
            # Simple Education Index (average of percentages)
            pct_cols = [col for col in df.columns if '_PCT' in col]
            if pct_cols:
                df['Education_Index'] = df[pct_cols].mean(axis=1)
                print(f"  Created Education_Index from {len(pct_cols)} education percentages")
        
        # 3. Create Amenity Score
        amenity_cols = [col for col in df.columns if any(keyword in col.lower() for keyword in 
                       ['electricity', 'radio', 'television', 'telephone', 'amenity'])]
        
        if amenity_cols:
            # Find total households column
            hh_cols = [col for col in df.columns if 'household' in col.lower() or 'hh' in col.lower()]
            total_hh_col = hh_cols[0] if hh_cols else None
            
            # Calculate percentages if counts
            amenity_pct_cols = []
            for col in amenity_cols:
                if total_hh_col and df[col].max() > 1:  # It's a count
                    pct_col = f'{col}_PCT'
                    df[pct_col] = df[col] / df[total_hh_col].clip(lower=1)
                    amenity_pct_cols.append(pct_col)
                elif df[col].max() <= 1:  # Already percentage
                    amenity_pct_cols.append(col)
            
            if amenity_pct_cols:
                df['Amenity_Score'] = df[amenity_pct_cols].mean(axis=1)
                print(f"  Created Amenity_Score from {len(amenity_pct_cols)} columns")
        
        # 4. CREATE TARGET VARIABLE - Migration Rate
        print("\n🎯 Creating target variable...")
        
        migration_cols = [col for col in df.columns if 'migration' in col.lower()]
        
        if migration_cols:
            print(f"  Found migration columns: {migration_cols[:5]}...")
            
            # Find TOTAL migration column
            total_mig_cols = [col for col in migration_cols if 'total' in col.lower()]
            
            if total_mig_cols and 'TOTAL' in df.columns:
                total_mig_col = total_mig_cols[0]
                print(f"  Using '{total_mig_col}' for migration rate")
                
                # Calculate safely
                with np.errstate(divide='ignore', invalid='ignore'):
                    df['Migration_Rate'] = np.where(
                        df['TOTAL'] > 0,
                        df[total_mig_col] / df['TOTAL'].astype(float),
                        0
                    )
                
                # Clean
                df['Migration_Rate'] = df['Migration_Rate'].replace([np.inf, -np.inf], 0)
                df['Migration_Rate'] = df['Migration_Rate'].fillna(0)
                
                # Cap
                df['Migration_Rate'] = df['Migration_Rate'].clip(0, 1)
                
                print(f"  Migration_Rate stats:")
                print(f"    Min: {df['Migration_Rate'].min():.6f}")
                print(f"    Max: {df['Migration_Rate'].max():.6f}")
                print(f"    Mean: {df['Migration_Rate'].mean():.6f}")
                
            else:
                print(f"  ⚠️ Using first migration column as target")
                mig_col = migration_cols[0]
                df['Migration_Rate'] = df[mig_col] / df[mig_col].max() if df[mig_col].max() > 0 else 0
        else:
            print(f"  ⚠️ No migration columns found - creating dummy target")
            df['Migration_Rate'] = np.random.uniform(0, 0.5, len(df))
        
        # 5. Create region features
        print(f"\n🗺️ Creating region features...")
        if 'AREA_NAME' in df.columns:
            df['Region'] = df['AREA_NAME'].apply(self._get_region)
            region_dummies = pd.get_dummies(df['Region'], prefix='Region')
            df = pd.concat([df, region_dummies], axis=1)
            print(f"  Created {len(region_dummies.columns)} region features")
        
        # 6. Create Living Standard Index
        composite_cols = []
        if 'Education_Index' in df.columns:
            composite_cols.append('Education_Index')
        if 'Amenity_Score' in df.columns:
            composite_cols.append('Amenity_Score')
        
        if composite_cols:
            df['Living_Standard_Index'] = df[composite_cols].mean(axis=1)
            print(f"  Created Living_Standard_Index")
        
        print(f"\n✅ Feature engineering complete!")
        print(f"   Total features: {df.shape[1]}")
        
        return df
    
    def _get_region(self, district_name):
        """Map district to region"""
        if not isinstance(district_name, str):
            return 'Other'
        
        district_lower = district_name.lower()
        
        # Simple mapping - you can expand this
        if any(region in district_lower for region in ['kathmandu', 'lalitpur', 'bhaktapur']):
            return 'Central'
        elif any(region in district_lower for region in ['pokhara', 'kaski', 'gorkha']):
            return 'Western'
        elif any(region in district_lower for region in ['biratnagar', 'jhapa', 'morang']):
            return 'Eastern'
        elif any(region in district_lower for region in ['nepalgunj', 'banke', 'bardiya']):
            return 'Mid_Western'
        elif any(region in district_lower for region in ['dhangadhi', 'kailali', 'kanchanpur']):
            return 'Far_Western'
        
        return 'Other'
    
    def prepare_features(self, df):
        """Prepare feature matrix and target vector"""
        print("\n🔧 Preparing features for modeling...")
        print("-" * 50)
        
        if df is None or 'Migration_Rate' not in df.columns:
            print("❌ No data or target variable!")
            return None, None, None, None
        
        df = df.copy()
        
        # 1. Clean
        print("1. Cleaning data...")
        initial_rows = len(df)
        
        # Drop rows with missing target
        df = df.dropna(subset=['Migration_Rate'])
        
        # Fill missing numeric features
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        for col in numeric_cols:
            if col != 'Migration_Rate' and df[col].isna().any():
                df[col] = df[col].fillna(df[col].median())
        
        removed = initial_rows - len(df)
        if removed > 0:
            print(f"   Removed {removed} rows")
        
        # 2. Select features
        print("2. Selecting features...")
        
        # Exclude non-feature columns
        exclude_cols = ['AREA_NAME', 'Migration_Rate', 'Region']
        
        # Get numeric features
        feature_cols = []
        for col in df.columns:
            if col not in exclude_cols and pd.api.types.is_numeric_dtype(df[col]):
                # Skip constant columns
                if df[col].nunique() > 1:
                    feature_cols.append(col)
        
        print(f"   Selected {len(feature_cols)} features")
        
        # 3. Handle categorical
        print("3. Encoding categorical features...")
        categorical_cols = df[feature_cols].select_dtypes(exclude=[np.number]).columns.tolist()
        
        for col in categorical_cols:
            if col in df.columns and df[col].nunique() < 10:
                try:
                    le = LabelEncoder()
                    df[col] = le.fit_transform(df[col].astype(str))
                    print(f"   Encoded: {col}")
                except:
                    df = df.drop(columns=[col])
                    if col in feature_cols:
                        feature_cols.remove(col)
                    print(f"   Dropped: {col}")
            else:
                df = df.drop(columns=[col])
                if col in feature_cols:
                    feature_cols.remove(col)
                print(f"   Dropped: {col} (too many categories)")
        
        # 4. Prepare final data
        X = df[feature_cols].values
        y = df['Migration_Rate'].values
        district_names = df['AREA_NAME'].values if 'AREA_NAME' in df.columns else np.arange(len(df))
        
        print(f"\n📊 Data Summary:")
        print("-" * 40)
        print(f"   Samples: {len(df)}")
        print(f"   Features: {len(feature_cols)}")
        print(f"   Target range: {y.min():.6f} to {y.max():.6f}")
        print(f"   Target mean: {y.mean():.6f}")
        
        return X, y, feature_cols, district_names
    
    def prepare_data(self):
        """Main method to prepare all data"""
        # Load data
        self.load_data()
        
        if not self.dataframes:
            print("❌ No data loaded!")
            return None
        
        # Merge datasets
        merged_df = self.merge_datasets()
        
        if merged_df is None:
            print("❌ Failed to merge datasets!")
            return None
        
        # Feature engineering
        merged_df = self.feature_engineering(merged_df)
        
        if merged_df is None:
            print("❌ Feature engineering failed!")
            return None
        
        # Save
        processed_dir = os.path.join(self.data_dir, 'processed')
        os.makedirs(processed_dir, exist_ok=True)
        processed_path = os.path.join(processed_dir, 'processed_migration_data.csv')
        merged_df.to_csv(processed_path, index=False)
        print(f"\n💾 Saved to: {processed_path}")
        
        # Prepare features
        X, y, feature_names, district_names = self.prepare_features(merged_df)
        
        if X is None or y is None:
            print("❌ Failed to prepare features!")
            return None
        
        # Split
        print("\n📊 Splitting data...")
        X_temp, X_test, y_temp, y_test, names_temp, names_test = train_test_split(
            X, y, district_names, test_size=0.15, random_state=42
        )
        
        X_train, X_val, y_train, y_val, names_train, names_val = train_test_split(
            X_temp, y_temp, names_temp, test_size=0.2, random_state=42
        )
        
        print(f"   Train: {len(X_train)}")
        print(f"   Val: {len(X_val)}")
        print(f"   Test: {len(X_test)}")
        
        # Scale
        print("\n📏 Scaling features...")
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)
        X_test = scaler.transform(X_test)
        
        return {
            'X_train': X_train,
            'y_train': y_train,
            'X_val': X_val,
            'y_val': y_val,
            'X_test': X_test,
            'y_test': y_test,
            'feature_names': feature_names,
            'target_name': 'Migration_Rate',
            'district_names': district_names,
            'dataframe': merged_df,
            'scaler': scaler
        }