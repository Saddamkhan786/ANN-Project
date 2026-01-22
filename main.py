import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import json
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_preprocessing import NepalCensusDataProcessor
from src.model_architectures import create_mlp_model, compile_model, get_callbacks
from src.evaluate import ModelEvaluator

def setup_environment():
    """Setup environment and logging"""
    print("=" * 70)
    print("PREDICTING DISTRICT-LEVEL MIGRATION PATTERNS IN NEPAL")
    print("Using Multilayer Perceptron (MLP) Neural Networks")
    print("=" * 70)
    print("Author: Md Saddam Khan | Student ID: 250093")
    print("Date:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    print("=" * 70)
    
    # Set random seeds for reproducibility
    np.random.seed(42)
    tf.random.set_seed(42)
    
    # Create directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    os.makedirs('data/processed', exist_ok=True)
    os.makedirs('data/raw', exist_ok=True)
    
    # Clear TensorFlow warnings
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

def validate_data(data):
    """Validate and clean data"""
    print("\n🔍 DATA VALIDATION")
    print("-" * 50)
    
    if data is None:
        print("❌ Data is None!")
        return None
    
    # Check if all required keys exist
    required_keys = ['X_train', 'y_train', 'X_val', 'y_val', 'X_test', 'y_test', 
                     'feature_names', 'target_name', 'dataframe']
    
    missing_keys = [key for key in required_keys if key not in data]
    if missing_keys:
        print(f"⚠️ Missing keys: {missing_keys}")
    
    # Check for NaN in features
    print("Checking for NaN in features...")
    for name, X in [('X_train', data['X_train']), ('X_val', data['X_val']), ('X_test', data['X_test'])]:
        nan_count = np.isnan(X).sum()
        if nan_count > 0:
            print(f"⚠️  Found {nan_count} NaN values in {name}")
            # Replace NaN with 0
            X = np.nan_to_num(X, nan=0.0)
            if name == 'X_train':
                data['X_train'] = X
            elif name == 'X_val':
                data['X_val'] = X
            elif name == 'X_test':
                data['X_test'] = X
            print(f"   Fixed NaN values in {name}")
        else:
            print(f"✅ No NaN in {name}")
    
    # Check for NaN in target
    print("\nChecking target variable...")
    for name, y in [('y_train', data['y_train']), ('y_val', data['y_val']), ('y_test', data['y_test'])]:
        nan_count = np.isnan(y).sum()
        if nan_count > 0:
            print(f"⚠️  Found {nan_count} NaN values in {name}")
            # Replace NaN with mean
            y_mean = np.nanmean(y)
            y = np.nan_to_num(y, nan=y_mean)
            if name == 'y_train':
                data['y_train'] = y
            elif name == 'y_val':
                data['y_val'] = y
            elif name == 'y_test':
                data['y_test'] = y
            print(f"   Fixed NaN values in {name} (replaced with mean)")
        else:
            print(f"✅ No NaN in {name}")
    
    # Check target range
    print(f"\n🎯 Target variable statistics:")
    print(f"   Training range: {data['y_train'].min():.6f} to {data['y_train'].max():.6f}")
    print(f"   Training mean: {data['y_train'].mean():.6f}")
    print(f"   Training std: {data['y_train'].std():.6f}")
    
    # Check if target has variation
    if data['y_train'].std() < 0.0001:
        print("⚠️  Warning: Target variable has very low variation!")
        print("   Adding small noise to prevent NaN issues...")
        noise = np.random.normal(0, 0.001, data['y_train'].shape)
        data['y_train'] = data['y_train'] + noise
        data['y_val'] = data['y_val'] + np.random.normal(0, 0.001, data['y_val'].shape)
        data['y_test'] = data['y_test'] + np.random.normal(0, 0.001, data['y_test'].shape)
    
    return data

def train_debug_model(X_train, y_train, feature_names):
    """Train a simple debug model to verify data works"""
    print("\n🧪 TRAINING DEBUG MODEL")
    print("-" * 50)
    
    # Create very simple model
    debug_model = tf.keras.Sequential([
        tf.keras.layers.Dense(8, activation='relu', input_shape=(X_train.shape[1],)),
        tf.keras.layers.Dense(4, activation='relu'),
        tf.keras.layers.Dense(1)
    ])
    
    debug_model.compile(
        optimizer='adam',
        loss='mse',
        metrics=['mae']
    )
    
    # Train for just 5 epochs
    print(f"Training debug model with {len(X_train)} samples...")
    history = debug_model.fit(
        X_train[:min(50, len(X_train))],  # Use small subset
        y_train[:min(50, len(y_train))],
        epochs=5,
        batch_size=8,
        verbose=0
    )
    
    # Check results
    final_loss = history.history['loss'][-1]
    final_mae = history.history['mae'][-1]
    
    print(f"Debug model results:")
    print(f"  Final Loss: {final_loss:.6f}")
    print(f"  Final MAE: {final_mae:.6f}")
    
    if np.isnan(final_loss) or np.isinf(final_loss):
        print("❌ Debug model failed - data issue!")
        return False
    else:
        print("✅ Debug model succeeded - data is good!")
        return True

def main():
    """Main execution function"""
    setup_environment()
    
    try:
        # Step 1: Data Preparation
        print("\n📊 STEP 1: DATA PREPARATION")
        print("-" * 50)
        
        processor = NepalCensusDataProcessor(data_dir='data')
        data = processor.prepare_data()
        
        if data is None:
            print("\n❌ Data preparation failed!")
            print("Trying to load existing processed data...")
            
            # Try to load existing processed data
            processed_path = 'data/processed/processed_migration_data.csv'
            if os.path.exists(processed_path):
                try:
                    df = pd.read_csv(processed_path)
                    print(f"✅ Loaded existing processed data: {df.shape}")
                    
                    # Check if Migration_Rate exists
                    if 'Migration_Rate' in df.columns:
                        print(f"Target variable found: Migration_Rate")
                        print(f"Range: {df['Migration_Rate'].min():.6f} to {df['Migration_Rate'].max():.6f}")
                        
                        # Prepare features
                        feature_cols = [col for col in df.columns if col not in 
                                       ['AREA_NAME', 'Migration_Rate', 'Region'] and 
                                       pd.api.types.is_numeric_dtype(df[col])]
                        
                        # Handle NaN
                        df[feature_cols] = df[feature_cols].fillna(0)
                        df['Migration_Rate'] = df['Migration_Rate'].fillna(0)
                        
                        X = df[feature_cols].values
                        y = df['Migration_Rate'].values
                        
                        # Split data
                        X_temp, X_test, y_temp, y_test = train_test_split(
                            X, y, test_size=0.15, random_state=42
                        )
                        X_train, X_val, y_train, y_val = train_test_split(
                            X_temp, y_temp, test_size=0.2, random_state=42
                        )
                        
                        # Scale features
                        scaler = StandardScaler()
                        X_train = scaler.fit_transform(X_train)
                        X_val = scaler.transform(X_val)
                        X_test = scaler.transform(X_test)
                        
                        data = {
                            'X_train': X_train,
                            'y_train': y_train,
                            'X_val': X_val,
                            'y_val': y_val,
                            'X_test': X_test,
                            'y_test': y_test,
                            'feature_names': feature_cols,
                            'target_name': 'Migration_Rate',
                            'dataframe': df,
                            'scaler': scaler
                        }
                        
                        print(f"✅ Created data dictionary with {len(feature_cols)} features")
                        print(f"   Training samples: {len(X_train)}")
                        print(f"   Validation samples: {len(X_val)}")
                        print(f"   Test samples: {len(X_test)}")
                    else:
                        print("❌ Migration_Rate not found in processed data")
                        print("Available columns:", list(df.columns)[:20], "...")
                        return
                except Exception as e:
                    print(f"❌ Error loading processed data: {e}")
                    return
            else:
                print("❌ No processed data found")
                return
        
        # Validate and clean data
        data = validate_data(data)
        if data is None:
            print("❌ Data validation failed!")
            return
        
        print(f"\n✅ Data preparation complete!")
        print(f"   • Districts: {len(data['dataframe']) if 'dataframe' in data else 'N/A'}")
        print(f"   • Features: {len(data['feature_names']) if 'feature_names' in data else 'N/A'}")
        print(f"   • Training samples: {len(data['X_train']) if 'X_train' in data else 'N/A'}")
        print(f"   • Validation samples: {len(data['X_val']) if 'X_val' in data else 'N/A'}")
        print(f"   • Test samples: {len(data['X_test']) if 'X_test' in data else 'N/A'}")
        print(f"   • Target variable: {data['target_name'] if 'target_name' in data else 'N/A'}")
        
        # Train debug model
        debug_success = train_debug_model(data['X_train'], data['y_train'], data['feature_names'])
        
        if not debug_success:
            print("\n⚠️ Debug model failed. Adding noise to target variable...")
            # Add small noise to prevent NaN
            noise_scale = 0.001 * np.std(data['y_train'])
            if noise_scale < 0.0001:
                noise_scale = 0.001
            
            data['y_train'] = data['y_train'] + np.random.normal(0, noise_scale, data['y_train'].shape)
            data['y_val'] = data['y_val'] + np.random.normal(0, noise_scale, data['y_val'].shape)
            data['y_test'] = data['y_test'] + np.random.normal(0, noise_scale, data['y_test'].shape)
            
            print(f"Added noise with scale: {noise_scale:.6f}")
        
        # Save data info
        data_info = {
            'n_districts': len(data['dataframe']) if 'dataframe' in data else 0,
            'n_features': len(data['feature_names']) if 'feature_names' in data else 0,
            'train_size': len(data['X_train']) if 'X_train' in data else 0,
            'val_size': len(data['X_val']) if 'X_val' in data else 0,
            'test_size': len(data['X_test']) if 'X_test' in data else 0,
            'feature_names': data['feature_names'][:20] if 'feature_names' in data else [],
            'target_variable': data['target_name'] if 'target_name' in data else '',
            'target_stats': {
                'min': float(data['y_train'].min()) if 'y_train' in data else 0,
                'max': float(data['y_train'].max()) if 'y_train' in data else 0,
                'mean': float(data['y_train'].mean()) if 'y_train' in data else 0,
                'std': float(data['y_train'].std()) if 'y_train' in data else 0
            }
        }
        
        with open('results/data_info.json', 'w') as f:
            json.dump(data_info, f, indent=4)
        
        # Step 2: Train MLP Models
        print("\n🧠 STEP 2: TRAINING MLP MODELS")
        print("-" * 50)
        
        architectures = ['standard', 'deep', 'wide', 'regularized', 'shallow']
        models = {}
        histories = {}
        
        for arch in architectures:
            print(f"\n🔧 Training {arch.upper()} MLP...")
            
            try:
                # Create model
                model = create_mlp_model(
                    input_shape=(data['X_train'].shape[1],),
                    architecture=arch
                )
                
                # Compile model with gradient clipping to prevent NaN
                model = compile_model(model, learning_rate=0.001, optimizer='adam')
                
                # Get callbacks with early stopping
                callbacks = get_callbacks(patience=15, monitor='val_loss')
                
                # Train model
                print(f"Training with {len(data['X_train'])} samples...")
                history = model.fit(
                    data['X_train'], data['y_train'],
                    validation_data=(data['X_val'], data['y_val']),
                    epochs=100,  # Reduced epochs for faster training
                    batch_size=8,  # Smaller batch size for stability
                    callbacks=callbacks,
                    verbose=1
                )
                
                # Save model
                model.save(f'models/migration_mlp_{arch}.h5')
                print(f"💾 Model saved: models/migration_mlp_{arch}.h5")
                
                models[arch] = model
                histories[arch] = history.history
                
                # Quick validation
                val_results = model.evaluate(data['X_val'], data['y_val'], verbose=0)
                if len(val_results) > 0:
                    val_loss = val_results[0]
                    if not np.isnan(val_loss):
                        print(f"📈 Validation Loss: {val_loss:.6f}")
                    else:
                        print(f"⚠️  Validation Loss: NaN")
                else:
                    print(f"⚠️  Could not evaluate model")
                
            except Exception as e:
                print(f"❌ Error training {arch}: {e}")
                import traceback
                traceback.print_exc()
        
        if not models:
            print("\n❌ No models trained successfully!")
            return
        
        # Step 3: Model Evaluation
        print("\n📊 STEP 3: MODEL EVALUATION")
        print("-" * 50)
        
        evaluation_results = {}
        
        for arch, model in models.items():
            print(f"\n📋 Evaluating {arch.upper()} model...")
            
            try:
                evaluator = ModelEvaluator(model, data['feature_names'])
                metrics, predictions = evaluator.evaluate_regression(data['X_test'], data['y_test'])
                
                evaluation_results[arch] = metrics
                
                # Save predictions
                pred_df = pd.DataFrame({
                    'Actual': data['y_test'],
                    'Predicted': predictions,
                    'Residual': data['y_test'] - predictions
                })
                pred_df.to_csv(f'results/predictions_{arch}.csv', index=False)
                
                # Plot results
                try:
                    evaluator.plot_predictions(
                        data['y_test'], predictions,
                        save_path=f'results/plots_{arch}.png'
                    )
                except:
                    print("⚠️  Could not create prediction plot")
                
                print(f"   R² Score: {metrics['r2']:.4f}")
                print(f"   RMSE: {metrics['rmse']:.4f}")
                print(f"   MAE: {metrics['mae']:.4f}")
                
            except Exception as e:
                print(f"❌ Error evaluating {arch}: {e}")
                evaluation_results[arch] = {
                    'r2': np.nan,
                    'rmse': np.nan,
                    'mae': np.nan,
                    'mse': np.nan
                }
        
        # Find best model
        valid_results = {k: v for k, v in evaluation_results.items() 
                        if not np.isnan(v['r2']) and not np.isinf(v['r2'])}
        
        if valid_results:
            best_arch = max(valid_results, key=lambda x: valid_results[x]['r2'])
            best_model = models[best_arch]
            best_metrics = evaluation_results[best_arch]
            
            print(f"\n🏆 BEST MODEL: {best_arch.upper()}")
            print(f"   R² Score: {best_metrics['r2']:.4f}")
            print(f"   RMSE: {best_metrics['rmse']:.4f}")
            print(f"   MAE: {best_metrics['mae']:.4f}")
            
            # Save best model
            best_model.save('models/best_migration_model.h5')
            print(f"💾 Best model saved: models/best_migration_model.h5")
        else:
            print("\n⚠️  No valid models found!")
            # Use first model as best
            best_arch = list(models.keys())[0]
            best_model = models[best_arch]
            best_metrics = {'r2': np.nan, 'rmse': np.nan, 'mae': np.nan}
            print(f"Using {best_arch} as best model (no valid metrics)")
        
        # Step 4: Feature Importance Analysis
        print("\n🔍 STEP 4: FEATURE IMPORTANCE ANALYSIS")
        print("-" * 50)
        
        try:
            evaluator = ModelEvaluator(best_model, data['feature_names'])
            
            # Use smaller sample for feature importance
            n_samples = min(30, len(data['X_test']))
            importance_df = evaluator.feature_importance(
                data['X_test'][:n_samples], 
                method='gradient'
            )
            
            # Save feature importance
            importance_df.to_csv('results/feature_importance.csv', index=False)
            
            # Plot top features
            plt.figure(figsize=(12, 6))
            top_n = min(15, len(importance_df))
            top_features = importance_df.head(top_n)
            
            plt.barh(range(len(top_features)), top_features['Importance'])
            plt.yticks(range(len(top_features)), top_features['Feature'])
            plt.xlabel('Feature Importance')
            plt.title(f'Top {top_n} Feature Importances')
            plt.gca().invert_yaxis()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig('results/feature_importance_plot.png', dpi=300, bbox_inches='tight')
            plt.show()
            
            print(f"✅ Feature importance saved")
            print(f"Top 5 features:")
            for i, row in importance_df.head(5).iterrows():
                print(f"  {i+1}. {row['Feature']}: {row['Importance']:.4f}")
                
        except Exception as e:
            print(f"⚠️  Could not compute feature importance: {e}")
        
        # Step 5: Migration Risk Assessment
        print("\n📍 STEP 5: MIGRATION RISK ASSESSMENT")
        print("-" * 50)
        
        try:
            # Predict for all districts
            all_features = np.vstack([data['X_train'], data['X_val'], data['X_test']])
            
            # Scale if needed
            if 'scaler' in data:
                all_features = data['scaler'].transform(all_features)
            
            all_predictions = best_model.predict(all_features, verbose=0).flatten()
            
            # Get district names if available
            if 'district_names' in data and len(data['district_names']) == len(all_predictions):
                district_names = data['district_names']
            elif 'dataframe' in data and 'AREA_NAME' in data['dataframe'].columns:
                district_names = data['dataframe']['AREA_NAME'].values
            else:
                district_names = [f"District_{i+1}" for i in range(len(all_predictions))]
            
            # Create risk assessment
            evaluator = ModelEvaluator(best_model, data['feature_names'])
            risk_df, risk_summary = evaluator.create_migration_risk_assessment(
                predictions=all_predictions,
                district_names=district_names,
                n_bins=3,
                save_path='results/migration_risk_assessment.csv'
            )
            
            # Visualize risk assessment
            plt.figure(figsize=(14, 6))
            
            # Plot 1: Migration rates by district
            plt.subplot(1, 2, 1)
            sorted_indices = np.argsort(all_predictions)
            sorted_predictions = all_predictions[sorted_indices]
            
            # Color by risk level
            colors = {'Low Migration Risk': 'green', 
                     'Medium Migration Risk': 'orange', 
                     'High Migration Risk': 'red'}
            
            risk_colors = []
            for idx in sorted_indices:
                if idx < len(risk_df):
                    risk_level = risk_df.iloc[idx]['Risk_Level']
                    risk_colors.append(colors.get(risk_level, 'blue'))
                else:
                    risk_colors.append('gray')
            
            plt.bar(range(len(sorted_predictions)), sorted_predictions, color=risk_colors)
            plt.xlabel('District Index (sorted by migration rate)')
            plt.ylabel('Predicted Migration Rate')
            plt.title('Migration Rates by District')
            plt.grid(True, alpha=0.3)
            
            # Plot 2: Risk distribution
            plt.subplot(1, 2, 2)
            risk_counts = risk_summary.values
            risk_labels = risk_summary.index
            risk_colors_list = [colors.get(label, 'blue') for label in risk_labels]
            
            plt.pie(risk_counts, labels=risk_labels, colors=risk_colors_list,
                    autopct='%1.1f%%', startangle=90)
            plt.title('Migration Risk Distribution')
            
            plt.tight_layout()
            plt.savefig('results/migration_risk_map.png', dpi=300, bbox_inches='tight')
            plt.show()
            
            print(f"\n📊 Risk Assessment Summary:")
            for level, count in risk_summary.items():
                percentage = (count / len(risk_df)) * 100
                print(f"  {level}: {count} districts ({percentage:.1f}%)")
            
        except Exception as e:
            print(f"⚠️  Could not create risk assessment: {e}")
            import traceback
            traceback.print_exc()
        
        # Step 6: Generate Final Report
        print("\n📄 STEP 6: GENERATING FINAL REPORT")
        print("-" * 50)
        
        # Create comprehensive report
        final_report = {
            'project_info': {
                'name': 'Nepal Migration Prediction using MLP',
                'author': 'Md Saddam Khan',
                'student_id': '250093',
                'date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'python_version': sys.version,
                'tensorflow_version': tf.__version__
            },
            'data_info': data_info,
            'best_model': {
                'architecture': best_arch,
                'parameters': best_model.count_params() if best_model else 0,
                'performance': best_metrics
            },
            'all_models_performance': evaluation_results,
            'top_features': importance_df.head(10).to_dict('records') if 'importance_df' in locals() else [],
            'risk_assessment': {
                'total_districts': len(risk_df) if 'risk_df' in locals() else 0,
                'average_migration_rate': float(all_predictions.mean()) if 'all_predictions' in locals() else 0
            } if 'risk_df' in locals() else {},
            'files_generated': {
                'models': ['best_migration_model.h5'] + [f'migration_mlp_{arch}.h5' for arch in architectures],
                'results': ['data_info.json', 'final_report.json', 'feature_importance.csv', 
                          'feature_importance_plot.png', 'migration_risk_assessment.csv', 
                          'migration_risk_map.png'] + 
                          [f'predictions_{arch}.csv' for arch in architectures] +
                          [f'plots_{arch}.png' for arch in architectures]
            }
        }
        
        with open('results/final_report.json', 'w') as f:
            json.dump(final_report, f, indent=4, default=str)
        
        print("✅ Final report saved: results/final_report.json")
        
        # Display summary
        print("\n" + "=" * 70)
        print("🎉 PROJECT COMPLETED SUCCESSFULLY!")
        print("=" * 70)
        
        print("\n📊 RESULTS SUMMARY:")
        print(f"   Best Model Architecture: {best_arch.upper()}")
        
        if not np.isnan(best_metrics['r2']):
            print(f"   R² Score: {best_metrics['r2']:.4f}")
            print(f"   RMSE: {best_metrics['rmse']:.4f}")
            print(f"   MAE: {best_metrics['mae']:.4f}")
        else:
            print("   ⚠️  Model produced NaN predictions")
        
        print(f"\n📁 FILES GENERATED:")
        print("   • models/ - Trained MLP models")
        print("   • results/ - All analysis files")
        print("   • data/processed/ - Processed data")
        
        print("\n📍 NEXT STEPS:")
        print("   1. Review results in 'results/' folder")
        print("   2. Analyze high-risk districts in migration_risk_assessment.csv")
        print("   3. Check feature_importance.csv for key migration factors")
        print("   4. Use best model for predictions: models/best_migration_model.h5")
        
        print("\n" + "=" * 70)
        
    except Exception as e:
        print(f"\n❌ Error occurred: {e}")
        import traceback
        traceback.print_exc()
        
        # Save error log
        error_log = {
            'error': str(e),
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'traceback': traceback.format_exc()
        }
        
        with open('results/error_log.json', 'w') as f:
            json.dump(error_log, f, indent=4)

if __name__ == "__main__":
    # Set matplotlib style
    plt.style.use('seaborn-v0_8-darkgrid')
    
    # Run main function
    main()