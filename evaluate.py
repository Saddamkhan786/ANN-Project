import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import seaborn as sns

class ModelEvaluator:
    """Evaluate MLP model performance"""
    
    def __init__(self, model, feature_names):
        self.model = model
        self.feature_names = feature_names
    
    def evaluate_regression(self, X_test, y_test):
        """Evaluate regression model"""
        
        # Make predictions
        y_pred = self.model.predict(X_test).flatten()
        
        # Calculate metrics
        metrics = {
            'mse': mean_squared_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'mae': mean_absolute_error(y_test, y_pred),
            'r2': r2_score(y_test, y_pred)
        }
        
        return metrics, y_pred
    
    def plot_predictions(self, y_true, y_pred, save_path=None):
        """Plot predicted vs actual values"""
        
        plt.figure(figsize=(10, 6))
        
        # Scatter plot
        plt.scatter(y_true, y_pred, alpha=0.6, edgecolors='w', linewidth=0.5)
        
        # Perfect prediction line
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect Prediction')
        
        plt.xlabel('Actual Migration Rate')
        plt.ylabel('Predicted Migration Rate')
        plt.title('Actual vs Predicted Migration Rates')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Add metrics to plot
        r2 = r2_score(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        
        text_str = f'R² = {r2:.3f}\nRMSE = {rmse:.4f}'
        plt.text(0.05, 0.95, text_str, transform=plt.gca().transAxes,
                fontsize=12, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_residuals(self, y_true, y_pred, save_path=None):
        """Plot residuals"""
        
        residuals = y_true - y_pred
        
        plt.figure(figsize=(12, 4))
        
        # Residuals vs Predicted
        plt.subplot(1, 2, 1)
        plt.scatter(y_pred, residuals, alpha=0.6)
        plt.axhline(y=0, color='r', linestyle='--')
        plt.xlabel('Predicted Values')
        plt.ylabel('Residuals')
        plt.title('Residuals vs Predicted')
        plt.grid(True, alpha=0.3)
        
        # Histogram of residuals
        plt.subplot(1, 2, 2)
        plt.hist(residuals, bins=30, edgecolor='black', alpha=0.7)
        plt.xlabel('Residuals')
        plt.ylabel('Frequency')
        plt.title('Distribution of Residuals')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def feature_importance(self, X_sample, method='gradient'):
        """Calculate feature importance"""
        
        if method == 'gradient':
            return self._gradient_based_importance(X_sample)
        elif method == 'permutation':
            return self._permutation_importance(X_sample)
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def _gradient_based_importance(self, X_sample):
        """Calculate feature importance using gradients"""
        
        # Convert to tensor
        X_tensor = tf.convert_to_tensor(X_sample.astype(np.float32))
        
        # Calculate gradients
        with tf.GradientTape() as tape:
            tape.watch(X_tensor)
            predictions = self.model(X_tensor)
        
        # Get gradients
        gradients = tape.gradient(predictions, X_tensor)
        
        # Average absolute gradients across samples
        importance = np.abs(gradients.numpy()).mean(axis=0)
        
        # Create importance DataFrame
        importance_df = pd.DataFrame({
            'Feature': self.feature_names,
            'Importance': importance
        })
        
        # Sort by importance
        importance_df = importance_df.sort_values('Importance', ascending=False)
        
        return importance_df
    
    def _permutation_importance(self, X_sample, n_repeats=10):
        """Calculate permutation importance"""
        
        # Get baseline score
        baseline_pred = self.model.predict(X_sample).flatten()
        
        importance_scores = []
        
        for i, feature_name in enumerate(self.feature_names):
            scores = []
            
            for _ in range(n_repeats):
                # Shuffle the feature
                X_shuffled = X_sample.copy()
                np.random.shuffle(X_shuffled[:, i])
                
                # Make predictions with shuffled feature
                shuffled_pred = self.model.predict(X_shuffled).flatten()
                
                # Calculate score difference
                score_diff = np.mean(np.abs(baseline_pred - shuffled_pred))
                scores.append(score_diff)
            
            importance_scores.append(np.mean(scores))
        
        # Create importance DataFrame
        importance_df = pd.DataFrame({
            'Feature': self.feature_names,
            'Importance': importance_scores
        })
        
        # Sort by importance
        importance_df = importance_df.sort_values('Importance', ascending=False)
        
        return importance_df
    
    def create_migration_risk_assessment(self, predictions, district_names, 
                                        n_bins=3, save_path=None):
        """Create migration risk assessment by district"""
        
        # Create risk levels based on percentiles
        percentiles = np.linspace(0, 100, n_bins + 1)
        bin_edges = np.percentile(predictions, percentiles)
        
        # Create risk labels
        risk_labels = ['Low Migration Risk', 'Medium Migration Risk', 'High Migration Risk']
        if n_bins == 4:
            risk_labels = ['Very Low', 'Low', 'Medium', 'High']
        elif n_bins == 5:
            risk_labels = ['Very Low', 'Low', 'Medium', 'High', 'Very High']
        
        # Assign risk levels
        risk_levels = pd.cut(predictions, bins=bin_edges, labels=risk_labels, include_lowest=True)
        
        # Create assessment DataFrame
        risk_df = pd.DataFrame({
            'District': district_names,
            'Predicted_Migration_Rate': predictions,
            'Risk_Level': risk_levels
        })
        
        # Sort by migration rate
        risk_df = risk_df.sort_values('Predicted_Migration_Rate', ascending=False)
        
        # Summary statistics
        risk_summary = risk_df['Risk_Level'].value_counts().sort_index()
        
        print("\n📊 Migration Risk Assessment:")
        print("-" * 40)
        print(f"Total districts assessed: {len(risk_df)}")
        print(f"\nRisk Distribution:")
        for level, count in risk_summary.items():
            percentage = (count / len(risk_df)) * 100
            print(f"  {level}: {count} districts ({percentage:.1f}%)")
        
        print(f"\nTop 5 High-Risk Districts:")
        top_5 = risk_df.head(5)
        for _, row in top_5.iterrows():
            print(f"  {row['District']}: {row['Predicted_Migration_Rate']:.4f}")
        
        # Save if path provided
        if save_path:
            risk_df.to_csv(save_path, index=False)
            print(f"\n💾 Risk assessment saved to: {save_path}")
        
        return risk_df, risk_summary
    
    def plot_training_history(self, history, save_path=None):
        """Plot training history"""
        
        plt.figure(figsize=(12, 4))
        
        # Plot loss
        plt.subplot(1, 2, 1)
        plt.plot(history.history['loss'], label='Training Loss')
        plt.plot(history.history['val_loss'], label='Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training and Validation Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot MAE
        plt.subplot(1, 2, 2)
        plt.plot(history.history['mae'], label='Training MAE')
        plt.plot(history.history['val_mae'], label='Validation MAE')
        plt.xlabel('Epoch')
        plt.ylabel('MAE')
        plt.title('Training and Validation MAE')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()