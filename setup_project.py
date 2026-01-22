# Save this as setup_project.py in E:\ANN_Saddam
import os
import sys

print("Setting up Nepal Migration Prediction Project...")

# Create directory structure
directories = [
    'data/metadata',
    'data/processed',
    'data/raw',
    'models',
    'notebooks',
    'results',
    'src'
]

for dir_path in directories:
    os.makedirs(dir_path, exist_ok=True)
    print(f"✓ Created {dir_path}/")

# Create requirements.txt
requirements = '''tensorflow>=2.10.0
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
seaborn>=0.12.0
jupyter>=1.0.0
notebook>=6.5.0
jupyterlab>=4.0.0
pyyaml>=6.0
tqdm>=4.65.0
'''

with open('requirements.txt', 'w') as f:
    f.write(requirements)
print("✓ Created requirements.txt")

# Create src/__init__.py
with open('src/__init__.py', 'w') as f:
    f.write('''"""
Nepal Migration Prediction Package
"""

__version__ = "1.0.0"
__author__ = "Md Saddam Khan"
''')
print("✓ Created src/__init__.py")

# Create simple data_preprocessing.py in src folder
data_prep_code = '''import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

class NepalCensusDataProcessor:
    def __init__(self, data_dir='data'):
        self.data_dir = data_dir
        self.scaler = StandardScaler()
        
    def create_sample_data(self):
        """Create sample data for testing"""
        np.random.seed(42)
        
        # Create sample districts data
        districts = [f"District_{i}" for i in range(1, 78)]  # 77 districts
        
        # Create features
        data = {
            'District': districts,
            'Literacy_Rate': np.random.uniform(0.5, 0.95, 77),
            'Employment_Rate': np.random.uniform(0.4, 0.9, 77),
            'Electricity_Access': np.random.uniform(0.6, 1.0, 77),
            'Clean_Water': np.random.uniform(0.5, 0.95, 77),
            'House_Ownership': np.random.uniform(0.6, 0.95, 77),
            'Internet_Access': np.random.uniform(0.2, 0.8, 77),
            'Avg_Income': np.random.uniform(20000, 100000, 77),
        }
        
        df = pd.DataFrame(data)
        
        # Create migration rate target
        df['Migration_Rate'] = (
            0.4 * (1 - df['Employment_Rate']) +
            0.3 * df['Literacy_Rate'] +
            0.2 * (1 - df['Electricity_Access']) +
            0.1 * np.random.normal(0, 0.1, 77)
        )
        
        # Normalize to 0-1
        df['Migration_Rate'] = (df['Migration_Rate'] - df['Migration_Rate'].min()) / \\
                              (df['Migration_Rate'].max() - df['Migration_Rate'].min())
        
        return df
    
    def prepare_data(self):
        """Prepare training data"""
        print("Creating sample migration data...")
        df = self.create_sample_data()
        
        # Features and target
        feature_cols = [col for col in df.columns if col not in ['District', 'Migration_Rate']]
        X = df[feature_cols].values
        y = df['Migration_Rate'].values
        
        # Split data
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=0.3, random_state=42
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.5, random_state=42
        )
        
        # Scale features
        X_train = self.scaler.fit_transform(X_train)
        X_val = self.scaler.transform(X_val)
        X_test = self.scaler.transform(X_test)
        
        return {
            'X_train': X_train, 'X_val': X_val, 'X_test': X_test,
            'y_train': y_train, 'y_val': y_val, 'y_test': y_test,
            'feature_names': feature_cols,
            'district_names': df['District'].tolist(),
            'dataframe': df
        }
'''

with open('src/data_preprocessing.py', 'w') as f:
    f.write(data_prep_code)
print("✓ Created src/data_preprocessing.py")

# Create simple model_architectures.py
model_code = '''import tensorflow as tf
from tensorflow.keras import layers, models

def create_mlp_model(input_shape, architecture='standard'):
    """Create MLP model"""
    
    model = models.Sequential()
    model.add(layers.Input(shape=input_shape))
    
    if architecture == 'standard':
        model.add(layers.Dense(64, activation='relu'))
        model.add(layers.Dropout(0.3))
        model.add(layers.Dense(32, activation='relu'))
        model.add(layers.Dropout(0.2))
        model.add(layers.Dense(16, activation='relu'))
    elif architecture == 'deep':
        model.add(layers.Dense(128, activation='relu'))
        model.add(layers.BatchNormalization())
        model.add(layers.Dropout(0.4))
        model.add(layers.Dense(64, activation='relu'))
        model.add(layers.BatchNormalization())
        model.add(layers.Dropout(0.3))
        model.add(layers.Dense(32, activation='relu'))
        model.add(layers.Dense(16, activation='relu'))
    elif architecture == 'wide':
        model.add(layers.Dense(256, activation='relu'))
        model.add(layers.Dropout(0.5))
        model.add(layers.Dense(128, activation='relu'))
        model.add(layers.Dropout(0.4))
        model.add(layers.Dense(64, activation='relu'))
    else:  # shallow
        model.add(layers.Dense(32, activation='relu'))
        model.add(layers.Dropout(0.2))
        model.add(layers.Dense(16, activation='relu'))
    
    model.add(layers.Dense(1))  # Output layer
    
    return model

def compile_model(model, learning_rate=0.001):
    """Compile model"""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='mse',
        metrics=['mae', 'mse']
    )
    return model
'''

with open('src/model_architectures.py', 'w') as f:
    f.write(model_code)
print("✓ Created src/model_architectures.py")

# Create simple evaluate.py
eval_code = '''import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

class ModelEvaluator:
    def __init__(self, model, feature_names=None):
        self.model = model
        self.feature_names = feature_names
    
    def evaluate(self, X_test, y_test):
        """Evaluate model"""
        y_pred = self.model.predict(X_test).flatten()
        
        metrics = {
            'mse': mean_squared_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'mae': mean_absolute_error(y_test, y_pred),
            'r2': r2_score(y_test, y_pred)
        }
        
        return metrics, y_pred
    
    def plot_results(self, y_test, y_pred, title="Predictions vs Actual"):
        """Plot predictions"""
        plt.figure(figsize=(10, 4))
        
        plt.subplot(1, 2, 1)
        plt.scatter(y_test, y_pred, alpha=0.6)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
        plt.xlabel('Actual')
        plt.ylabel('Predicted')
        plt.title(title)
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        residuals = y_test - y_pred
        plt.hist(residuals, bins=20, alpha=0.7, edgecolor='black')
        plt.xlabel('Residuals')
        plt.ylabel('Frequency')
        plt.title('Error Distribution')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
'''

with open('src/evaluate.py', 'w') as f:
    f.write(eval_code)
print("✓ Created src/evaluate.py")

# Create simple main.py
main_code = '''import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

# Set seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

print("=" * 60)
print("NEPAL MIGRATION PREDICTION USING MLP")
print("=" * 60)

# Import our modules
from src.data_preprocessing import NepalCensusDataProcessor
from src.model_architectures import create_mlp_model, compile_model
from src.evaluate import ModelEvaluator

# Step 1: Prepare data
print("\\n[1] Preparing data...")
processor = NepalCensusDataProcessor()
data = processor.prepare_data()

print(f"   Districts: {len(data['dataframe'])}")
print(f"   Features: {len(data['feature_names'])}")
print(f"   Training samples: {len(data['X_train'])}")
print(f"   Test samples: {len(data['X_test'])}")

# Step 2: Train different MLP architectures
print("\\n[2] Training MLP models...")

architectures = ['standard', 'deep', 'wide', 'shallow']
results = {}

for arch in architectures:
    print(f"\\n   Training {arch} architecture...")
    
    # Create model
    model = create_mlp_model(
        input_shape=(data['X_train'].shape[1],),
        architecture=arch
    )
    
    # Compile model
    model = compile_model(model, learning_rate=0.001)
    
    print(f"     Parameters: {model.count_params():,}")
    
    # Train model
    history = model.fit(
        data['X_train'], data['y_train'],
        validation_data=(data['X_val'], data['y_val']),
        epochs=50,
        batch_size=16,
        verbose=0
    )
    
    # Evaluate
    evaluator = ModelEvaluator(model, data['feature_names'])
    metrics, y_pred = evaluator.evaluate(data['X_test'], data['y_test'])
    
    results[arch] = {
        'model': model,
        'metrics': metrics,
        'history': history.history,
        'predictions': y_pred
    }
    
    print(f"     R²: {metrics['r2']:.4f}, RMSE: {metrics['rmse']:.4f}")

# Step 3: Find best model
print("\\n[3] Analyzing results...")

best_arch = max(results, key=lambda x: results[x]['metrics']['r2'])
best_result = results[best_arch]

print(f"\\n   Best model: {best_arch}")
print(f"   R² Score: {best_result['metrics']['r2']:.4f}")
print(f"   RMSE: {best_result['metrics']['rmse']:.4f}")

# Step 4: Visualize results
print("\\n[4] Creating visualizations...")

# Create results directory
import os
os.makedirs('results', exist_ok=True)

# Plot training history for best model
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(best_result['history']['loss'], label='Training Loss')
plt.plot(best_result['history']['val_loss'], label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title(f'Training History ({best_arch})')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot predictions vs actual
evaluator = ModelEvaluator(best_result['model'])
evaluator.plot_results(data['y_test'], best_result['predictions'], 
                      title=f'Best Model: {best_arch}')

# Save the plot
plt.savefig('results/model_results.png', dpi=300, bbox_inches='tight')

# Step 5: Feature importance
print("\\n[5] Analyzing feature importance...")

# Get weights from first layer
weights = best_result['model'].layers[1].get_weights()[0]
importance = np.mean(np.abs(weights), axis=1)

# Create importance dataframe
importance_df = pd.DataFrame({
    'Feature': data['feature_names'],
    'Importance': importance[:len(data['feature_names'])]
}).sort_values('Importance', ascending=False)

print("\\nTop 5 important features:")
for i, row in importance_df.head(5).iterrows():
    print(f"   {i+1}. {row['Feature']}: {row['Importance']:.4f}")

# Plot feature importance
plt.figure(figsize=(10, 6))
top_features = importance_df.head(10)
plt.barh(range(len(top_features)), top_features['Importance'])
plt.yticks(range(len(top_features)), top_features['Feature'])
plt.xlabel('Feature Importance')
plt.title('Top 10 Feature Importances')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('results/feature_importance.png', dpi=300, bbox_inches='tight')
plt.show()

# Step 6: Save results
print("\\n[6] Saving results...")

# Save model
os.makedirs('models', exist_ok=True)
best_result['model'].save('models/best_migration_model.h5')

# Save predictions
predictions_df = pd.DataFrame({
    'Actual': data['y_test'],
    'Predicted': best_result['predictions'],
    'Residual': data['y_test'] - best_result['predictions']
})
predictions_df.to_csv('results/predictions.csv', index=False)

# Save feature importance
importance_df.to_csv('results/feature_importance.csv', index=False)

# Save model comparison
comparison_data = []
for arch in architectures:
    comparison_data.append({
        'Architecture': arch,
        'R2_Score': results[arch]['metrics']['r2'],
        'RMSE': results[arch]['metrics']['rmse'],
        'MAE': results[arch]['metrics']['mae']
    })

comparison_df = pd.DataFrame(comparison_data)
comparison_df.to_csv('results/model_comparison.csv', index=False)

print("\\n" + "=" * 60)
print("PROJECT COMPLETED SUCCESSFULLY!")
print("=" * 60)

print("\\n📁 Files created:")
print("   • models/best_migration_model.h5 - Trained model")
print("   • results/model_results.png - Training and prediction plots")
print("   • results/feature_importance.png - Feature importance")
print("   • results/predictions.csv - Prediction results")
print("   • results/feature_importance.csv - Feature importance values")
print("   • results/model_comparison.csv - Model comparison")

print("\\n📊 Final Results:")
print(f"   Best Architecture: {best_arch}")
print(f"   R² Score: {best_result['metrics']['r2']:.4f}")
print(f"   RMSE: {best_result['metrics']['rmse']:.4f}")

print("\\n🔑 Key Migration Factors:")
for i, row in importance_df.head(3).iterrows():
    print(f"   {i+1}. {row['Feature']} (Importance: {row['Importance']:.4f})")
'''

with open('main.py', 'w') as f:
    f.write(main_code)
print("✓ Created main.py")

# Create notebook files
notebooks = {
    '01_data_exploration.ipynb': '''{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Data Exploration - Nepal Migration Prediction"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "import pandas as pd\n",
    "import numpy as np\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "import os\n",
    "import sys\n",
    "\n",
    "# Add parent directory to path to import src\n",
    "sys.path.append('..')\n",
    "\n",
    "from src.data_preprocessing import NepalCensusDataProcessor\n",
    "\n",
    "# Create sample data\n",
    "processor = NepalCensusDataProcessor()\n",
    "df = processor.create_sample_data()\n",
    "\n",
    "print(f\"Dataset shape: {df.shape}\")\n",
    "print(f\"\\nColumns: {list(df.columns)}\")\n",
    "print(\"\\nFirst 5 rows:\")\n",
    "df.head()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Basic statistics\n",
    "print(\"Basic Statistics:\")\n",
    "df.describe()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Distribution of migration rate\n",
    "plt.figure(figsize=(10, 5))\n",
    "\n",
    "plt.subplot(1, 2, 1)\n",
    "plt.hist(df['Migration_Rate'], bins=20, alpha=0.7, edgecolor='black')\n",
    "plt.xlabel('Migration Rate')\n",
    "plt.ylabel('Frequency')\n",
    "plt.title('Distribution of Migration Rate')\n",
    "plt.grid(True, alpha=0.3)\n",
    "\n",
    "plt.subplot(1, 2, 2)\n",
    "plt.scatter(df['Literacy_Rate'], df['Migration_Rate'], alpha=0.6)\n",
    "plt.xlabel('Literacy Rate')\n",
    "plt.ylabel('Migration Rate')\n",
    "plt.title('Literacy vs Migration')\n",
    "plt.grid(True, alpha=0.3)\n",
    "\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Correlation matrix\n",
    "plt.figure(figsize=(10, 8))\n",
    "corr_matrix = df.drop('District', axis=1).corr()\n",
    "sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0)\n",
    "plt.title('Correlation Matrix')\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 2
}''',
    
    '02_feature_engineering.ipynb': '''{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Feature Engineering - Nepal Migration Prediction"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "import pandas as pd\n",
    "import numpy as np\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "import sys\n",
    "\n",
    "sys.path.append('..')\n",
    "\n",
    "from src.data_preprocessing import NepalCensusDataProcessor\n",
    "\n",
    "# Prepare full dataset\n",
    "processor = NepalCensusDataProcessor()\n",
    "data = processor.prepare_data()\n",
    "df = data['dataframe']\n",
    "\n",
    "print(f\"Dataset shape: {df.shape}\")\n",
    "print(f\"\\nFeatures used: {len(data['feature_names'])}\")\n",
    "print(f\"\\nFeature names: {data['feature_names']}\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Create new features\n",
    "print(\"Creating engineered features...\")\n",
    "\n",
    "# Example: Create composite indices\n",
    "df['Development_Index'] = (df['Literacy_Rate'] + df['Employment_Rate'] + df['Electricity_Access']) / 3\n",
    "df['Economic_Index'] = df['Avg_Income'] / 1000  # Scale income\n",
    "\n",
    "# Check correlation with target\n",
    "new_features = ['Development_Index', 'Economic_Index']\n",
    "correlations = df[['Migration_Rate'] + new_features].corr()['Migration_Rate'].drop('Migration_Rate')\n",
    "\n",
    "print(\"\\nCorrelation of new features with Migration Rate:\")\n",
    "for feature, corr in correlations.items():\n",
    "    print(f\"  {feature}: {corr:.4f}\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Visualize relationships\n",
    "fig, axes = plt.subplots(2, 3, figsize=(15, 8))\n",
    "axes = axes.flatten()\n",
    "\n",
    "features_to_plot = ['Literacy_Rate', 'Employment_Rate', 'Electricity_Access', \n",
    "                    'Clean_Water', 'House_Ownership', 'Development_Index']\n",
    "\n",
    "for i, feature in enumerate(features_to_plot[:6]):\n",
    "    axes[i].scatter(df[feature], df['Migration_Rate'], alpha=0.6)\n",
    "    axes[i].set_xlabel(feature)\n",
    "    axes[i].set_ylabel('Migration Rate')\n",
    "    axes[i].set_title(f'{feature} vs Migration')\n",
    "    axes[i].grid(True, alpha=0.3)\n",
    "\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 2
}''',
    
    '03_model_training.ipynb': '''{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Model Training - Nepal Migration Prediction"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "import numpy as np\n",
    "import pandas as pd\n",
    "import matplotlib.pyplot as plt\n",
    "import tensorflow as tf\n",
    "import sys\n",
    "\n",
    "sys.path.append('..')\n",
    "\n",
    "from src.data_preprocessing import NepalCensusDataProcessor\n",
    "from src.model_architectures import create_mlp_model, compile_model\n",
    "\n",
    "# Set random seeds\n",
    "np.random.seed(42)\n",
    "tf.random.set_seed(42)\n",
    "\n",
    "# Prepare data\n",
    "processor = NepalCensusDataProcessor()\n",
    "data = processor.prepare_data()\n",
    "\n",
    "print(f\"Training samples: {data['X_train'].shape}\")\n",
    "print(f\"Validation samples: {data['X_val'].shape}\")\n",
    "print(f\"Test samples: {data['X_test'].shape}\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Train different architectures\n",
    "architectures = ['standard', 'deep', 'wide', 'shallow']\n",
    "histories = {}\n",
    "models = {}\n",
    "\n",
    "for arch in architectures:\n",
    "    print(f\"\\nTraining {arch} MLP...\")\n",
    "    \n",
    "    # Create model\n",
    "    model = create_mlp_model(\n",
    "        input_shape=(data['X_train'].shape[1],),\n",
    "        architecture=arch\n",
    "    )\n",
    "    \n",
    "    # Compile model\n",
    "    model = compile_model(model, learning_rate=0.001)\n",
    "    \n",
    "    print(f\"  Parameters: {model.count_params():,}\")\n",
    "    \n",
    "    # Train model\n",
    "    history = model.fit(\n",
    "        data['X_train'], data['y_train'],\n",
    "        validation_data=(data['X_val'], data['y_val']),\n",
    "        epochs=50,\n",
    "        batch_size=16,\n",
    "        verbose=0\n",
    "    )\n",
    "    \n",
    "    histories[arch] = history.history\n",
    "    models[arch] = model\n",
    "    \n",
    "    print(f\"  Final training loss: {history.history['loss'][-1]:.4f}\")\n",
    "    print(f\"  Final validation loss: {history.history['val_loss'][-1]:.4f}\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Plot training history\n",
    "plt.figure(figsize=(12, 8))\n",
    "\n",
    "for i, arch in enumerate(architectures):\n",
    "    plt.subplot(2, 2, i+1)\n",
    "    plt.plot(histories[arch]['loss'], label='Training')\n",
    "    plt.plot(histories[arch]['val_loss'], label='Validation')\n",
    "    plt.xlabel('Epoch')\n",
    "    plt.ylabel('Loss')\n",
    "    plt.title(f'{arch.capitalize()} MLP')\n",
    "    plt.legend()\n",
    "    plt.grid(True, alpha=0.3)\n",
    "\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 2
}''',
    
    '04_results_analysis.ipynb': '''{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Results Analysis - Nepal Migration Prediction"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "import pandas as pd\n",
    "import numpy as np\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "from sklearn.metrics import mean_squared_error, r2_score\n",
    "import sys\n",
    "\n",
    "sys.path.append('..')\n",
    "\n",
    "from src.data_preprocessing import NepalCensusDataProcessor\n",
    "from src.model_architectures import create_mlp_model, compile_model\n",
    "from src.evaluate import ModelEvaluator\n",
    "\n",
    "# Prepare data\n",
    "processor = NepalCensusDataProcessor()\n",
    "data = processor.prepare_data()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Load or recreate models\n",
    "architectures = ['standard', 'deep', 'wide', 'shallow']\n",
    "results = {}\n",
    "\n",
    "for arch in architectures:\n",
    "    print(f\"Evaluating {arch} model...\")\n",
    "    \n",
    "    # Create and train model\n",
    "    model = create_mlp_model(\n",
    "        input_shape=(data['X_train'].shape[1],),\n",
    "        architecture=arch\n",
    "    )\n",
    "    model = compile_model(model)\n",
    "    \n",
    "    # Quick training\n",
    "    model.fit(\n",
    "        data['X_train'], data['y_train'],\n",
    "        epochs=30,\n",
    "        batch_size=16,\n",
    "        verbose=0\n",
    "    )\n",
    "    \n",
    "    # Evaluate\n",
    "    evaluator = ModelEvaluator(model, data['feature_names'])\n",
    "    metrics, y_pred = evaluator.evaluate(data['X_test'], data['y_test'])\n",
    "    \n",
    "    results[arch] = {\n",
    "        'metrics': metrics,\n",
    "        'predictions': y_pred\n",
    "    }\n",
    "    \n",
    "    print(f\"  R²: {metrics['r2']:.4f}, RMSE: {metrics['rmse']:.4f}\\n\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Create comparison dataframe\n",
    "comparison_data = []\n",
    "for arch in architectures:\n",
    "    comparison_data.append({\n",
    "        'Architecture': arch.capitalize(),\n",
    "        'R² Score': results[arch]['metrics']['r2'],\n",
    "        'RMSE': results[arch]['metrics']['rmse'],\n",
    "        'MAE': results[arch]['metrics']['mae']\n",
    "    })\n",
    "\n",
    "comparison_df = pd.DataFrame(comparison_data)\n",
    "print(\"Model Comparison:\")\n",
    "display(comparison_df)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Visualize comparison\n",
    "plt.figure(figsize=(10, 5))\n",
    "\n",
    "x = np.arange(len(architectures))\n",
    "width = 0.25\n",
    "\n",
    "plt.bar(x - width, comparison_df['R² Score'], width, label='R² Score', color='green')\n",
    "plt.bar(x, comparison_df['RMSE'], width, label='RMSE', color='orange')\n",
    "plt.bar(x + width, comparison_df['MAE'], width, label='MAE', color='blue')\n",
    "\n",
    "plt.xlabel('MLP Architecture')\n",
    "plt.ylabel('Score')\n",
    "plt.title('Model Performance Comparison')\n",
    "plt.xticks(x, [arch.capitalize() for arch in architectures])\n",
    "plt.legend()\n",
    "plt.grid(True, alpha=0.3)\n",
    "\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 2
}'''
}

# Create notebook files
for notebook_name, notebook_content in notebooks.items():
    with open(f'notebooks/{notebookname}', 'w') as f:
        f.write(notebook_content)
    print(f"✓ Created notebooks/{notebook_name}")

# Create config.yaml
config = '''project:
  name: "Nepal Migration Prediction"
  author: "Md Saddam Khan"
  student_id: "250093"
  date: "2026-01-21"

model:
  architectures: ["standard", "deep", "wide", "shallow"]
  learning_rate: 0.001
  epochs: 50
  batch_size: 16
'''

with open('config.yaml', 'w') as f:
    f.write(config)
print("✓ Created config.yaml")
