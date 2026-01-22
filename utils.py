# src/utils.py
import logging
import json
import pickle
import yaml
import os
from datetime import datetime
import numpy as np
import pandas as pd

def setup_logging(log_file='training.log'):
    """Setup logging configuration"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def save_results(results, filename, format='json'):
    """Save results in various formats"""
    os.makedirs('results', exist_ok=True)
    filepath = os.path.join('results', filename)
    
    if format == 'json':
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=4, default=str)
    elif format == 'csv' and isinstance(results, pd.DataFrame):
        results.to_csv(filepath, index=False)
    elif format == 'pkl':
        with open(filepath, 'wb') as f:
            pickle.dump(results, f)
    
    logging.info(f"Results saved to {filepath}")
    return filepath

def load_config(config_path='config.yaml'):
    """Load configuration file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def save_config(config, config_path='config.yaml'):
    """Save configuration file"""
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)

def create_experiment_dir(experiment_name):
    """Create directory for experiment results"""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    exp_dir = os.path.join('results', f"{experiment_name}_{timestamp}")
    os.makedirs(exp_dir, exist_ok=True)
    return exp_dir

def calculate_metrics(y_true, y_pred):
    """Calculate regression metrics"""
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    return {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'r2': r2
    }

def plot_to_file(fig, filename, dpi=300):
    """Save matplotlib figure to file"""
    os.makedirs('results', exist_ok=True)
    filepath = os.path.join('results', filename)
    fig.savefig(filepath, dpi=dpi, bbox_inches='tight')
    logging.info(f"Figure saved to {filepath}")
    return filepath