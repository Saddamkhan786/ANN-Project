# src/train.py
import tensorflow as tf
import numpy as np
from sklearn.model_selection import KFold
import logging
from datetime import datetime
import os

logger = logging.getLogger(__name__)

class ModelTrainer:
    """Trainer for MLP models"""
    
    def __init__(self, config=None):
        self.config = config or {}
        self.history = None
        self.models = {}
        
    def train_single_model(self, model, X_train, y_train, X_val, y_val, 
                          epochs=100, batch_size=16):
        """Train a single model"""
        logger.info(f"Training model with {epochs} epochs, batch size {batch_size}")
        
        callbacks = self._create_callbacks()
        
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=self.config.get('verbose', 1)
        )
        
        self.history = history
        return history
    
    def train_with_cv(self, model_builder, X, y, n_splits=5, 
                     epochs=100, batch_size=16):
        """Train model with cross-validation"""
        logger.info(f"Training with {n_splits}-fold cross-validation")
        
        kfold = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        cv_scores = []
        fold_models = []
        
        for fold, (train_idx, val_idx) in enumerate(kfold.split(X, y)):
            logger.info(f"Fold {fold + 1}/{n_splits}")
            
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # Build fresh model for each fold
            model = model_builder()
            
            history = model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                epochs=epochs,
                batch_size=batch_size,
                callbacks=self._create_callbacks(),
                verbose=0
            )
            
            # Evaluate
            scores = model.evaluate(X_val, y_val, verbose=0)
            cv_scores.append(scores)
            fold_models.append(model)
            
            logger.info(f"  Fold {fold + 1} - Val Loss: {scores[0]:.4f}")
        
        avg_scores = np.mean(cv_scores, axis=0)
        logger.info(f"CV Average - Val Loss: {avg_scores[0]:.4f}")
        
        return cv_scores, fold_models
    
    def hyperparameter_tuning(self, X_train, y_train, X_val, y_val, 
                             param_grid=None):
        """Perform hyperparameter tuning"""
        logger.info("Starting hyperparameter tuning")
        
        if param_grid is None:
            param_grid = {
                'learning_rate': [0.001, 0.0001, 0.01],
                'batch_size': [8, 16, 32],
                'architecture': ['standard', 'deep', 'wide', 'regularized']
            }
        
        best_score = float('inf')
        best_params = {}
        results = []
        
        from src.model_architectures import MLPFactory
        
        for arch in param_grid['architecture']:
            for lr in param_grid['learning_rate']:
                for batch_size in param_grid['batch_size']:
                    logger.info(f"Testing: arch={arch}, lr={lr}, batch={batch_size}")
                    
                    model = MLPFactory.create_mlp(
                        input_shape=(X_train.shape[1],),
                        architecture=arch
                    )
                    
                    model = MLPFactory.compile_model(
                        model, optimizer='adam', learning_rate=lr
                    )
                    
                    history = model.fit(
                        X_train, y_train,
                        validation_data=(X_val, y_val),
                        epochs=50,  # Quick training for tuning
                        batch_size=batch_size,
                        verbose=0
                    )
                    
                    val_loss = history.history['val_loss'][-1]
                    results.append({
                        'architecture': arch,
                        'learning_rate': lr,
                        'batch_size': batch_size,
                        'val_loss': val_loss
                    })
                    
                    if val_loss < best_score:
                        best_score = val_loss
                        best_params = {
                            'architecture': arch,
                            'learning_rate': lr,
                            'batch_size': batch_size,
                            'val_loss': val_loss
                        }
        
        logger.info(f"Best parameters: {best_params}")
        return best_params, results
    
    def _create_callbacks(self):
        """Create training callbacks"""
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=self.config.get('early_stopping_patience', 20),
                restore_best_weights=True,
                verbose=1
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=10,
                min_lr=1e-6,
                verbose=1
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=os.path.join('models', 'best_model_checkpoint.h5'),
                monitor='val_loss',
                save_best_only=True,
                verbose=1
            ),
            tf.keras.callbacks.CSVLogger(
                filename='training.log',
                separator=',',
                append=True
            )
        ]
        
        return callbacks
    
    def save_model(self, model, filename):
        """Save trained model"""
        os.makedirs('models', exist_ok=True)
        filepath = os.path.join('models', filename)
        model.save(filepath)
        logger.info(f"Model saved to {filepath}")
        return filepath
    
    def load_model(self, filename):
        """Load trained model"""
        filepath = os.path.join('models', filename)
        model = tf.keras.models.load_model(filepath)
        logger.info(f"Model loaded from {filepath}")
        return model