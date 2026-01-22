import tensorflow as tf
import keras
from keras import layers, models, regularizers
from keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

def create_mlp_model(input_shape, architecture='standard'):
    """
    Create MLP model with different architectures
    
    Args:
        input_shape: Shape of input features
        architecture: Type of MLP architecture
            - 'standard': 2 hidden layers (64, 32)
            - 'deep': 4 hidden layers (128, 64, 32, 16)
            - 'wide': 2 wide hidden layers (256, 128)
            - 'regularized': With dropout and L2 regularization
            - 'shallow': 1 hidden layer (32)
    """
    
    model = models.Sequential()
    model.add(layers.Input(shape=input_shape))
    
    if architecture == 'standard':
        # Standard MLP: 2 hidden layers
        model.add(layers.Dense(64, activation='relu', name='hidden1'))
        model.add(layers.Dense(32, activation='relu', name='hidden2'))
        
    elif architecture == 'deep':
        # Deep MLP: 4 hidden layers
        model.add(layers.Dense(128, activation='relu', name='hidden1'))
        model.add(layers.Dense(64, activation='relu', name='hidden2'))
        model.add(layers.Dense(32, activation='relu', name='hidden3'))
        model.add(layers.Dense(16, activation='relu', name='hidden4'))
        
    elif architecture == 'wide':
        # Wide MLP: Wide layers
        model.add(layers.Dense(256, activation='relu', name='hidden1'))
        model.add(layers.Dense(128, activation='relu', name='hidden2'))
        
    elif architecture == 'regularized':
        # Regularized MLP: With dropout and L2
        model.add(layers.Dense(64, activation='relu', 
                              kernel_regularizer=regularizers.l2(0.001),
                              name='hidden1'))
        model.add(layers.Dropout(0.3))
        model.add(layers.Dense(32, activation='relu',
                              kernel_regularizer=regularizers.l2(0.001),
                              name='hidden2'))
        model.add(layers.Dropout(0.2))
        
    elif architecture == 'shallow':
        # Shallow MLP: 1 hidden layer
        model.add(layers.Dense(32, activation='relu', name='hidden1'))
        
    else:
        raise ValueError(f"Unknown architecture: {architecture}")
    
    # Output layer (regression)
    model.add(layers.Dense(1, activation='linear', name='output'))
    
    print(f"✅ Created {architecture} MLP with {model.count_params():,} parameters")
    
    return model

def compile_model(model, learning_rate=0.001, optimizer='adam'):
    """Compile the MLP model"""
    
    if optimizer == 'adam':
        opt = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    elif optimizer == 'sgd':
        opt = tf.keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9)
    elif optimizer == 'rmsprop':
        opt = tf.keras.optimizers.RMSprop(learning_rate=learning_rate)
    else:
        opt = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    
    model.compile(
        optimizer=opt,
        loss='mse',  # Mean Squared Error for regression
        metrics=['mae', 'mse']  # Mean Absolute Error & MSE
    )
    
    print(f"✅ Compiled model with {optimizer} optimizer (LR={learning_rate})")
    
    return model

def get_callbacks(patience=20, monitor='val_loss'):
    """Get training callbacks"""
    
    callbacks = [
        # Early stopping to prevent overfitting
        EarlyStopping(
            monitor=monitor,
            patience=patience,
            restore_best_weights=True,
            verbose=1
        ),
        
        # Reduce learning rate when plateau
        ReduceLROnPlateau(
            monitor=monitor,
            factor=0.5,
            patience=10,
            min_lr=1e-6,
            verbose=1
        ),
        
        # Save best model
        ModelCheckpoint(
            filepath='models/best_model_temp.h5',
            monitor=monitor,
            save_best_only=True,
            verbose=0
        )
    ]
    
    return callbacks

def create_custom_mlp(input_shape, hidden_layers=[64, 32], 
                      dropout_rate=0.0, l2_reg=0.0, 
                      activation='relu'):
    """
    Create custom MLP with specified parameters
    
    Args:
        input_shape: Shape of input features
        hidden_layers: List of neurons in each hidden layer
        dropout_rate: Dropout rate (0 for no dropout)
        l2_reg: L2 regularization strength
        activation: Activation function
    """
    
    model = models.Sequential()
    model.add(layers.Input(shape=input_shape))
    
    for i, neurons in enumerate(hidden_layers):
        # Add hidden layer
        if l2_reg > 0:
            model.add(layers.Dense(
                neurons, 
                activation=activation,
                kernel_regularizer=regularizers.l2(l2_reg),
                name=f'hidden_{i+1}'
            ))
        else:
            model.add(layers.Dense(
                neurons, 
                activation=activation,
                name=f'hidden_{i+1}'
            ))
        
        # Add dropout if specified
        if dropout_rate > 0:
            model.add(layers.Dropout(dropout_rate))
    
    # Output layer
    model.add(layers.Dense(1, activation='linear', name='output'))
    
    print(f"✅ Created custom MLP with {model.count_params():,} parameters")
    print(f"   Architecture: {hidden_layers}")
    print(f"   Dropout: {dropout_rate}, L2: {l2_reg}, Activation: {activation}")
    
    return model