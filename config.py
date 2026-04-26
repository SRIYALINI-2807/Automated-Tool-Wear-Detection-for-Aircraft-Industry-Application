"""
Configuration settings for the Tool Wear Prediction System
"""

# Data configuration
DATA_PATH = 'fixed_good_dataset.csv'
TARGET_COLUMN = 'Tool_Wear_mm'
MODEL_SAVE_PATH = 'high_performance_tool_wear_model.keras'
SCALER_SAVE_PATH = 'high_performance_scaler.save'

# Model architecture
TIMESTEPS = 15
BATCH_SIZE = 32
EPOCHS = 100

# Data splitting
TEST_SIZE = 0.15
VAL_SIZE = 0.15

# Feature configuration (based on correlation analysis)
STRONG_FEATURES = ['Vib_RMS', 'Temp_Max', 'AE_RMS', 'Cutting_Force', 'Feed_Rate', 'Spindle_Speed']

# Model architecture parameters
LSTM_LAYERS = [
    {'units': 64, 'return_sequences': True, 'dropout': 0.2},
    {'units': 32, 'return_sequences': False, 'dropout': 0.2}
]

DENSE_LAYERS = [
    {'units': 32, 'activation': 'relu', 'dropout': 0.1},
    {'units': 16, 'activation': 'relu'}
]

# Training parameters
LEARNING_RATE = 0.001
OPTIMIZER = 'adam'
LOSS = 'mse'
METRICS = ['mae', 'mse']

# Callback configurations
EARLY_STOPPING_CONFIG = {
    'monitor': 'val_loss',
    'patience': 25,
    'restore_best_weights': True,
    'min_delta': 0.0001
}

MODEL_CHECKPOINT_CONFIG = {
    'monitor': 'val_loss',
    'save_best_only': True,
    'save_weights_only': False
}

REDUCE_LR_CONFIG = {
    'monitor': 'val_loss',
    'factor': 0.5,
    'patience': 15,
    'min_lr': 1e-7
}

# Performance thresholds
PERFORMANCE_THRESHOLDS = {
    'world_class_r2': 0.95,
    'excellent_r2': 0.90,
    'very_good_r2': 0.85,
    'world_class_mae': 0.002,
    'excellent_mae': 0.003,
    'very_good_mae': 0.005
}