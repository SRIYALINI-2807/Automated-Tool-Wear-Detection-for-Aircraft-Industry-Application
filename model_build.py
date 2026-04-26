"""
Model architecture definition and building module
"""

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Bidirectional, Dropout
from config import LSTM_LAYERS, DENSE_LAYERS, LEARNING_RATE, OPTIMIZER, LOSS, METRICS

class ModelBuilder:
    def __init__(self):
        self.model = None
        
    def build_bilstm_model(self, input_shape):
        """Build optimized BiLSTM model for high-quality data"""
        model = Sequential()
        
        # Add BiLSTM layers
        for i, layer_config in enumerate(LSTM_LAYERS):
            if i == 0:
                # First layer
                model.add(Bidirectional(
                    LSTM(layer_config['units'], 
                         return_sequences=layer_config['return_sequences']),
                    input_shape=input_shape
                ))
            else:
                # Subsequent layers
                model.add(Bidirectional(
                    LSTM(layer_config['units'], 
                         return_sequences=layer_config['return_sequences'])
                ))
            
            model.add(Dropout(layer_config['dropout']))
        
        # Add Dense layers
        for layer_config in DENSE_LAYERS:
            model.add(Dense(layer_config['units'], activation=layer_config['activation']))
            if 'dropout' in layer_config:
                model.add(Dropout(layer_config['dropout']))
        
        # Output layer
        model.add(Dense(1, activation='linear'))
        
        # Compile model
        optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
        model.compile(optimizer=optimizer, loss=LOSS, metrics=METRICS)
        
        print("🧠 OPTIMIZED MODEL ARCHITECTURE:")
        model.summary()
        return model
    
    def get_callbacks(self, model_save_path):
        """Get training callbacks"""
        from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
        from config import EARLY_STOPPING_CONFIG, MODEL_CHECKPOINT_CONFIG, REDUCE_LR_CONFIG
        
        callbacks = [
            EarlyStopping(**EARLY_STOPPING_CONFIG, verbose=1),
            ModelCheckpoint(filepath=model_save_path, **MODEL_CHECKPOINT_CONFIG, verbose=1),
            ReduceLROnPlateau(**REDUCE_LR_CONFIG, verbose=1)
        ]
        
        return callbacks