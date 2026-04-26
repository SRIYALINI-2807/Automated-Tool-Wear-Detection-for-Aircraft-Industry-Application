"""
Data preprocessing and feature engineering module
"""

import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib
from config import STRONG_FEATURES, TARGET_COLUMN, SCALER_SAVE_PATH, TIMESTEPS

class DataPreprocessor:
    def __init__(self):
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        self.features = STRONG_FEATURES
        
    def prepare_features_target(self, df):
        """Prepare features and target variables"""
        X = df[self.features].values
        y = df[TARGET_COLUMN].values.reshape(-1, 1)
        
        print(f"📊 Data shapes - Features: {X.shape}, Target: {y.shape}")
        return X, y
    
    def scale_data(self, X, y):
        """Scale features and target"""
        X_scaled = self.scaler_X.fit_transform(X)
        y_scaled = self.scaler_y.fit_transform(y)
        
        # Save scalers for future use
        joblib.dump(self.scaler_X, SCALER_SAVE_PATH)
        joblib.dump(self.scaler_y, SCALER_SAVE_PATH + '.y')
        print("✅ Scalers fitted and saved")
        
        return X_scaled, y_scaled
    
    def create_sequences(self, X, y, timesteps=TIMESTEPS):
        """Create time-series sequences for BiLSTM"""
        Xs, ys = [], []
        for i in range(len(X) - timesteps):
            Xs.append(X[i:(i + timesteps)])
            ys.append(y[i + timesteps])
        
        Xs = np.array(Xs)
        ys = np.array(ys)
        
        print(f"📦 Created sequences: {Xs.shape[0]:,} samples, {timesteps} timesteps, {Xs.shape[2]} features")
        return Xs, ys
    
    def split_data_sequential(self, X, y, test_size, val_size):
        """Split data sequentially for time series (preserving order)"""
        n_samples = X.shape[0]
        test_n = int(test_size * n_samples)
        val_n = int(val_size * n_samples)
        
        X_train = X[:-(test_n + val_n)]
        y_train = y[:-(test_n + val_n)]
        X_val = X[-(test_n + val_n):-test_n]
        y_val = y[-(test_n + val_n):-test_n]
        X_test = X[-test_n:]
        y_test = y[-test_n:]
        
        print(f"📊 DATA SPLITS:")
        print(f"   - Training:   {X_train.shape}")
        print(f"   - Validation: {X_val.shape}")
        print(f"   - Test:       {X_test.shape}")
        
        return (X_train, y_train), (X_val, y_val), (X_test, y_test)
    
    def get_scalers(self):
        """Get the fitted scalers"""
        return self.scaler_X, self.scaler_y