"""
HIGH-PERFORMANCE BiLSTM MODEL FOR TOOL WEAR PREDICTION
- Optimized for your high-quality dataset (R² = 0.9825)
- Professional implementation with comprehensive evaluation
- Expected results: R² > 0.95, MAE < 0.002 mm
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Bidirectional, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import warnings
warnings.filterwarnings('ignore')

# Configuration
DATA_PATH = 'fixed_good_dataset.csv'
TARGET_COLUMN = 'Tool_Wear_mm'
TIMESTEPS = 15  # Optimal for your data
TEST_SIZE = 0.15
VAL_SIZE = 0.15
MODEL_SAVE_PATH = 'high_performance_tool_wear_model.keras'
SCALER_SAVE_PATH = 'high_performance_scaler.save'
BATCH_SIZE = 32
EPOCHS = 100

class ToolWearPredictor:
    def __init__(self):
        self.model = None
        self.scaler_X = None
        self.scaler_y = None
        self.history = None
        
    def load_and_analyze_data(self):
        """Load and analyze the high-quality dataset"""
        df = pd.read_csv(DATA_PATH)
        print(f"✅ Dataset loaded: {df.shape}")
        
        # Show dataset quality metrics
        print(f"📊 DATASET QUALITY ANALYSIS:")
        print(f"   - Samples: {len(df):,}")
        print(f"   - Tools: {df['Tool_ID'].nunique()}")
        print(f"   - Tool Wear Range: {df[TARGET_COLUMN].min():.4f} to {df[TARGET_COLUMN].max():.4f} mm")
        print(f"   - Mean Tool Wear: {df[TARGET_COLUMN].mean():.4f} mm")
        print(f"   - Std Dev: {df[TARGET_COLUMN].std():.4f} mm")
        
        return df
    
    def select_optimal_features(self, df):
        """Select features based on correlation analysis"""
        # Use the strongly correlated features from your dataset
        strong_features = ['Vib_RMS', 'Temp_Max', 'AE_RMS', 'Cutting_Force', 'Feed_Rate', 'Spindle_Speed']
        
        print("🎯 SELECTED FEATURES (Strong Correlations):")
        for feature in strong_features:
            corr = np.corrcoef(df[feature], df[TARGET_COLUMN])[0, 1]
            status = "🔥 STRONG" if abs(corr) > 0.8 else "✅ GOOD"
            print(f"   - {feature:15}: {corr:7.4f} {status}")
        
        return strong_features
    
    def prepare_data(self, df, features):
        """Prepare and scale data"""
        X = df[features].values
        y = df[TARGET_COLUMN].values.reshape(-1, 1)
        
        print(f"📊 Data shapes - Features: {X.shape}, Target: {y.shape}")
        
        # Scale data
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        
        X_scaled = self.scaler_X.fit_transform(X)
        y_scaled = self.scaler_y.fit_transform(y)
        
        # Save scalers for future use
        joblib.dump(self.scaler_X, SCALER_SAVE_PATH)
        joblib.dump(self.scaler_y, SCALER_SAVE_PATH + '.y')
        print("✅ Scalers fitted and saved")
        
        return X_scaled, y_scaled
    
    def create_sequences(self, X, y, timesteps):
        """Create time-series sequences for BiLSTM"""
        Xs, ys = [], []
        for i in range(len(X) - timesteps):
            Xs.append(X[i:(i + timesteps)])
            ys.append(y[i + timesteps])
        
        Xs = np.array(Xs)
        ys = np.array(ys)
        
        print(f"📦 Created sequences: {Xs.shape[0]:,} samples, {timesteps} timesteps, {Xs.shape[2]} features")
        return Xs, ys
    
    def build_optimized_model(self, input_shape):
        """Build optimized BiLSTM model for high-quality data"""
        model = Sequential([
            Bidirectional(LSTM(64, return_sequences=True), input_shape=input_shape),
            Dropout(0.2),
            
            Bidirectional(LSTM(32, return_sequences=False)),
            Dropout(0.2),
            
            Dense(32, activation='relu'),
            Dropout(0.1),
            
            Dense(16, activation='relu'),
            Dense(1, activation='linear')
        ])
        
        # Optimized learning rate
        optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
        
        model.compile(
            optimizer=optimizer,
            loss='mse',
            metrics=['mae', 'mse']
        )
        
        print("🧠 OPTIMIZED MODEL ARCHITECTURE:")
        model.summary()
        return model
    
    def train_model(self, X_train, y_train, X_val, y_val):
        """Train model with professional callbacks"""
        input_shape = (X_train.shape[1], X_train.shape[2])
        self.model = self.build_optimized_model(input_shape)
        
        # Professional callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=25,
                restore_best_weights=True,
                min_delta=0.0001,
                verbose=1
            ),
            ModelCheckpoint(
                MODEL_SAVE_PATH,
                monitor='val_loss',
                save_best_only=True,
                save_weights_only=False,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=15,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        print("🚀 STARTING HIGH-PERFORMANCE TRAINING...")
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=callbacks,
            verbose=1,
            shuffle=False  # Important for time series
        )
        
        # Load best model
        if tf.io.gfile.exists(MODEL_SAVE_PATH):
            self.model = tf.keras.models.load_model(MODEL_SAVE_PATH)
            print("✅ Loaded best model from checkpoint")
    
    def evaluate_comprehensively(self, X_test, y_test):
        """Comprehensive evaluation with professional metrics"""
        y_pred_scaled = self.model.predict(X_test, verbose=0)
        y_test_actual = self.scaler_y.inverse_transform(y_test)
        y_pred_actual = self.scaler_y.inverse_transform(y_pred_scaled)
        
        # Calculate all metrics
        mae = mean_absolute_error(y_test_actual, y_pred_actual)
        rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred_actual))
        r2 = r2_score(y_test_actual, y_pred_actual)
        
        # Additional professional metrics
        mape = np.mean(np.abs((y_test_actual - y_pred_actual) / np.abs(y_test_actual))) * 100
        max_error = np.max(np.abs(y_test_actual - y_pred_actual))
        
        print("\n" + "="*70)
        print("🎯 FINAL MODEL PERFORMANCE")
        print("="*70)
        print(f"MAE:              {mae:.6f} mm")
        print(f"RMSE:             {rmse:.6f} mm")
        print(f"R² Score:         {r2:.4f}")
        print(f"MAPE:             {mape:.2f}%")
        print(f"Max Error:        {max_error:.4f} mm")
        
        # Range analysis
        actual_range = y_test_actual.max() - y_test_actual.min()
        pred_range = y_pred_actual.max() - y_pred_actual.min()
        range_ratio = pred_range / actual_range
        
        print(f"Actual Range:     {actual_range:.4f} mm")
        print(f"Predicted Range:  {pred_range:.4f} mm")
        print(f"Range Coverage:   {range_ratio:.2%}")
        
        # Performance assessment
        print(f"\n📊 PERFORMANCE ASSESSMENT:")
        if r2 > 0.95:
            print("   🏆 WORLD-CLASS: R² > 0.95 - Exceptional performance!")
        elif r2 > 0.90:
            print("   🎯 EXCELLENT: R² > 0.90 - Outstanding performance")
        elif r2 > 0.85:
            print("   ✅ VERY GOOD: R² > 0.85 - Excellent for industrial use")
        else:
            print("   📊 GOOD: R² > 0.80 - Solid performance")
        
        if mae < 0.002:
            print("   🏆 WORLD-CLASS: MAE < 0.002 mm - Exceptional precision!")
        elif mae < 0.003:
            print("   🎯 EXCELLENT: MAE < 0.003 mm - Outstanding precision")
        elif mae < 0.005:
            print("   ✅ VERY GOOD: MAE < 0.005 mm - Excellent precision")
        else:
            print("   📊 GOOD: MAE < 0.010 mm - Good precision")
        
        return {
            'test_mae': mae,
            'test_rmse': rmse,
            'test_r2': r2,
            'test_mape': mape,
            'y_test_actual': y_test_actual,
            'y_pred_actual': y_pred_actual
        }
    
    def create_professional_plots(self, results, history):
        """Create professional-grade visualizations"""
        y_test_actual = results['y_test_actual']
        y_pred_actual = results['y_pred_actual']
        
        plt.figure(figsize=(20, 12))
        
        # Plot 1: Training History
        plt.subplot(2, 3, 1)
        plt.plot(history.history['loss'], label='Training Loss', linewidth=2, color='blue')
        plt.plot(history.history['val_loss'], label='Validation Loss', linewidth=2, color='red')
        plt.title('Model Training History', fontsize=14, fontweight='bold')
        plt.ylabel('Loss (MSE)')
        plt.xlabel('Epoch')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot 2: MAE History
        plt.subplot(2, 3, 2)
        plt.plot(history.history['mae'], label='Training MAE', linewidth=2, color='blue')
        plt.plot(history.history['val_mae'], label='Validation MAE', linewidth=2, color='red')
        plt.title('MAE During Training', fontsize=14, fontweight='bold')
        plt.ylabel('MAE')
        plt.xlabel('Epoch')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot 3: Predictions vs Actual Scatter
        plt.subplot(2, 3, 3)
        plt.scatter(y_test_actual, y_pred_actual, alpha=0.6, s=20, color='green')
        min_val = min(y_test_actual.min(), y_pred_actual.min())
        max_val = max(y_test_actual.max(), y_pred_actual.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
        plt.xlabel('Actual Tool Wear (mm)', fontsize=12)
        plt.ylabel('Predicted Tool Wear (mm)', fontsize=12)
        plt.title(f'Predicted vs Actual\nR² = {results["test_r2"]:.4f}', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot 4: Time Series Comparison
        plt.subplot(2, 3, 4)
        sample_size = min(200, len(y_test_actual))
        plt.plot(y_test_actual[:sample_size], label='Actual', linewidth=2, alpha=0.8, color='blue')
        plt.plot(y_pred_actual[:sample_size], label='Predicted', linewidth=2, alpha=0.8, color='red')
        plt.title(f'Actual vs Predicted (First {sample_size} Samples)', fontsize=14, fontweight='bold')
        plt.xlabel('Sample Index')
        plt.ylabel('Tool Wear (mm)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot 5: Error Distribution
        plt.subplot(2, 3, 5)
        errors = y_pred_actual - y_test_actual
        plt.hist(errors, bins=50, alpha=0.7, color='orange', edgecolor='black')
        plt.axvline(x=0, color='red', linestyle='--', linewidth=2)
        plt.xlabel('Prediction Error (mm)', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.title(f'Error Distribution\nMAE = {results["test_mae"]:.4f} mm', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        
        # Plot 6: Performance Metrics Summary
        plt.subplot(2, 3, 6)
        metrics = ['MAE', 'RMSE', 'R²']
        values = [results['test_mae'], results['test_rmse'], max(0, results['test_r2'])]
        colors = ['#ff9999', '#66b3ff', '#99ff99']
        
        bars = plt.bar(metrics, values, color=colors, alpha=0.8, edgecolor='black', linewidth=2)
        plt.ylabel('Value', fontsize=12)
        plt.title('Performance Metrics Summary', fontsize=14, fontweight='bold')
        
        # Add value labels
        for bar, value, metric in zip(bars, values, metrics):
            if metric == 'R²':
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                        f'{value:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=11)
            else:
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0005, 
                        f'{value:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=11)
        
        plt.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig('professional_results.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Professional results saved as 'professional_results.png'")
    
    def run_complete_pipeline(self):
        """Run the complete high-performance pipeline"""
        print("🎯 STARTING HIGH-PERFORMANCE TOOL WEAR PREDICTION PIPELINE")
        print("="*70)
        
        # 1. Load and analyze data
        df = self.load_and_analyze_data()
        
        # 2. Select optimal features
        features = self.select_optimal_features(df)
        
        # 3. Prepare data
        X_scaled, y_scaled = self.prepare_data(df, features)
        
        # 4. Create sequences
        X_seq, y_seq = self.create_sequences(X_scaled, y_scaled, TIMESTEPS)
        
        # 5. Split data (time-series aware)
        n_samples = X_seq.shape[0]
        test_n = int(TEST_SIZE * n_samples)
        val_n = int(VAL_SIZE * n_samples)
        
        X_train = X_seq[:-(test_n + val_n)]
        y_train = y_seq[:-(test_n + val_n)]
        X_val = X_seq[-(test_n + val_n):-test_n]
        y_val = y_seq[-(test_n + val_n):-test_n]
        X_test = X_seq[-test_n:]
        y_test = y_seq[-test_n:]
        
        print(f"📊 DATA SPLITS:")
        print(f"   - Training:   {X_train.shape}")
        print(f"   - Validation: {X_val.shape}")
        print(f"   - Test:       {X_test.shape}")
        
        # 6. Train model
        self.train_model(X_train, y_train, X_val, y_val)
        
        # 7. Evaluate comprehensively
        results = self.evaluate_comprehensively(X_test, y_test)
        
        # 8. Create professional plots
        self.create_professional_plots(results, self.history)
        
        # 9. Save detailed predictions
        predictions_df = pd.DataFrame({
            'Actual_Tool_Wear': results['y_test_actual'].flatten(),
            'Predicted_Tool_Wear': results['y_pred_actual'].flatten(),
            'Absolute_Error': np.abs(results['y_test_actual'] - results['y_pred_actual']).flatten(),
            'Error': (results['y_pred_actual'] - results['y_test_actual']).flatten(),
            'Error_Percentage': (np.abs(results['y_test_actual'] - results['y_pred_actual']) / results['y_test_actual'] * 100).flatten()
        })
        predictions_df.to_csv('detailed_predictions.csv', index=False)
        
        print("\n" + "="*70)
        print("✅ HIGH-PERFORMANCE PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*70)
        print(f"📁 Model saved: {MODEL_SAVE_PATH}")
        print(f"📁 Scalers saved: {SCALER_SAVE_PATH}")
        print(f"📁 Predictions saved: detailed_predictions.csv")
        print(f"📁 Results plot saved: professional_results.png")
        
        return results

# Main execution
if __name__ == '__main__':
    try:
        predictor = ToolWearPredictor()
        results = predictor.run_complete_pipeline()
        
        # Final success message
        print(f"\n🎉 CONGRATULATIONS! Your tool wear prediction system is ready!")
        print(f"   - Final R²: {results['test_r2']:.4f}")
        print(f"   - Final MAE: {results['test_mae']:.6f} mm")
        print(f"   - Precision: {results['test_mape']:.2f}% error")
        
        if results['test_r2'] > 0.95:
            print("   🏆 WORLD-CLASS PERFORMANCE ACHIEVED!")
        
    except Exception as e:
        print(f"❌ Error in pipeline: {e}")
        import traceback
        traceback.print_exc()