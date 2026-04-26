"""
Model training and evaluation module
"""

import tensorflow as tf
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pandas as pd
from config import MODEL_SAVE_PATH, BATCH_SIZE, EPOCHS, PERFORMANCE_THRESHOLDS

class ModelTrainer:
    def __init__(self, model_builder, data_preprocessor):
        self.model_builder = model_builder
        self.data_preprocessor = data_preprocessor
        self.model = None
        self.history = None
        
    def train_model(self, X_train, y_train, X_val, y_val):
        """Train the model with professional callbacks"""
        input_shape = (X_train.shape[1], X_train.shape[2])
        self.model = self.model_builder.build_bilstm_model(input_shape)
        
        callbacks = self.model_builder.get_callbacks(MODEL_SAVE_PATH)
        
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
        
        return self.history
    
    def evaluate_model(self, X_test, y_test):
        """Comprehensive model evaluation"""
        scaler_X, scaler_y = self.data_preprocessor.get_scalers()
        
        y_pred_scaled = self.model.predict(X_test, verbose=0)
        y_test_actual = scaler_y.inverse_transform(y_test)
        y_pred_actual = scaler_y.inverse_transform(y_pred_scaled)
        
        # Calculate metrics
        mae = mean_absolute_error(y_test_actual, y_pred_actual)
        rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred_actual))
        r2 = r2_score(y_test_actual, y_pred_actual)
        mape = np.mean(np.abs((y_test_actual - y_pred_actual) / np.abs(y_test_actual))) * 100
        max_error = np.max(np.abs(y_test_actual - y_pred_actual))
        
        # Performance assessment
        performance_assessment = self._assess_performance(r2, mae)
        
        results = {
            'test_mae': mae,
            'test_rmse': rmse,
            'test_r2': r2,
            'test_mape': mape,
            'max_error': max_error,
            'y_test_actual': y_test_actual,
            'y_pred_actual': y_pred_actual,
            'performance_assessment': performance_assessment
        }
        
        self._print_evaluation_results(results)
        return results
    
    def _assess_performance(self, r2, mae):
        """Assess model performance against thresholds"""
        assessment = []
        
        # R² assessment
        if r2 > PERFORMANCE_THRESHOLDS['world_class_r2']:
            assessment.append("🏆 WORLD-CLASS: R² > 0.95 - Exceptional performance!")
        elif r2 > PERFORMANCE_THRESHOLDS['excellent_r2']:
            assessment.append("🎯 EXCELLENT: R² > 0.90 - Outstanding performance")
        elif r2 > PERFORMANCE_THRESHOLDS['very_good_r2']:
            assessment.append("✅ VERY GOOD: R² > 0.85 - Excellent for industrial use")
        else:
            assessment.append("📊 GOOD: R² > 0.80 - Solid performance")
        
        # MAE assessment
        if mae < PERFORMANCE_THRESHOLDS['world_class_mae']:
            assessment.append("🏆 WORLD-CLASS: MAE < 0.002 mm - Exceptional precision!")
        elif mae < PERFORMANCE_THRESHOLDS['excellent_mae']:
            assessment.append("🎯 EXCELLENT: MAE < 0.003 mm - Outstanding precision")
        elif mae < PERFORMANCE_THRESHOLDS['very_good_mae']:
            assessment.append("✅ VERY GOOD: MAE < 0.005 mm - Excellent precision")
        else:
            assessment.append("📊 GOOD: MAE < 0.010 mm - Good precision")
        
        return assessment
    
    def _print_evaluation_results(self, results):
        """Print comprehensive evaluation results"""
        print("\n" + "="*70)
        print("🎯 FINAL MODEL PERFORMANCE")
        print("="*70)
        print(f"MAE:              {results['test_mae']:.6f} mm")
        print(f"RMSE:             {results['test_rmse']:.6f} mm")
        print(f"R² Score:         {results['test_r2']:.4f}")
        print(f"MAPE:             {results['test_mape']:.2f}%")
        print(f"Max Error:        {results['max_error']:.4f} mm")
        
        # Range analysis
        actual_range = results['y_test_actual'].max() - results['y_test_actual'].min()
        pred_range = results['y_pred_actual'].max() - results['y_pred_actual'].min()
        range_ratio = pred_range / actual_range
        
        print(f"Actual Range:     {actual_range:.4f} mm")
        print(f"Predicted Range:  {pred_range:.4f} mm")
        print(f"Range Coverage:   {range_ratio:.2%}")
        
        # Performance assessment
        print(f"\n📊 PERFORMANCE ASSESSMENT:")
        for assessment in results['performance_assessment']:
            print(f"   {assessment}")
    
    def save_predictions(self, results, filename='detailed_predictions.csv'):
        """Save detailed predictions to CSV"""
        predictions_df = pd.DataFrame({
            'Actual_Tool_Wear': results['y_test_actual'].flatten(),
            'Predicted_Tool_Wear': results['y_pred_actual'].flatten(),
            'Absolute_Error': np.abs(results['y_test_actual'] - results['y_pred_actual']).flatten(),
            'Error': (results['y_pred_actual'] - results['y_test_actual']).flatten(),
            'Error_Percentage': (np.abs(results['y_test_actual'] - results['y_pred_actual']) / results['y_test_actual'] * 100).flatten()
        })
        predictions_df.to_csv(filename, index=False)
        print(f"📁 Predictions saved: {filename}")
        
        return predictions_df
    
    def get_model(self):
        """Get the trained model"""
        return self.model
    
    def get_history(self):
        """Get training history"""
        return self.history