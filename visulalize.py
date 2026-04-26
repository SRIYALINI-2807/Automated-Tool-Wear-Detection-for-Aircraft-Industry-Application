"""
Visualization and plotting module
"""

import matplotlib.pyplot as plt
import numpy as np

class ResultVisualizer:
    def __init__(self):
        self.fig_size = (20, 12)
        
    def create_comprehensive_plots(self, results, history, save_path='professional_results.png'):
        """Create professional-grade visualizations"""
        y_test_actual = results['y_test_actual']
        y_pred_actual = results['y_pred_actual']
        
        plt.figure(figsize=self.fig_size)
        
        # Plot 1: Training History
        self._plot_training_history(history, 1)
        
        # Plot 2: MAE History
        self._plot_mae_history(history, 2)
        
        # Plot 3: Predictions vs Actual Scatter
        self._plot_scatter_comparison(y_test_actual, y_pred_actual, results['test_r2'], 3)
        
        # Plot 4: Time Series Comparison
        self._plot_time_series_comparison(y_test_actual, y_pred_actual, 4)
        
        # Plot 5: Error Distribution
        self._plot_error_distribution(y_test_actual, y_pred_actual, results['test_mae'], 5)
        
        # Plot 6: Performance Metrics Summary
        self._plot_metrics_summary(results, 6)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"✅ Professional results saved as '{save_path}'")
    
    def _plot_training_history(self, history, subplot_idx):
        """Plot training and validation loss"""
        plt.subplot(2, 3, subplot_idx)
        plt.plot(history.history['loss'], label='Training Loss', linewidth=2, color='blue')
        plt.plot(history.history['val_loss'], label='Validation Loss', linewidth=2, color='red')
        plt.title('Model Training History', fontsize=14, fontweight='bold')
        plt.ylabel('Loss (MSE)')
        plt.xlabel('Epoch')
        plt.legend()
        plt.grid(True, alpha=0.3)
    
    def _plot_mae_history(self, history, subplot_idx):
        """Plot training and validation MAE"""
        plt.subplot(2, 3, subplot_idx)
        plt.plot(history.history['mae'], label='Training MAE', linewidth=2, color='blue')
        plt.plot(history.history['val_mae'], label='Validation MAE', linewidth=2, color='red')
        plt.title('MAE During Training', fontsize=14, fontweight='bold')
        plt.ylabel('MAE')
        plt.xlabel('Epoch')
        plt.legend()
        plt.grid(True, alpha=0.3)
    
    def _plot_scatter_comparison(self, y_test, y_pred, r2_score, subplot_idx):
        """Plot scatter plot of predicted vs actual"""
        plt.subplot(2, 3, subplot_idx)
        plt.scatter(y_test, y_pred, alpha=0.6, s=20, color='green')
        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
        plt.xlabel('Actual Tool Wear (mm)', fontsize=12)
        plt.ylabel('Predicted Tool Wear (mm)', fontsize=12)
        plt.title(f'Predicted vs Actual\nR² = {r2_score:.4f}', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
    
    def _plot_time_series_comparison(self, y_test, y_pred, subplot_idx):
        """Plot time series comparison"""
        plt.subplot(2, 3, subplot_idx)
        sample_size = min(200, len(y_test))
        plt.plot(y_test[:sample_size], label='Actual', linewidth=2, alpha=0.8, color='blue')
        plt.plot(y_pred[:sample_size], label='Predicted', linewidth=2, alpha=0.8, color='red')
        plt.title(f'Actual vs Predicted (First {sample_size} Samples)', fontsize=14, fontweight='bold')
        plt.xlabel('Sample Index')
        plt.ylabel('Tool Wear (mm)')
        plt.legend()
        plt.grid(True, alpha=0.3)
    
    def _plot_error_distribution(self, y_test, y_pred, mae, subplot_idx):
        """Plot error distribution histogram"""
        plt.subplot(2, 3, subplot_idx)
        errors = y_pred - y_test
        plt.hist(errors, bins=50, alpha=0.7, color='orange', edgecolor='black')
        plt.axvline(x=0, color='red', linestyle='--', linewidth=2)
        plt.xlabel('Prediction Error (mm)', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.title(f'Error Distribution\nMAE = {mae:.4f} mm', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
    
    def _plot_metrics_summary(self, results, subplot_idx):
        """Plot performance metrics summary bar chart"""
        plt.subplot(2, 3, subplot_idx)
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