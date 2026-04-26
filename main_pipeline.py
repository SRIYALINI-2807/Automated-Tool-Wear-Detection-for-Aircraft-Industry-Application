"""
Main pipeline orchestrator for tool wear prediction
"""

import warnings
warnings.filterwarnings('ignore')

from data_loader import DataLoader
from data_preprocessor import DataPreprocessor
from model_builder import ModelBuilder
from model_trainer import ModelTrainer
from visualizer import ResultVisualizer
from config import TEST_SIZE, VAL_SIZE, STRONG_FEATURES

class ToolWearPredictionPipeline:
    def __init__(self):
        self.data_loader = DataLoader()
        self.data_preprocessor = DataPreprocessor()
        self.model_builder = ModelBuilder()
        self.model_trainer = ModelTrainer(self.model_builder, self.data_preprocessor)
        self.visualizer = ResultVisualizer()
        self.results = None
        
    def run_complete_pipeline(self):
        """Run the complete high-performance pipeline"""
        print("🎯 STARTING HIGH-PERFORMANCE TOOL WEAR PREDICTION PIPELINE")
        print("="*70)
        
        try:
            # 1. Load and analyze data
            df = self.data_loader.load_data()
            self.data_loader.analyze_data()
            
            # 2. Analyze feature correlations
            self.data_loader.get_feature_correlations(STRONG_FEATURES)
            
            # 3. Prepare and preprocess data
            X, y = self.data_preprocessor.prepare_features_target(df)
            X_scaled, y_scaled = self.data_preprocessor.scale_data(X, y)
            X_seq, y_seq = self.data_preprocessor.create_sequences(X_scaled, y_scaled)
            
            # 4. Split data
            (X_train, y_train), (X_val, y_val), (X_test, y_test) = \
                self.data_preprocessor.split_data_sequential(X_seq, y_seq, TEST_SIZE, VAL_SIZE)
            
            # 5. Train model
            history = self.model_trainer.train_model(X_train, y_train, X_val, y_val)
            
            # 6. Evaluate model
            self.results = self.model_trainer.evaluate_model(X_test, y_test)
            
            # 7. Create visualizations
            self.visualizer.create_comprehensive_plots(self.results, history)
            
            # 8. Save predictions
            self.model_trainer.save_predictions(self.results)
            
            # 9. Print final results
            self._print_final_summary()
            
            return self.results
            
        except Exception as e:
            print(f"❌ Error in pipeline: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def _print_final_summary(self):
        """Print final pipeline summary"""
        print("\n" + "="*70)
        print("✅ HIGH-PERFORMANCE PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*70)
        
        if self.results:
            print(f"🎉 CONGRATULATIONS! Your tool wear prediction system is ready!")
            print(f"   - Final R²: {self.results['test_r2']:.4f}")
            print(f"   - Final MAE: {self.results['test_mae']:.6f} mm")
            print(f"   - Precision: {self.results['test_mape']:.2f}% error")
            
            if self.results['test_r2'] > 0.95:
                print("   🏆 WORLD-CLASS PERFORMANCE ACHIEVED!")

# Main execution
if __name__ == '__main__':
    pipeline = ToolWearPredictionPipeline()
    results = pipeline.run_complete_pipeline()