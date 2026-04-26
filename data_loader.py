"""
Data loading and analysis module
"""

import pandas as pd
import numpy as np
from config import DATA_PATH, TARGET_COLUMN

class DataLoader:
    def __init__(self):
        self.df = None
        
    def load_data(self):
        """Load and analyze the high-quality dataset"""
        self.df = pd.read_csv(DATA_PATH)
        print(f"✅ Dataset loaded: {self.df.shape}")
        return self.df
    
    def analyze_data(self):
        """Perform comprehensive data analysis"""
        if self.df is None:
            raise ValueError("Data not loaded. Call load_data() first.")
            
        print(f"📊 DATASET QUALITY ANALYSIS:")
        print(f"   - Samples: {len(self.df):,}")
        print(f"   - Tools: {self.df['Tool_ID'].nunique()}")
        print(f"   - Tool Wear Range: {self.df[TARGET_COLUMN].min():.4f} to {self.df[TARGET_COLUMN].max():.4f} mm")
        print(f"   - Mean Tool Wear: {self.df[TARGET_COLUMN].mean():.4f} mm")
        print(f"   - Std Dev: {self.df[TARGET_COLUMN].std():.4f} mm")
        
        return self.df
    
    def get_feature_correlations(self, features):
        """Calculate and display feature correlations with target"""
        print("🎯 FEATURE CORRELATION ANALYSIS:")
        correlations = {}
        for feature in features:
            corr = np.corrcoef(self.df[feature], self.df[TARGET_COLUMN])[0, 1]
            correlations[feature] = corr
            status = "🔥 STRONG" if abs(corr) > 0.8 else "✅ GOOD"
            print(f"   - {feature:15}: {corr:7.4f} {status}")
        
        return correlations
    
    def get_data(self):
        """Get the loaded dataframe"""
        return self.df