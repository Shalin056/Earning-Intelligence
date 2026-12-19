"""
Phase 2C: Financial data preparation.

Builds the financial ratios from raw dollar values and forward-fills each
company's gaps. It deliberately does NOT clip, median-fill or scale: those
steps learn from the data, so they run inside the model pipeline on each
training fold (see src/models/pipeline.py) to keep the evaluation honest.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import sys
import json
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from config import RAW_DATA_DIR, PROCESSED_DATA_DIR, LOGS_DIR

class FinancialNormalizer:
    """
    Normalizes financial statement data for machine learning
    """
    
    def __init__(self):
        self.input_dir = RAW_DATA_DIR / 'financial'
        self.output_dir = PROCESSED_DATA_DIR / 'financial'
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.log_file = LOGS_DIR / 'preprocessing' / 'financial_normalization.log'
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        
        self.normalization_stats = {
            'total_records': 0,
            'successfully_normalized': 0,
            'records_with_missing_values': 0,
            'features_normalized': 0
        }
    
    def load_financial_features(self):
        """
        Load raw financial features from Phase 1C
        """
        features_file = self.input_dir / 'financial_features.csv'
        
        if not features_file.exists():
            print(f"❌ Financial features not found: {features_file}")
            print("   Please run Phase 1C first.")
            return None
        
        print(f"📂 Loading financial features from: {features_file}")
        df = pd.read_csv(features_file)
        
        print(f"✅ Loaded {len(df)} financial records")
        print(f"   Columns: {len(df.columns)}")
        print(f"   Date range: {df['Date'].min()} to {df['Date'].max()}")
        print()
        
        return df
    
    def identify_feature_types(self, df):
        """
        Categorize financial features by type for appropriate normalization
        """
        # Exclude metadata columns
        metadata_cols = ['Ticker', 'Date']
        
        # All other columns are financial features
        financial_features = [col for col in df.columns if col not in metadata_cols]
        
        # Categorize by type
        # Income Statement features (tend to be normally distributed)
        income_features = [col for col in financial_features if any(
            keyword in col for keyword in ['Revenue', 'Income', 'Profit', 'EBIT', 'EPS', 'Tax']
        )]
        
        # Balance Sheet features (can have extreme values)
        balance_features = [col for col in financial_features if any(
            keyword in col for keyword in ['Assets', 'Liabilities', 'Equity', 'Debt', 'Cash', 'Working']
        )]
        
        # Cash Flow features (can have negative values and outliers)
        cashflow_features = [col for col in financial_features if any(
            keyword in col for keyword in ['Cash_Flow', 'Capital', 'Dividend', 'Repurchase']
        )]
        
        feature_categories = {
            'income_features': income_features,
            'balance_features': balance_features,
            'cashflow_features': cashflow_features,
            'all_features': financial_features
        }
        
        print("📊 FEATURE CATEGORIZATION:")
        print(f"   Income Statement features: {len(income_features)}")
        print(f"   Balance Sheet features: {len(balance_features)}")
        print(f"   Cash Flow features: {len(cashflow_features)}")
        print(f"   Total financial features: {len(financial_features)}")
        print()
        
        return feature_categories
    
    def fill_missing_values(self, df, feature_cols):
        """
        Carry each company's last known value forward (uses earlier filings only).

        Gaps that remain are left empty on purpose: the model pipeline fills them
        with medians learned on each training fold, so no value from a later
        date can leak into an earlier call.
        """
        df_filled = df.sort_values(['Ticker', 'Date']).copy()
        missing_before = df_filled[feature_cols].isnull().sum().sum()
        df_filled[feature_cols] = df_filled.groupby('Ticker')[feature_cols].ffill()
        missing_after = df_filled[feature_cols].isnull().sum().sum()

        print("🔧 HANDLING MISSING VALUES:")
        print(f"   Missing values before: {missing_before:,}")
        print(f"   After forward fill within each company: {missing_after:,} (left for the model pipeline)")
        print()
        self.normalization_stats['records_with_missing_values'] = len(df) - len(df.dropna(subset=feature_cols))
        return df_filled

    def normalize_features(self, df, feature_categories):
        """
        Prepare the financial features without using information from other dates.

        Clipping extreme values, filling gaps and scaling all learn from the data
        (percentiles, medians, spreads). Doing them here, on every date at once,
        would let the test period shape the training features. They now happen
        inside the model pipeline (src/models/pipeline.py), fitted on each
        training fold only. This step just forward-fills within each company.
        """
        all_features = feature_categories['all_features']
        df_ready = self.fill_missing_values(df, all_features)
        df_ready[all_features] = df_ready[all_features].replace([np.inf, -np.inf], np.nan)
        self.normalization_stats['features_normalized'] = len(all_features)
        return df_ready, all_features

    def create_derived_ratios(self, df):
        """
        Create financial ratios from RAW (pre-normalization) values.
        Ratios are computed first, then normalized together with the
        raw features. This ensures ratios retain economic meaning
        (e.g. Profit_Margin = 0.25 means 25% margin, not a scaled value).
        """
        df_ratios = df.copy()
        
        print("📊 CREATING FINANCIAL RATIOS:")
        
        derived_features = []
        
        # Profitability Ratios
        if 'Net_Income' in df.columns and 'Total_Revenue' in df.columns:
            df_ratios['Profit_Margin'] = np.where(
                df['Total_Revenue'] != 0,
                df['Net_Income'] / df['Total_Revenue'],
                0
            )
            derived_features.append('Profit_Margin')
            print("   ✅ Profit_Margin = Net_Income / Total_Revenue")
        
        # Liquidity Ratios
        if 'Current_Assets' in df.columns and 'Current_Liabilities' in df.columns:
            df_ratios['Current_Ratio'] = np.where(
                df['Current_Liabilities'] != 0,
                df['Current_Assets'] / df['Current_Liabilities'],
                0
            )
            derived_features.append('Current_Ratio')
            print("   ✅ Current_Ratio = Current_Assets / Current_Liabilities")
        
        # Leverage Ratios
        if 'Total_Debt' in df.columns and 'Total_Equity' in df.columns:
            df_ratios['Debt_to_Equity'] = np.where(
                df['Total_Equity'] != 0,
                df['Total_Debt'] / df['Total_Equity'],
                0
            )
            derived_features.append('Debt_to_Equity')
            print("   ✅ Debt_to_Equity = Total_Debt / Total_Equity")
        
        # Efficiency Ratios
        if 'Total_Revenue' in df.columns and 'Total_Assets' in df.columns:
            df_ratios['Asset_Turnover'] = np.where(
                df['Total_Assets'] != 0,
                df['Total_Revenue'] / df['Total_Assets'],
                0
            )
            derived_features.append('Asset_Turnover')
            print("   ✅ Asset_Turnover = Total_Revenue / Total_Assets")
        
        # Return Ratios
        if 'Net_Income' in df.columns and 'Total_Assets' in df.columns:
            df_ratios['ROA'] = np.where(
                df['Total_Assets'] != 0,
                df['Net_Income'] / df['Total_Assets'],
                0
            )
            derived_features.append('ROA')
            print("   ✅ ROA = Net_Income / Total_Assets")
        
        if 'Net_Income' in df.columns and 'Total_Equity' in df.columns:
            df_ratios['ROE'] = np.where(
                df['Total_Equity'] != 0,
                df['Net_Income'] / df['Total_Equity'],
                0
            )
            derived_features.append('ROE')
            print("   ✅ ROE = Net_Income / Total_Equity")
        
        print(f"\n   Created {len(derived_features)} financial ratios")
        print()
        
        return df_ratios, derived_features
    
    def save_normalized_data(self, df_normalized, feature_cols, derived_features):
        """
        Save normalized financial data
        """
        try:
            print("="*60)
            print("💾 SAVING NORMALIZED DATA")
            print("="*60)
            print()
            
            # Save normalized features
            normalized_path = self.output_dir / 'financial_features_normalized.csv'
            df_normalized.to_csv(normalized_path, index=False)
            print(f"✅ Normalized features saved: {normalized_path}")
            print(f"   Size: {normalized_path.stat().st_size / (1024*1024):.2f} MB")
            
            # Save feature metadata
            metadata = {
                'original_features': feature_cols,
                'derived_features': derived_features,
                'total_features': len(feature_cols) + len(derived_features),
                'scaler_type': 'none here; clipping, filling and scaling are fitted per training fold in src/models/pipeline.py',
                'normalization_date': datetime.now().isoformat()
            }
            
            metadata_path = self.output_dir / 'normalization_metadata.json'
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            print(f"✅ Metadata saved: {metadata_path}")
            
            # Save statistics
            stats_to_save = {
                key: int(value) if isinstance(value, (np.int64, np.int32)) else value
                for key, value in self.normalization_stats.items()
            }

            stats_path = self.output_dir / 'normalization_statistics.json'
            with open(stats_path, 'w') as f:
                json.dump(stats_to_save, f, indent=2)
            print(f"✅ Statistics saved: {stats_path}")
            
            print()
            return True
            
        except Exception as e:
            print(f"❌ Error saving normalized data: {e}")
            return False
    
    def _log_error(self, message):
        """Log errors"""
        with open(self.log_file, 'a') as f:
            f.write(f"{datetime.now()} - ERROR: {message}\n")
    
    def run(self):
        """
        Execute complete financial normalization workflow
        """
        print("="*60)
        print("PHASE 2C: FINANCIAL DATA NORMALIZATION")
        print("="*60)
        print()
        
        # Load financial features
        df = self.load_financial_features()
        
        if df is None:
            print("❌ Normalization failed")
            return False
        
        self.normalization_stats['total_records'] = len(df)
        
        # Identify feature types
        feature_categories = self.identify_feature_types(df)
        
        # ── FIX: create ratios from RAW values first, THEN normalize ──
        # Previously ratios were computed from already-scaled values,
        # making them economically meaningless (e.g. scaled_NI / scaled_Revenue).
        # Now we compute them on the original dollar values so they retain
        # their real meaning (Profit_Margin = 0.25 means 25% margin).
        df_with_ratios, derived_features = self.create_derived_ratios(df)

        # Build updated feature categories that include the new ratio columns
        feature_categories['all_features'] = (
            feature_categories['all_features'] + derived_features
        )

        # Now normalize everything (original features + ratios) together
        df_normalized, feature_cols = self.normalize_features(
            df_with_ratios, feature_categories
        )
        
        self.normalization_stats['successfully_normalized'] = len(df_normalized)
        
        # Display summary
        print("="*60)
        print("📊 NORMALIZATION SUMMARY")
        print("="*60)
        print()
        print(f"Total records:           {self.normalization_stats['total_records']:,}")
        print(f"Successfully normalized: {self.normalization_stats['successfully_normalized']:,}")
        print(f"Features normalized:     {self.normalization_stats['features_normalized']}")
        print(f"Derived features:        {len(derived_features)}")
        print(f"Total features:          {self.normalization_stats['features_normalized']}")
        print()
        print(f"Records with missing:    {self.normalization_stats['records_with_missing_values']}")
        print()
        
        # Save normalized data (derived_features=[] because already in feature_cols)
        success = self.save_normalized_data(df_normalized, feature_cols, [])
        
        if success:
            print("="*60)
            print("✅ PHASE 2C COMPLETE")
            print("="*60)
            print()
            print(f"📁 Normalized data saved to: {self.output_dir}")
            print(f"📝 Log saved to: {self.log_file}")
            print()
            print("✅ Ready for Phase 2D: Temporal Alignment")
            print()
        
        return success

def main():
    """Main execution"""
    normalizer = FinancialNormalizer()
    success = normalizer.run()
    return success

if __name__ == "__main__":
    main()