"""
Data processing script for the Qwen MLOps project
"""
import os
import logging
import pandas as pd
from config.config import RAW_DATA_DIR, PROCESSED_DATA_DIR

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_raw_data():
    """Load raw data from the raw data directory"""
    logger.info(f"Loading raw data from {RAW_DATA_DIR}...")
    # In a real project, you would load actual data files
    # For now, creating a dummy dataset for demonstration
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=1000, n_features=10, random_state=42)
    data = pd.DataFrame(X)
    data['target'] = y
    return data

def process_data(data):
    """Process and clean the data"""
    logger.info("Processing data...")
    
    # Example processing steps
    # 1. Handle missing values
    data = data.fillna(0)
    
    # 2. Feature engineering (example)
    # data['new_feature'] = data['feature_1'] * data['feature_2']
    
    # 3. Remove outliers (example)
    # data = data[(data < data.quantile(0.99)) & (data > data.quantile(0.01))]
    
    return data

def save_processed_data(data):
    """Save processed data to the processed data directory"""
    logger.info(f"Saving processed data to {PROCESSED_DATA_DIR}...")
    
    # Create processed data directory if it doesn't exist
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    
    # Save data as CSV
    data.to_csv(f"{PROCESSED_DATA_DIR}/processed_data.csv", index=False)

def main():
    """Main data processing function"""
    logger.info("Starting data processing...")
    
    # Load raw data
    raw_data = load_raw_data()
    
    # Process data
    processed_data = process_data(raw_data)
    
    # Save processed data
    save_processed_data(processed_data)
    
    logger.info("Data processing completed successfully!")

if __name__ == "__main__":
    main()