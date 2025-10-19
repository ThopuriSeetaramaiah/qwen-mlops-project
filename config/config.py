# Configuration for Qwen MLOps Project

# Data paths
DATA_DIR = "data"
RAW_DATA_DIR = f"{DATA_DIR}/raw"
PROCESSED_DATA_DIR = f"{DATA_DIR}/processed"
FEATURES_DATA_DIR = f"{DATA_DIR}/features"

# Model paths
MODELS_DIR = "models"

# Experiment tracking
MLFLOW_TRACKING_URI = "mlruns"
EXPERIMENT_NAME = "qwen-mlops-project"

# Model parameters
RANDOM_STATE = 42
TEST_SIZE = 0.2