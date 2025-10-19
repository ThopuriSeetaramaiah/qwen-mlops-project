"""
Training script for the Qwen MLOps project
"""
import os
import logging
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import mlflow
import mlflow.sklearn
from config.config import RANDOM_STATE, TEST_SIZE

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_data():
    """Load data from processed directory"""
    # This is a placeholder - in a real project, you would load actual data
    logger.info("Loading data...")
    # For now, creating a dummy dataset for demonstration
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=1000, n_features=10, random_state=RANDOM_STATE)
    return pd.DataFrame(X), pd.Series(y)

def train_model(X_train, y_train):
    """Train the model"""
    logger.info("Training model...")
    model = RandomForestClassifier(random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test):
    """Evaluate the model"""
    logger.info("Evaluating model...")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    return accuracy

def main():
    """Main training function"""
    logger.info("Starting training process...")
    
    # Load data
    X, y = load_data()
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    
    # Initialize MLflow
    mlflow.set_experiment("qwen-mlops-project")
    
    with mlflow.start_run():
        # Train model
        model = train_model(X_train, y_train)
        
        # Evaluate model
        accuracy = evaluate_model(model, X_test, y_test)
        
        # Log metrics
        mlflow.log_metric("accuracy", accuracy)
        
        # Log model
        mlflow.sklearn.log_model(model, "model")
        
        logger.info(f"Model trained with accuracy: {accuracy}")
    
    logger.info("Training completed successfully!")

if __name__ == "__main__":
    main()