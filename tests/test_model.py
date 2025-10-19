"""
Tests for the Qwen MLOps project
"""
import pytest
import pandas as pd
from sklearn.datasets import make_classification
from src.models.train_model import train_model, evaluate_model


def test_train_model():
    """Test the model training function"""
    # Create dummy data for testing
    X, y = make_classification(n_samples=100, n_features=10, random_state=42)
    X_train = pd.DataFrame(X[:80])
    y_train = y[:80]
    
    # Train the model
    model = train_model(X_train, y_train)
    
    # Check that the model was trained
    assert model is not None
    assert hasattr(model, 'predict')


def test_evaluate_model():
    """Test the model evaluation function"""
    # Create dummy data for testing
    X, y = make_classification(n_samples=100, n_features=10, random_state=42)
    X_train = pd.DataFrame(X[:80])
    y_train = y[:80]
    X_test = pd.DataFrame(X[80:])
    y_test = y[80:]
    
    # Train a model
    model = train_model(X_train, y_train)
    
    # Evaluate the model
    accuracy = evaluate_model(model, X_test, y_test)
    
    # Check that accuracy is a float between 0 and 1
    assert isinstance(accuracy, float)
    assert 0 <= accuracy <= 1