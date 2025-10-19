# Makefile for Qwen MLOps Project

# Variables
PYTHON = python3
PIP = pip3

# Default target
help:
	@echo "Available commands:"
	@echo "  install          - Install dependencies"
	@echo "  setup            - Set up the project environment"
	@echo "  train            - Train the model"
	@echo "  serve            - Start the model serving API"
	@echo "  test             - Run tests"
	@echo "  mlflow           - Start MLflow UI"
	@echo "  docker-build     - Build Docker image"
	@echo "  docker-run       - Run Docker container"
	@echo "  clean            - Clean temporary files"

# Install dependencies
install:
	$(PIP) install -r requirements.txt

# Set up project
setup:
	@echo "Setting up the project environment..."
	@mkdir -p data/raw data/processed data/features
	@mkdir -p models
	@mkdir -p notebooks
	@mkdir -p experiments
	@echo "Project environment set up successfully!"

# Train the model
train:
	$(PYTHON) src/models/train_model.py

# Serve the model
serve:
	$(PYTHON) src/models/serve_model.py

# Run tests
test:
	pytest tests/ -v

# Start MLflow UI
mlflow:
	mlflow ui

# Build Docker image
docker-build:
	docker build -t qwen-mlops-project .

# Run Docker container
docker-run:
	docker run -p 5000:5000 qwen-mlops-project

# Clean temporary files
clean:
	rm -rf __pycache__ */__pycache__ */*/__pycache__
	rm -rf .pytest_cache
	rm -rf mlruns

.PHONY: help install setup train serve test mlflow docker-build docker-run clean