#!/bin/bash

# DiaSmart Analytics Backend Startup Script

echo "Starting DiaSmart Analytics Backend..."

# Set environment variables
export DATABASE_URL=${DATABASE_URL:-"sqlite:///./diasmart.db"}
export JWT_SECRET_KEY=${JWT_SECRET_KEY:-"diasmart-secret-key-change-in-production"}
export MODEL_PATH=${MODEL_PATH:-"diabetes_model.joblib"}

# Initialize database
echo "Initializing database..."
python3 -c "
from models import init_db
init_db()
print('Database initialized successfully')
"

# Start the FastAPI server
echo "Starting FastAPI server on port 8000..."
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
