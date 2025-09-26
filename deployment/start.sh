#!/bin/bash

# Start script for the containerized application
set -e

echo "Starting Traffic Violation Detection System..."

# Create necessary directories
mkdir -p /app/data/snapshots /app/data/explanations /app/data/reports /app/logs

# Set proper permissions
chown -R www-data:www-data /var/www/html
chmod -R 755 /app/data

# Wait for database to be ready
echo "Waiting for database to be ready..."
while ! nc -z db 5432; do
  echo "Waiting for PostgreSQL..."
  sleep 2
done
echo "Database is ready!"

# Wait for Redis to be ready
echo "Waiting for Redis to be ready..."
while ! nc -z redis 6379; do
  echo "Waiting for Redis..."
  sleep 2
done
echo "Redis is ready!"

# Initialize database if needed
echo "Initializing database..."
python -c "
try:
    from src.services.database import DatabaseManager
    db = DatabaseManager()
    print('Database initialized successfully')
except Exception as e:
    print(f'Database initialization error: {e}')
    # Continue anyway for development
"

# Download YOLO model if not exists
echo "Checking YOLO model..."
python -c "
import os
from ultralytics import YOLO
model_path = os.getenv('YOLO_MODEL_PATH', 'yolov8n.pt')
if not os.path.exists(f'/app/models/{model_path}'):
    print(f'Downloading {model_path}...')
    model = YOLO(model_path)
    print('Model downloaded successfully')
else:
    print('Model already exists')
"

# Test API startup
echo "Testing API startup..."
python -c "
try:
    from src.api.main import app
    print('API module loaded successfully')
except Exception as e:
    print(f'API startup error: {e}')
    exit(1)
"

echo "All checks passed. Starting services..."

# Start nginx in the background
echo "Starting Nginx..."
nginx -t && nginx -g "daemon off;" &

# Wait a moment for nginx to start
sleep 3

# Start the FastAPI application
echo "Starting FastAPI backend..."
cd /app
export PYTHONPATH=/app
python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --workers 4 --log-level info

# Keep the container running
wait