-- Initialize database for Traffic Violation Detection System

-- Create database if it doesn't exist
CREATE DATABASE IF NOT EXISTS traffic_violations;

-- Use the database
\c traffic_violations;

-- Create extensions
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Create violations table
CREATE TABLE IF NOT EXISTS violations (
    id SERIAL PRIMARY KEY,
    violation_id VARCHAR(50) UNIQUE NOT NULL,
    violation_type VARCHAR(20) NOT NULL,
    camera_id VARCHAR(50) NOT NULL,
    timestamp TIMESTAMP NOT NULL,
    vehicle_bbox JSON NOT NULL,
    confidence_score FLOAT NOT NULL,
    snapshot_path VARCHAR(255),
    explanation_path VARCHAR(255),
    processed_status VARCHAR(20) DEFAULT 'pending',
    track_id INTEGER,
    vehicle_class VARCHAR(20),
    vehicle_class_id INTEGER,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Create performance metrics table
CREATE TABLE IF NOT EXISTS performance_metrics (
    id SERIAL PRIMARY KEY,
    metric_id VARCHAR(50) UNIQUE NOT NULL,
    metric_type VARCHAR(20) NOT NULL,
    metric_value FLOAT NOT NULL,
    evaluation_period VARCHAR(50),
    timestamp TIMESTAMP NOT NULL,
    additional_metadata JSON,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Create adversarial tests table
CREATE TABLE IF NOT EXISTS adversarial_tests (
    id SERIAL PRIMARY KEY,
    test_id VARCHAR(50) UNIQUE NOT NULL,
    attack_type VARCHAR(30) NOT NULL,
    test_parameters JSON NOT NULL,
    robustness_metrics JSON NOT NULL,
    test_timestamp TIMESTAMP NOT NULL,
    model_version VARCHAR(50),
    dataset_info JSON,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Create indexes for better performance
CREATE INDEX IF NOT EXISTS idx_violations_timestamp ON violations(timestamp);
CREATE INDEX IF NOT EXISTS idx_violations_camera_id ON violations(camera_id);
CREATE INDEX IF NOT EXISTS idx_violations_type ON violations(violation_type);
CREATE INDEX IF NOT EXISTS idx_violations_track_id ON violations(track_id);

CREATE INDEX IF NOT EXISTS idx_metrics_type ON performance_metrics(metric_type);
CREATE INDEX IF NOT EXISTS idx_metrics_timestamp ON performance_metrics(timestamp);

CREATE INDEX IF NOT EXISTS idx_tests_attack_type ON adversarial_tests(attack_type);
CREATE INDEX IF NOT EXISTS idx_tests_timestamp ON adversarial_tests(test_timestamp);

-- Insert sample data for testing
INSERT INTO violations (violation_id, violation_type, camera_id, timestamp, vehicle_bbox, confidence_score, vehicle_class)
VALUES 
    ('demo_violation_001', 'red_light', 'camera_001', NOW() - INTERVAL '1 hour', '[100, 100, 200, 200]', 0.85, 'car'),
    ('demo_violation_002', 'wrong_way', 'camera_001', NOW() - INTERVAL '30 minutes', '[300, 150, 400, 250]', 0.92, 'truck')
ON CONFLICT (violation_id) DO NOTHING;

-- Create user for the application (optional)
-- CREATE USER traffic_app WITH PASSWORD 'secure_password';
-- GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA public TO traffic_app;
-- GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA public TO traffic_app;