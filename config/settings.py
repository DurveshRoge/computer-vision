"""
Configuration settings for the traffic violation detection system.
"""
import os
from typing import List
from pydantic import BaseSettings


class Settings(BaseSettings):
    """Application settings."""
    
    # Database settings
    DATABASE_URL: str = "sqlite:///./traffic_violations.db"
    
    # Model settings
    YOLO_MODEL_PATH: str = "yolov8n.pt"
    CONFIDENCE_THRESHOLD: float = 0.5
    NMS_THRESHOLD: float = 0.4
    
    # Video processing settings
    TARGET_FPS: int = 15
    FRAME_WIDTH: int = 1280
    FRAME_HEIGHT: int = 720
    
    # Storage settings
    SNAPSHOTS_DIR: str = "./data/snapshots"
    EXPLANATIONS_DIR: str = "./data/explanations"
    REPORTS_DIR: str = "./data/reports"
    
    # API settings
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    SECRET_KEY: str = "your-secret-key-here"
    
    # Adversarial testing settings
    ADVERSARIAL_EPSILON: float = 0.03
    ADVERSARIAL_ITERATIONS: int = 40
    
    # Traffic rules
    RED_LIGHT_VIOLATION_ENABLED: bool = True
    WRONG_WAY_VIOLATION_ENABLED: bool = True
    SPEED_LIMIT_VIOLATION_ENABLED: bool = False
    
    # Explainability settings
    SHAP_ENABLED: bool = True
    LIME_ENABLED: bool = True
    EXPLANATION_SAMPLES: int = 100
    
    class Config:
        env_file = ".env"


# Global settings instance
settings = Settings()