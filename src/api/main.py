"""
FastAPI backend service for traffic violation detection system.
"""
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
from fastapi import FastAPI, HTTPException, Depends, UploadFile, File, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
import os
import tempfile
import uuid

from src.services.database import DatabaseManager
from src.services.detection_pipeline import DetectionTrackingPipeline
from src.services.video_processor import BatchProcessor
from src.services.adversarial_testing import AdversarialTester
from src.services.explainability import ExplanationManager
from config.settings import settings


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Traffic Violation Detection API",
    description="AI-powered traffic violation detection with adversarial testing and explainability",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize services
db_manager = DatabaseManager()
detection_pipeline = DetectionTrackingPipeline()
batch_processor = BatchProcessor()
adversarial_tester = AdversarialTester()
explanation_manager = ExplanationManager()


# Pydantic models for API
class ViolationResponse(BaseModel):
    """Response model for violation data."""
    id: int
    violation_id: str
    violation_type: str
    camera_id: str
    timestamp: datetime
    vehicle_bbox: List[int]
    confidence_score: float
    snapshot_path: Optional[str] = None
    explanation_path: Optional[str] = None
    processed_status: str
    track_id: Optional[int] = None
    vehicle_class: Optional[str] = None


class ViolationFilter(BaseModel):
    """Filter model for violation queries."""
    violation_type: Optional[str] = None
    camera_id: Optional[str] = None
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    track_id: Optional[int] = None
    processed_status: Optional[str] = None
    limit: Optional[int] = 100


class ProcessingJobResponse(BaseModel):
    """Response model for processing jobs."""
    job_id: str
    status: str
    created_at: datetime
    progress: float
    message: str


class SystemStatsResponse(BaseModel):
    """Response model for system statistics."""
    total_violations: int
    violations_by_type: Dict[str, int]
    active_tracks: int
    processing_stats: Dict[str, Any]
    database_stats: Dict[str, Any]


# Global job tracking
processing_jobs = {}


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "Traffic Violation Detection API",
        "version": "1.0.0",
        "status": "running"
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    try:
        # Check database connection
        db_stats = db_manager.get_database_stats()
        
        # Check detection pipeline
        pipeline_stats = detection_pipeline.get_pipeline_stats()
        
        return {
            "status": "healthy",
            "timestamp": datetime.now(),
            "database": "connected" if db_stats else "error",
            "detection_pipeline": "ready" if pipeline_stats else "error",
            "services": {
                "adversarial_testing": len(adversarial_tester.get_available_attacks()),
                "explainability": len(explanation_manager.get_available_methods())
            }
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=503, detail="Service unhealthy")


@app.get("/violations", response_model=List[ViolationResponse])
async def get_violations(
    violation_type: Optional[str] = None,
    camera_id: Optional[str] = None,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
    limit: int = 100
):
    """Get violations with optional filtering."""
    try:
        filters = {
            "violation_type": violation_type,
            "camera_id": camera_id,
            "start_date": start_date,
            "end_date": end_date,
            "limit": limit
        }
        
        # Remove None values
        filters = {k: v for k, v in filters.items() if v is not None}
        
        violations = db_manager.get_violations(filters)
        
        return [ViolationResponse(**violation) for violation in violations]
        
    except Exception as e:
        logger.error(f"Error retrieving violations: {e}")
        raise HTTPException(status_code=500, detail="Error retrieving violations")


@app.get("/violations/{violation_id}")
async def get_violation(violation_id: str):
    """Get specific violation by ID."""
    try:
        violations = db_manager.get_violations({"violation_id": violation_id})
        
        if not violations:
            raise HTTPException(status_code=404, detail="Violation not found")
        
        return ViolationResponse(**violations[0])
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error retrieving violation {violation_id}: {e}")
        raise HTTPException(status_code=500, detail="Error retrieving violation")


@app.get("/violations/{violation_id}/snapshot")
async def get_violation_snapshot(violation_id: str):
    """Get violation snapshot image."""
    try:
        violations = db_manager.get_violations({"violation_id": violation_id})
        
        if not violations:
            raise HTTPException(status_code=404, detail="Violation not found")
        
        snapshot_path = violations[0].get("snapshot_path")
        if not snapshot_path or not os.path.exists(snapshot_path):
            raise HTTPException(status_code=404, detail="Snapshot not found")
        
        return FileResponse(snapshot_path, media_type="image/jpeg")
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error retrieving snapshot for {violation_id}: {e}")
        raise HTTPException(status_code=500, detail="Error retrieving snapshot")


@app.post("/violations/{violation_id}/explanation")
async def generate_explanation(violation_id: str, method: str = "shap"):
    """Generate explanation for a violation."""
    try:
        if method not in explanation_manager.get_available_methods():
            raise HTTPException(status_code=400, detail=f"Explanation method {method} not available")
        
        violations = db_manager.get_violations({"violation_id": violation_id})
        if not violations:
            raise HTTPException(status_code=404, detail="Violation not found")
        
        # For demo purposes, return mock explanation
        # In a full implementation, you would load the original frame and generate explanation
        explanation_result = {
            "violation_id": violation_id,
            "method": method,
            "explanation_path": f"/explanations/{violation_id}_{method}.png",
            "confidence_contributions": {
                "top_left": 0.2,
                "top_right": 0.15,
                "bottom_left": 0.25,
                "bottom_right": 0.1,
                "center": 0.3
            },
            "generated_at": datetime.now()
        }
        
        return explanation_result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error generating explanation for {violation_id}: {e}")
        raise HTTPException(status_code=500, detail="Error generating explanation")


@app.post("/process-video", response_model=ProcessingJobResponse)
async def process_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    camera_id: str = "default"
):
    """Process uploaded video file for violations."""
    try:
        # Validate file type
        if not file.filename.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
            raise HTTPException(status_code=400, detail="Invalid video file format")
        
        # Create temporary file
        job_id = str(uuid.uuid4())
        temp_dir = tempfile.mkdtemp()
        temp_path = os.path.join(temp_dir, file.filename)
        
        # Save uploaded file
        with open(temp_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
        
        # Create processing job
        job = ProcessingJobResponse(
            job_id=job_id,
            status="queued",
            created_at=datetime.now(),
            progress=0.0,
            message="Video processing queued"
        )
        
        processing_jobs[job_id] = job
        
        # Start background processing
        background_tasks.add_task(process_video_background, job_id, temp_path, camera_id)
        
        return job
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing video upload: {e}")
        raise HTTPException(status_code=500, detail="Error processing video")


async def process_video_background(job_id: str, video_path: str, camera_id: str):
    """Background task for video processing."""
    try:
        job = processing_jobs[job_id]
        job.status = "processing"
        job.message = "Processing video..."
        
        # Validate video
        validation_result = batch_processor.validate_video_file(video_path)
        if not validation_result["valid"]:
            job.status = "failed"
            job.message = f"Invalid video: {validation_result['error']}"
            return
        
        job.progress = 0.1
        job.message = "Video validated, starting detection..."
        
        # Process video (simplified for demo)
        # In a full implementation, you would:
        # 1. Process each frame through detection pipeline
        # 2. Detect violations
        # 3. Save snapshots and violations to database
        # 4. Update progress regularly
        
        import time
        for i in range(10):
            time.sleep(1)  # Simulate processing
            job.progress = 0.1 + (i + 1) * 0.08
            job.message = f"Processing frame batch {i + 1}/10..."
        
        job.status = "completed"
        job.progress = 1.0
        job.message = "Video processing completed"
        
        # Clean up temporary file
        os.remove(video_path)
        os.rmdir(os.path.dirname(video_path))
        
    except Exception as e:
        logger.error(f"Error in background video processing: {e}")
        job.status = "failed"
        job.message = f"Processing failed: {str(e)}"


@app.get("/jobs/{job_id}", response_model=ProcessingJobResponse)
async def get_job_status(job_id: str):
    """Get processing job status."""
    if job_id not in processing_jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    return processing_jobs[job_id]


@app.get("/jobs")
async def get_all_jobs():
    """Get all processing jobs."""
    return list(processing_jobs.values())


@app.post("/adversarial-test")
async def run_adversarial_test(
    attack_type: str,
    background_tasks: BackgroundTasks,
    num_samples: int = 10
):
    """Run adversarial robustness test."""
    try:
        available_attacks = adversarial_tester.get_available_attacks()
        if attack_type not in available_attacks:
            raise HTTPException(
                status_code=400, 
                detail=f"Attack type {attack_type} not available. Available: {available_attacks}"
            )
        
        # Create test job
        job_id = str(uuid.uuid4())
        job = ProcessingJobResponse(
            job_id=job_id,
            status="running",
            created_at=datetime.now(),
            progress=0.0,
            message=f"Running {attack_type} adversarial test..."
        )
        
        processing_jobs[job_id] = job
        
        # Start background test
        background_tasks.add_task(run_adversarial_test_background, job_id, attack_type, num_samples)
        
        return job
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error starting adversarial test: {e}")
        raise HTTPException(status_code=500, detail="Error starting adversarial test")


async def run_adversarial_test_background(job_id: str, attack_type: str, num_samples: int):
    """Background task for adversarial testing."""
    try:
        job = processing_jobs[job_id]
        
        # Create dummy test frames
        import numpy as np
        test_frames = [np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8) 
                      for _ in range(num_samples)]
        
        job.progress = 0.2
        job.message = "Generating adversarial examples..."
        
        # Generate adversarial examples
        adversarial_frames = adversarial_tester.generate_attacks(test_frames, attack_type)
        
        job.progress = 0.6
        job.message = "Evaluating robustness..."
        
        # Evaluate robustness
        metrics = adversarial_tester.evaluate_robustness(test_frames, adversarial_frames)
        
        # Save results to database
        db_manager.save_adversarial_test(
            test_id=job_id,
            attack_type=attack_type,
            test_parameters={"num_samples": num_samples},
            robustness_metrics=metrics
        )
        
        job.status = "completed"
        job.progress = 1.0
        job.message = f"Adversarial test completed. DFR: {metrics.detection_failure_rate:.3f}"
        
    except Exception as e:
        logger.error(f"Error in adversarial test: {e}")
        job.status = "failed"
        job.message = f"Test failed: {str(e)}"


@app.get("/adversarial-tests")
async def get_adversarial_tests():
    """Get adversarial test results."""
    try:
        # Get recent adversarial tests from database
        # This would be implemented with proper database queries
        return {
            "tests": [],
            "available_attacks": adversarial_tester.get_available_attacks(),
            "message": "Adversarial test results (implementation pending)"
        }
    except Exception as e:
        logger.error(f"Error retrieving adversarial tests: {e}")
        raise HTTPException(status_code=500, detail="Error retrieving test results")


@app.get("/stats", response_model=SystemStatsResponse)
async def get_system_stats():
    """Get system statistics."""
    try:
        # Get database stats
        db_stats = db_manager.get_database_stats()
        
        # Get pipeline stats
        pipeline_stats = detection_pipeline.get_pipeline_stats()
        
        return SystemStatsResponse(
            total_violations=db_stats.get("total_violations", 0),
            violations_by_type=db_stats.get("violation_types", {}),
            active_tracks=pipeline_stats.get("active_tracks", 0),
            processing_stats=pipeline_stats,
            database_stats=db_stats
        )
        
    except Exception as e:
        logger.error(f"Error retrieving system stats: {e}")
        raise HTTPException(status_code=500, detail="Error retrieving statistics")


@app.get("/config")
async def get_configuration():
    """Get system configuration."""
    return {
        "detection": {
            "confidence_threshold": detection_pipeline.confidence_threshold,
            "model_path": detection_pipeline.model_path,
            "tracking_enabled": detection_pipeline.tracking_enabled
        },
        "adversarial": {
            "available_attacks": adversarial_tester.get_available_attacks(),
            "epsilon": settings.ADVERSARIAL_EPSILON,
            "iterations": settings.ADVERSARIAL_ITERATIONS
        },
        "explainability": {
            "available_methods": explanation_manager.get_available_methods(),
            "shap_enabled": settings.SHAP_ENABLED,
            "lime_enabled": settings.LIME_ENABLED
        },
        "storage": {
            "snapshots_dir": settings.SNAPSHOTS_DIR,
            "explanations_dir": settings.EXPLANATIONS_DIR,
            "reports_dir": settings.REPORTS_DIR
        }
    }


@app.post("/config/detection")
async def update_detection_config(confidence_threshold: float):
    """Update detection configuration."""
    try:
        if not (0.0 <= confidence_threshold <= 1.0):
            raise HTTPException(status_code=400, detail="Confidence threshold must be between 0 and 1")
        
        detection_pipeline.update_confidence_threshold(confidence_threshold)
        
        return {
            "message": "Detection configuration updated",
            "confidence_threshold": confidence_threshold
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error updating detection config: {e}")
        raise HTTPException(status_code=500, detail="Error updating configuration")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=settings.API_HOST, port=settings.API_PORT)