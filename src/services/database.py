"""
Database storage layer for violations, metrics, and tests using SQLAlchemy.
"""
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text, Boolean, JSON
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
from contextlib import contextmanager

from src.models.data_models import ViolationEvent, RobustnessMetrics
from config.settings import settings


logger = logging.getLogger(__name__)

Base = declarative_base()


class ViolationRecord(Base):
    """Database model for violation events."""
    __tablename__ = "violations"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    violation_id = Column(String(50), unique=True, nullable=False)
    violation_type = Column(String(20), nullable=False)
    camera_id = Column(String(50), nullable=False)
    timestamp = Column(DateTime, nullable=False)
    vehicle_bbox = Column(JSON, nullable=False)  # Store as JSON: [x1, y1, x2, y2]
    confidence_score = Column(Float, nullable=False)
    snapshot_path = Column(String(255))
    explanation_path = Column(String(255))
    processed_status = Column(String(20), default="pending")
    track_id = Column(Integer)
    vehicle_class = Column(String(20))
    vehicle_class_id = Column(Integer)
    created_at = Column(DateTime, default=datetime.utcnow)


class PerformanceMetric(Base):
    """Database model for performance metrics."""
    __tablename__ = "performance_metrics"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    metric_id = Column(String(50), unique=True, nullable=False)
    metric_type = Column(String(20), nullable=False)  # accuracy, fairness, drift
    metric_value = Column(Float, nullable=False)
    evaluation_period = Column(String(50))  # e.g., "2024-01-01_to_2024-01-07"
    timestamp = Column(DateTime, nullable=False)
    additional_metadata = Column(JSON)  # Store additional metric data
    created_at = Column(DateTime, default=datetime.utcnow)


class AdversarialTest(Base):
    """Database model for adversarial test results."""
    __tablename__ = "adversarial_tests"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    test_id = Column(String(50), unique=True, nullable=False)
    attack_type = Column(String(30), nullable=False)
    test_parameters = Column(JSON, nullable=False)
    robustness_metrics = Column(JSON, nullable=False)
    test_timestamp = Column(DateTime, nullable=False)
    model_version = Column(String(50))
    dataset_info = Column(JSON)
    created_at = Column(DateTime, default=datetime.utcnow)


class DatabaseManager:
    """Database manager for handling all database operations."""
    
    def __init__(self, database_url: str = None):
        """Initialize database manager.
        
        Args:
            database_url: Database connection URL
        """
        self.database_url = database_url or settings.DATABASE_URL
        self.engine = create_engine(self.database_url, echo=False)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
        
        # Create tables
        self.create_tables()
        
        logger.info(f"DatabaseManager initialized with URL: {self.database_url}")
    
    def create_tables(self):
        """Create database tables if they don't exist."""
        try:
            Base.metadata.create_all(bind=self.engine)
            logger.info("Database tables created successfully")
        except Exception as e:
            logger.error(f"Error creating database tables: {e}")
            raise
    
    @contextmanager
    def get_session(self) -> Session:
        """Get database session with automatic cleanup.
        
        Yields:
            Database session
        """
        session = self.SessionLocal()
        try:
            yield session
            session.commit()
        except Exception as e:
            session.rollback()
            logger.error(f"Database session error: {e}")
            raise
        finally:
            session.close()
    
    def save_violation(self, violation: ViolationEvent) -> bool:
        """Save a violation event to database.
        
        Args:
            violation: Violation event to save
            
        Returns:
            True if saved successfully, False otherwise
        """
        try:
            with self.get_session() as session:
                # Check if violation already exists
                existing = session.query(ViolationRecord).filter_by(
                    violation_id=violation.violation_id
                ).first()
                
                if existing:
                    logger.warning(f"Violation {violation.violation_id} already exists")
                    return False
                
                # Create new violation record
                violation_record = ViolationRecord(
                    violation_id=violation.violation_id,
                    violation_type=violation.violation_type,
                    camera_id=violation.camera_id,
                    timestamp=violation.timestamp,
                    vehicle_bbox=list(violation.vehicle_detection.bbox),
                    confidence_score=violation.confidence,
                    snapshot_path=violation.snapshot_path,
                    explanation_path=violation.explanation_path,
                    track_id=violation.track_id,
                    vehicle_class=violation.vehicle_detection.class_name,
                    vehicle_class_id=violation.vehicle_detection.class_id
                )
                
                session.add(violation_record)
                session.commit()
                
                logger.info(f"Saved violation {violation.violation_id} to database")
                return True
                
        except Exception as e:
            logger.error(f"Error saving violation: {e}")
            return False
    
    def get_violations(self, filters: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """Retrieve violations with optional filters.
        
        Args:
            filters: Dictionary of filters to apply
            
        Returns:
            List of violation dictionaries
        """
        try:
            with self.get_session() as session:
                query = session.query(ViolationRecord)
                
                # Apply filters
                if filters:
                    if 'violation_type' in filters:
                        query = query.filter(ViolationRecord.violation_type == filters['violation_type'])
                    
                    if 'camera_id' in filters:
                        query = query.filter(ViolationRecord.camera_id == filters['camera_id'])
                    
                    if 'start_date' in filters:
                        query = query.filter(ViolationRecord.timestamp >= filters['start_date'])
                    
                    if 'end_date' in filters:
                        query = query.filter(ViolationRecord.timestamp <= filters['end_date'])
                    
                    if 'track_id' in filters:
                        query = query.filter(ViolationRecord.track_id == filters['track_id'])
                    
                    if 'processed_status' in filters:
                        query = query.filter(ViolationRecord.processed_status == filters['processed_status'])
                
                # Order by timestamp (newest first)
                query = query.order_by(ViolationRecord.timestamp.desc())
                
                # Apply limit if specified
                if filters and 'limit' in filters:
                    query = query.limit(filters['limit'])
                
                violations = []
                for record in query.all():
                    violations.append({
                        'id': record.id,
                        'violation_id': record.violation_id,
                        'violation_type': record.violation_type,
                        'camera_id': record.camera_id,
                        'timestamp': record.timestamp,
                        'vehicle_bbox': record.vehicle_bbox,
                        'confidence_score': record.confidence_score,
                        'snapshot_path': record.snapshot_path,
                        'explanation_path': record.explanation_path,
                        'processed_status': record.processed_status,
                        'track_id': record.track_id,
                        'vehicle_class': record.vehicle_class,
                        'vehicle_class_id': record.vehicle_class_id,
                        'created_at': record.created_at
                    })
                
                return violations
                
        except Exception as e:
            logger.error(f"Error retrieving violations: {e}")
            return []
    
    def update_violation_status(self, violation_id: str, status: str) -> bool:
        """Update violation processing status.
        
        Args:
            violation_id: Violation identifier
            status: New status
            
        Returns:
            True if updated successfully, False otherwise
        """
        try:
            with self.get_session() as session:
                violation = session.query(ViolationRecord).filter_by(
                    violation_id=violation_id
                ).first()
                
                if violation:
                    violation.processed_status = status
                    session.commit()
                    logger.info(f"Updated violation {violation_id} status to {status}")
                    return True
                else:
                    logger.warning(f"Violation {violation_id} not found for status update")
                    return False
                    
        except Exception as e:
            logger.error(f"Error updating violation status: {e}")
            return False
    
    def save_performance_metric(self, metric_type: str, metric_value: float,
                               evaluation_period: str = None, 
                               metadata: Dict[str, Any] = None) -> bool:
        """Save performance metric to database.
        
        Args:
            metric_type: Type of metric (accuracy, fairness, drift)
            metric_value: Metric value
            evaluation_period: Period this metric covers
            metadata: Additional metadata
            
        Returns:
            True if saved successfully, False otherwise
        """
        try:
            with self.get_session() as session:
                metric_id = f"{metric_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                
                metric_record = PerformanceMetric(
                    metric_id=metric_id,
                    metric_type=metric_type,
                    metric_value=metric_value,
                    evaluation_period=evaluation_period,
                    timestamp=datetime.now(),
                    additional_metadata=metadata or {}
                )
                
                session.add(metric_record)
                session.commit()
                
                logger.info(f"Saved performance metric {metric_id}")
                return True
                
        except Exception as e:
            logger.error(f"Error saving performance metric: {e}")
            return False
    
    def get_performance_metrics(self, metric_type: str = None, 
                               start_date: datetime = None,
                               end_date: datetime = None) -> List[Dict[str, Any]]:
        """Retrieve performance metrics with optional filters.
        
        Args:
            metric_type: Filter by metric type
            start_date: Filter by start date
            end_date: Filter by end date
            
        Returns:
            List of metric dictionaries
        """
        try:
            with self.get_session() as session:
                query = session.query(PerformanceMetric)
                
                if metric_type:
                    query = query.filter(PerformanceMetric.metric_type == metric_type)
                
                if start_date:
                    query = query.filter(PerformanceMetric.timestamp >= start_date)
                
                if end_date:
                    query = query.filter(PerformanceMetric.timestamp <= end_date)
                
                query = query.order_by(PerformanceMetric.timestamp.desc())
                
                metrics = []
                for record in query.all():
                    metrics.append({
                        'id': record.id,
                        'metric_id': record.metric_id,
                        'metric_type': record.metric_type,
                        'metric_value': record.metric_value,
                        'evaluation_period': record.evaluation_period,
                        'timestamp': record.timestamp,
                        'additional_metadata': record.additional_metadata,
                        'created_at': record.created_at
                    })
                
                return metrics
                
        except Exception as e:
            logger.error(f"Error retrieving performance metrics: {e}")
            return []
    
    def save_adversarial_test(self, test_id: str, attack_type: str,
                             test_parameters: Dict[str, Any],
                             robustness_metrics: RobustnessMetrics,
                             model_version: str = None) -> bool:
        """Save adversarial test results to database.
        
        Args:
            test_id: Test identifier
            attack_type: Type of adversarial attack
            test_parameters: Test configuration parameters
            robustness_metrics: Test results
            model_version: Model version tested
            
        Returns:
            True if saved successfully, False otherwise
        """
        try:
            with self.get_session() as session:
                # Convert robustness metrics to dict
                metrics_dict = {
                    'attack_type': robustness_metrics.attack_type,
                    'detection_failure_rate': robustness_metrics.detection_failure_rate,
                    'false_positive_rate': robustness_metrics.false_positive_rate,
                    'map_drop_percentage': robustness_metrics.map_drop_percentage,
                    'confidence_shift': robustness_metrics.confidence_shift,
                    'evaluation_timestamp': robustness_metrics.evaluation_timestamp.isoformat()
                }
                
                test_record = AdversarialTest(
                    test_id=test_id,
                    attack_type=attack_type,
                    test_parameters=test_parameters,
                    robustness_metrics=metrics_dict,
                    test_timestamp=robustness_metrics.evaluation_timestamp,
                    model_version=model_version
                )
                
                session.add(test_record)
                session.commit()
                
                logger.info(f"Saved adversarial test {test_id}")
                return True
                
        except Exception as e:
            logger.error(f"Error saving adversarial test: {e}")
            return False
    
    def get_database_stats(self) -> Dict[str, Any]:
        """Get database statistics.
        
        Returns:
            Dictionary with database statistics
        """
        try:
            with self.get_session() as session:
                # Count violations
                total_violations = session.query(ViolationRecord).count()
                
                # Count by violation type
                violation_types = {}
                for record in session.query(ViolationRecord.violation_type, 
                                          session.query(ViolationRecord).filter_by(
                                              violation_type=ViolationRecord.violation_type
                                          ).count().label('count')).group_by(ViolationRecord.violation_type):
                    violation_types[record[0]] = record[1]
                
                # Count performance metrics
                total_metrics = session.query(PerformanceMetric).count()
                
                # Count adversarial tests
                total_tests = session.query(AdversarialTest).count()
                
                # Get date range
                oldest_violation = session.query(ViolationRecord).order_by(
                    ViolationRecord.timestamp.asc()
                ).first()
                newest_violation = session.query(ViolationRecord).order_by(
                    ViolationRecord.timestamp.desc()
                ).first()
                
                return {
                    'total_violations': total_violations,
                    'violation_types': violation_types,
                    'total_performance_metrics': total_metrics,
                    'total_adversarial_tests': total_tests,
                    'oldest_violation': oldest_violation.timestamp.isoformat() if oldest_violation else None,
                    'newest_violation': newest_violation.timestamp.isoformat() if newest_violation else None
                }
                
        except Exception as e:
            logger.error(f"Error getting database stats: {e}")
            return {}
    
    def cleanup_old_records(self, days_to_keep: int = 90) -> Dict[str, int]:
        """Clean up old database records.
        
        Args:
            days_to_keep: Number of days of records to keep
            
        Returns:
            Dictionary with cleanup statistics
        """
        try:
            cutoff_date = datetime.now() - timedelta(days=days_to_keep)
            cleanup_stats = {}
            
            with self.get_session() as session:
                # Clean up old violations
                old_violations = session.query(ViolationRecord).filter(
                    ViolationRecord.timestamp < cutoff_date
                ).count()
                
                session.query(ViolationRecord).filter(
                    ViolationRecord.timestamp < cutoff_date
                ).delete()
                
                cleanup_stats['violations_deleted'] = old_violations
                
                # Clean up old metrics
                old_metrics = session.query(PerformanceMetric).filter(
                    PerformanceMetric.timestamp < cutoff_date
                ).count()
                
                session.query(PerformanceMetric).filter(
                    PerformanceMetric.timestamp < cutoff_date
                ).delete()
                
                cleanup_stats['metrics_deleted'] = old_metrics
                
                # Clean up old tests
                old_tests = session.query(AdversarialTest).filter(
                    AdversarialTest.test_timestamp < cutoff_date
                ).count()
                
                session.query(AdversarialTest).filter(
                    AdversarialTest.test_timestamp < cutoff_date
                ).delete()
                
                cleanup_stats['tests_deleted'] = old_tests
                
                session.commit()
                
                logger.info(f"Database cleanup completed: {cleanup_stats}")
                return cleanup_stats
                
        except Exception as e:
            logger.error(f"Error during database cleanup: {e}")
            return {}