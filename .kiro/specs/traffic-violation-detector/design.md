# Design Document

## Overview

The AI-powered traffic violation detection system is designed as a modular, scalable solution that processes CCTV feeds to detect traffic violations while providing robust adversarial testing, explainability, and auditing capabilities. The system follows a microservices architecture with clear separation of concerns between detection, analysis, and reporting components.

## Architecture

### High-Level Architecture

```mermaid
graph TB
    A[CCTV Feed Input] --> B[Video Processing Service]
    B --> C[Vehicle Detection Engine]
    C --> C1[DeepSORT Vehicle Tracker]
    C1 --> D[Violation Detection Logic]
    D --> E[Snapshot Capture Service]
    E --> F[Database Storage]
    
    C --> G[Explainability Engine]
    G --> H[SHAP/LIME Processor]
    
    I[Adversarial Testing Module] --> C
    I --> J[Attack Generator]
    J --> K[Robustness Evaluator]
    
    F --> L[Audit Report Generator]
    L --> M[Performance Metrics]
    L --> N[Fairness Analyzer]
    L --> O[Drift Detector]
    
    P[Admin Dashboard] --> F
    P --> G
    P --> L
    
    Q[Configuration Manager] --> C
    Q --> D
    Q --> I
```

### System Components

1. **Video Processing Service**: Handles CCTV feed ingestion and frame extraction
2. **Vehicle Detection Engine**: Core ML model (YOLOv8/Detectron2) for vehicle detection
3. **Violation Detection Logic**: Rule-based system for identifying traffic violations
4. **Explainability Engine**: Generates SHAP/LIME visualizations
5. **Adversarial Testing Module**: Creates and evaluates adversarial inputs
6. **Audit Report Generator**: Produces performance and fairness reports
7. **Admin Dashboard**: React-based web interface with FastAPI backend for monitoring and management
8. **Configuration Manager**: Handles system settings and model parameters

## Components and Interfaces

### 1. Video Processing Service

**Purpose**: Ingests CCTV feeds and prepares frames for analysis

**Key Classes**:
- `VideoStreamHandler`: Manages live CCTV connections
- `FrameExtractor`: Extracts and preprocesses individual frames
- `VideoFileProcessor`: Handles recorded video files (primary mode for initial prototype)
- `BatchProcessor`: Processes video files in offline batch mode for demo purposes

**Interfaces**:
```python
class IVideoProcessor:
    def connect_stream(self, stream_url: str) -> bool
    def get_next_frame(self) -> np.ndarray
    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray
    def disconnect_stream(self) -> None
```

### 2. Vehicle Detection Engine

**Purpose**: Detects vehicles in video frames using deep learning models

**Key Classes**:
- `YOLOv8Detector`: YOLOv8 implementation wrapper
- `Detectron2Detector`: Detectron2 implementation wrapper
- `DetectionResult`: Data structure for detection outputs
- `ModelManager`: Handles model loading and versioning

**Interfaces**:
```python
class IVehicleDetector:
    def load_model(self, model_path: str) -> bool
    def detect_vehicles(self, frame: np.ndarray) -> List[DetectionResult]
    def get_confidence_threshold(self) -> float
    def set_confidence_threshold(self, threshold: float) -> None
```

### 3. Violation Detection Logic

**Purpose**: Analyzes vehicle movements to identify traffic violations

**Key Classes**:
- `TrafficRuleEngine`: Defines and enforces traffic rules
- `ViolationDetector`: Main violation detection logic
- `LaneManager`: Manages lane definitions and boundaries
- `TrafficLightDetector`: Detects traffic signal states
- `VehicleTracker`: DeepSORT-based tracking for associating violations with unique vehicle IDs

**Interfaces**:
```python
class IViolationDetector:
    def configure_rules(self, rules: Dict[str, Any]) -> None
    def detect_violations(self, detections: List[DetectionResult], 
                         frame: np.ndarray) -> List[ViolationEvent]
    def update_lane_masks(self, lane_config: Dict) -> None
```

### 4. Explainability Engine

**Purpose**: Generates explanations for model decisions using SHAP/LIME

**Key Classes**:
- `SHAPExplainer`: SHAP-based explanations
- `LIMEExplainer`: LIME-based explanations
- `ExplanationVisualizer`: Creates visual overlays
- `ExplanationStorage`: Manages explanation artifacts

**Interfaces**:
```python
class IExplainer:
    def generate_explanation(self, frame: np.ndarray, 
                           detection: DetectionResult) -> ExplanationResult
    def create_visualization(self, explanation: ExplanationResult) -> np.ndarray
    def save_explanation(self, explanation: ExplanationResult, 
                        violation_id: str) -> bool
```

### 5. Adversarial Testing Module

**Purpose**: Tests model robustness against various adversarial inputs

**Key Classes**:
- `AdversarialAttackGenerator`: Creates adversarial examples
- `RobustnessEvaluator`: Measures model performance under attacks
- `AttackStrategy`: Base class for different attack types
- `DefenseManager`: Implements defensive measures

**Interfaces**:
```python
class IAdversarialTester:
    def generate_attacks(self, frames: List[np.ndarray], 
                        attack_type: str) -> List[np.ndarray]
    def evaluate_robustness(self, clean_frames: List[np.ndarray], 
                          adversarial_frames: List[np.ndarray]) -> RobustnessMetrics
    def apply_defenses(self, frame: np.ndarray) -> np.ndarray
```

## Data Models

### Core Data Structures

```python
@dataclass
class DetectionResult:
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    confidence: float
    class_id: int
    class_name: str
    timestamp: datetime
    frame_id: str

@dataclass
class ViolationEvent:
    violation_id: str
    violation_type: str  # "red_light", "wrong_way"
    vehicle_detection: DetectionResult
    snapshot_path: str
    confidence: float
    timestamp: datetime
    camera_id: str
    explanation_path: Optional[str] = None

@dataclass
class ExplanationResult:
    explanation_type: str  # "shap", "lime"
    feature_importance: np.ndarray
    visualization_path: str
    confidence_contribution: Dict[str, float]
    timestamp: datetime

@dataclass
class RobustnessMetrics:
    attack_type: str
    detection_failure_rate: float
    false_positive_rate: float
    map_drop_percentage: float
    confidence_shift: float
    evaluation_timestamp: datetime
```

### Database Schema

**Violations Table**:
- violation_id (Primary Key)
- violation_type
- camera_id
- timestamp
- vehicle_bbox
- confidence_score
- snapshot_path
- explanation_path
- processed_status

**Performance Metrics Table**:
- metric_id (Primary Key)
- metric_type (accuracy, fairness, drift)
- metric_value
- evaluation_period
- timestamp
- additional_metadata (JSON)

**Adversarial Tests Table**:
- test_id (Primary Key)
- attack_type
- test_parameters (JSON)
- robustness_metrics (JSON)
- test_timestamp
- model_version

## Error Handling

### Error Categories and Strategies

1. **Video Processing Errors**:
   - Connection failures: Implement retry logic with exponential backoff
   - Corrupted frames: Skip and log, continue with next frame
   - Format incompatibility: Provide format conversion utilities

2. **Model Inference Errors**:
   - Model loading failures: Fallback to backup model or alert admin
   - Out of memory: Implement batch size reduction and memory cleanup
   - Inference timeouts: Set reasonable timeouts and queue management

3. **Violation Detection Errors**:
   - False positives: Implement confidence thresholding and human review queue
   - Configuration errors: Validate configuration on startup and changes
   - Rule conflicts: Provide rule validation and conflict resolution

4. **Storage and Database Errors**:
   - Database connection issues: Implement connection pooling and retry logic
   - Storage full: Implement automatic cleanup and archival policies
   - Data corruption: Regular backups and integrity checks

### Error Recovery Mechanisms

```python
class ErrorHandler:
    def handle_video_error(self, error: VideoError) -> RecoveryAction
    def handle_model_error(self, error: ModelError) -> RecoveryAction
    def handle_storage_error(self, error: StorageError) -> RecoveryAction
    def log_error(self, error: Exception, context: Dict) -> None
    def notify_admin(self, error: CriticalError) -> None
```

## Testing Strategy

### Unit Testing

1. **Component Testing**:
   - Test each service independently with mock dependencies
   - Validate data transformations and business logic
   - Test error handling and edge cases

2. **Model Testing**:
   - Test detection accuracy on known datasets
   - Validate explanation generation consistency
   - Test adversarial robustness metrics

### Integration Testing

1. **End-to-End Pipeline Testing**:
   - Test complete video processing pipeline
   - Validate data flow between components
   - Test real-time processing performance

2. **API Testing**:
   - Test all REST API endpoints
   - Validate request/response formats
   - Test authentication and authorization

### Performance Testing

1. **Load Testing**:
   - Test system under high video throughput
   - Measure processing latency and memory usage
   - Test concurrent user access to dashboard

2. **Adversarial Testing**:
   - Systematic evaluation against known attack types
   - Performance benchmarking under adversarial conditions
   - Robustness validation across different scenarios

### Security Testing

1. **Input Validation**:
   - Test against malformed video inputs
   - Validate configuration parameter bounds
   - Test SQL injection and XSS prevention

2. **Access Control**:
   - Test user authentication and authorization
   - Validate API security measures
   - Test data privacy and encryption

## Deployment Architecture

### Production Environment

```mermaid
graph TB
    A[Load Balancer] --> B[API Gateway]
    B --> C[Video Processing Cluster]
    B --> D[Detection Service Cluster]
    B --> E[Dashboard Service]
    
    C --> F[Message Queue]
    F --> D
    D --> G[Database Cluster]
    D --> H[Object Storage]
    
    I[Monitoring Service] --> C
    I --> D
    I --> G
    
    J[Configuration Service] --> C
    J --> D
    J --> E
```

### Scalability Considerations

1. **Horizontal Scaling**:
   - Containerized services using Docker/Kubernetes
   - Auto-scaling based on CPU/memory usage
   - Load balancing across multiple instances

2. **Data Partitioning**:
   - Partition violations by camera_id and timestamp
   - Separate read replicas for dashboard queries
   - Archive old data to reduce active dataset size

3. **Caching Strategy**:
   - Cache frequently accessed violation snapshots
   - Cache model predictions for duplicate frames
   - Cache dashboard query results

### Monitoring and Observability

1. **Metrics Collection**:
   - Processing latency and throughput metrics
   - Model accuracy and drift detection
   - System resource utilization

2. **Logging Strategy**:
   - Structured logging with correlation IDs
   - Centralized log aggregation
   - Alert thresholds for critical errors

3. **Health Checks**:
   - Service health endpoints
   - Database connectivity checks
   - Model inference validation