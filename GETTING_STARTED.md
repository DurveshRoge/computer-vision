# 🚀 Getting Started Guide

**Complete setup instructions for the Traffic Violation Detection System**

This guide will help you get the system running in different environments, from quick demos to full production deployment.

---

## 📋 Prerequisites

### System Requirements
- **OS**: Linux, macOS, or Windows 10+
- **Python**: 3.8 or higher
- **Node.js**: 16+ (for frontend)
- **RAM**: 4GB minimum, 8GB+ recommended
- **Storage**: 10GB free space
- **GPU**: Optional but recommended (CUDA-capable)

### Required Software
```bash
# Check Python version
python --version  # Should be 3.8+

# Check Node.js version (for frontend)
node --version    # Should be 16+
npm --version

# Check Git
git --version
```

---

## 🎯 Quick Start Options

### Option 1: Instant Demo (No Setup)
**Perfect for: Quick demonstration, testing features**

```bash
# Clone the repository
git clone <repository-url>
cd traffic-violation-detector

# Install minimal dependencies
pip install opencv-python numpy matplotlib

# Run the complete demo
python complete_demo.py
```

**What this does:**
- Runs synthetic traffic scene generation
- Demonstrates all system components
- Shows violation detection, adversarial testing, and reporting
- No external video files needed
- Takes ~2 minutes to complete

### Option 2: Docker Deployment (Recommended)
**Perfect for: Full system testing, production-like environment**

```bash
# Clone repository
git clone <repository-url>
cd traffic-violation-detector

# Start complete system
docker-compose up -d

# Wait for services to start (30-60 seconds)
docker-compose ps

# Access the system:
# - Dashboard: http://localhost
# - API Docs: http://localhost/api/docs
# - Grafana: http://localhost:3001 (admin/admin)
```

**What this includes:**
- Complete backend API (FastAPI)
- React frontend dashboard
- PostgreSQL database
- Redis for caching
- Nginx reverse proxy
- Prometheus + Grafana monitoring

### Option 3: Development Setup
**Perfect for: Development, customization, hackathon judging**

See the detailed development setup below.

---

## 🛠️ Development Setup

### Step 1: Clone and Setup Environment

```bash
# Clone repository
git clone <repository-url>
cd traffic-violation-detector

# Create Python virtual environment
python -m venv venv

# Activate virtual environment
# On Linux/Mac:
source venv/bin/activate
# On Windows:
venv\Scripts\activate

# Upgrade pip
pip install --upgrade pip
```

### Step 2: Install Backend Dependencies

```bash
# Install core dependencies
pip install -r requirements.txt

# Install optional dependencies for full functionality
pip install adversarial-robustness-toolbox  # Adversarial testing
pip install deep-sort-realtime              # Vehicle tracking
pip install reportlab                       # PDF reports
pip install shap lime                       # Explainability

# Verify installation
python -c "import torch, cv2, fastapi; print('Backend dependencies OK')"
```

### Step 3: Setup Frontend

```bash
# Navigate to frontend directory
cd frontend

# Install Node.js dependencies
npm install

# Verify installation
npm run build
echo "Frontend dependencies OK"

# Return to root directory
cd ..
```

### Step 4: Configure Environment

```bash
# Copy environment template
cp .env.example .env

# Edit configuration (optional)
nano .env
```

**Key configuration options:**
```bash
# Model settings
CONFIDENCE_THRESHOLD=0.5
YOLO_MODEL_PATH=yolov8n.pt

# Processing settings
TARGET_FPS=15
FRAME_WIDTH=1280
FRAME_HEIGHT=720

# Feature toggles
SHAP_ENABLED=true
LIME_ENABLED=true
RED_LIGHT_VIOLATION_ENABLED=true
WRONG_WAY_VIOLATION_ENABLED=true
```

### Step 5: Initialize Database

```bash
# The database will be automatically created on first run
# For manual initialization:
python -c "from src.services.database import DatabaseManager; DatabaseManager()"
```

---

## 🎮 Running the System

### Backend API Server

```bash
# Start FastAPI development server
python -m uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

# Or use the production server
gunicorn src.api.main:app -w 4 -k uvicorn.workers.UvicornWorker

# Verify API is running
curl http://localhost:8000/health
```

**API will be available at:**
- **API Base**: http://localhost:8000
- **Documentation**: http://localhost:8000/docs
- **OpenAPI Schema**: http://localhost:8000/openapi.json

### Frontend Dashboard

```bash
# In a new terminal, navigate to frontend
cd frontend

# Start development server
npm run dev

# Or build for production
npm run build
npm run preview
```

**Dashboard will be available at:**
- **Development**: http://localhost:3000
- **Production**: http://localhost:4173

### Video Processing

```bash
# Process a video file
python main.py --video path/to/your/video.mp4

# Save output with visualizations
python main.py --video input.mp4 --output processed.mp4

# Adjust detection sensitivity
python main.py --video input.mp4 --confidence 0.7

# Run without display (for servers)
python main.py --video input.mp4 --no-display
```

---

## 🧪 Testing the Installation

### 1. Run System Tests

```bash
# Run all tests
python run_tests.py

# Run specific test categories
python -m pytest tests/test_yolo_detector.py -v
python -m pytest tests/test_integration.py -v

# Run with coverage
python -m pytest tests/ --cov=src --cov-report=html
```

### 2. Test Individual Components

```bash
# Test detection pipeline
python -c "from src.services.detection_pipeline import DetectionTrackingPipeline; print('Detection OK')"

# Test database connection
python -c "from src.services.database import DatabaseManager; DatabaseManager(); print('Database OK')"

# Test adversarial testing
python -c "from src.services.adversarial_testing import AdversarialTester; print('Adversarial OK')"
```

### 3. Test API Endpoints

```bash
# Test health endpoint
curl http://localhost:8000/health

# Test system stats
curl http://localhost:8000/stats

# Test configuration
curl http://localhost:8000/config
```

---

## 🎯 Demo Scenarios

### Scenario 1: Complete System Demo
```bash
# Run comprehensive demo
python complete_demo.py

# This demonstrates:
# - Synthetic traffic scene generation
# - Vehicle detection and tracking
# - Violation detection (red light, wrong-way)
# - Adversarial testing (7 attack types)
# - Explainability (SHAP/LIME)
# - Audit report generation
# - Performance metrics collection
```

### Scenario 2: Real Video Processing
```bash
# Process real traffic video
python main.py --video sample_traffic.mp4 --output results.mp4

# This shows:
# - Real-time vehicle detection
# - Traffic violation detection
# - Snapshot capture with metadata
# - Database storage of violations
```

### Scenario 3: Web Dashboard Demo
```bash
# Start both backend and frontend
python -m uvicorn src.api.main:app --reload &
cd frontend && npm run dev &

# Access http://localhost:3000 to see:
# - Real-time violation monitoring
# - Interactive configuration panels
# - Audit report viewer
# - Adversarial testing interface
```

### Scenario 4: Adversarial Robustness Testing
```bash
# Run adversarial evaluation
python -c "
from src.services.adversarial_testing import AdversarialTester
tester = AdversarialTester()
results = tester.run_comprehensive_evaluation()
print(f'Robustness score: {results.overall_robustness_score:.2f}')
"
```

---

## 🔧 Troubleshooting

### Common Installation Issues

#### 1. Python Dependencies
```bash
# If torch installation fails
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# If OpenCV issues
pip uninstall opencv-python opencv-python-headless
pip install opencv-python

# If CUDA issues
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

#### 2. Node.js Dependencies
```bash
# Clear npm cache
npm cache clean --force

# Delete node_modules and reinstall
rm -rf frontend/node_modules
cd frontend && npm install
```

#### 3. Permission Issues (Linux/Mac)
```bash
# Fix file permissions
chmod +x scripts/*.sh
sudo chown -R $USER:$USER ./data
```

### Runtime Issues

#### 1. Port Conflicts
```bash
# Check what's using port 8000
lsof -i :8000

# Use different port
python -m uvicorn src.api.main:app --port 8001
```

#### 2. Memory Issues
```bash
# Reduce model size
export YOLO_MODEL=yolov8n.pt  # Use nano model

# Limit processing
export MAX_CONCURRENT_VIDEOS=1
```

#### 3. GPU Issues
```bash
# Check CUDA availability
python -c "import torch; print(torch.cuda.is_available())"

# Force CPU mode
export CUDA_VISIBLE_DEVICES=""
```

---

## 📊 Performance Optimization

### GPU Acceleration
```bash
# Install CUDA version of PyTorch
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Verify GPU usage
nvidia-smi
```

### Memory Optimization
```bash
# Reduce frame resolution
export FRAME_WIDTH=640
export FRAME_HEIGHT=480

# Limit batch size
export BATCH_SIZE=1
```

### Processing Speed
```bash
# Skip frames for faster processing
export FRAME_SKIP=2

# Use smaller model
export YOLO_MODEL=yolov8n.pt
```

---

## 🆘 Getting Help

### Documentation
- **[Features Guide](FEATURES.md)** - Detailed feature documentation
- **[Deployment Guide](DEPLOYMENT.md)** - Production deployment
- **[Resources Guide](RESOURCES.md)** - All dependencies and tools

### Debugging
```bash
# Enable debug logging
export LOG_LEVEL=DEBUG
python complete_demo.py

# Check system health
curl http://localhost:8000/health

# View detailed logs
tail -f logs/system.log
```

### Support
- Check existing issues in the repository
- Review the troubleshooting section above
- Open a new issue with:
  - System information (OS, Python version)
  - Error messages and logs
  - Steps to reproduce the problem

---

## 🎉 Success Indicators

You'll know the system is working correctly when:

✅ **Demo runs successfully**: `python complete_demo.py` completes without errors  
✅ **API responds**: `curl http://localhost:8000/health` returns `{"status": "healthy"}`  
✅ **Frontend loads**: Dashboard accessible at http://localhost:3000  
✅ **Tests pass**: `python run_tests.py` shows 95%+ success rate  
✅ **Video processing works**: Can process sample videos without errors  

**Ready to explore the system? Check out [FEATURES.md](FEATURES.md) for detailed feature documentation!**