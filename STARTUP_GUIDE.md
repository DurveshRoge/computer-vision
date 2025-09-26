# 🚀 Traffic Violation Detection System - Startup Guide

This guide provides step-by-step instructions to get the complete traffic violation detection system running.

## 📋 Prerequisites

### System Requirements
- **Python**: 3.8 or higher
- **Node.js**: 16 or higher (for frontend)
- **RAM**: Minimum 4GB, Recommended 8GB+
- **Storage**: 10GB+ free space
- **GPU**: CUDA-capable GPU recommended (optional)

### Software Dependencies
- **Docker & Docker Compose** (recommended for full deployment)
- **Git** (for cloning repository)

---

## 🎯 Option 1: Complete Docker Deployment (Recommended)

### Step 1: Clone and Setup
```bash
git clone <repository-url>
cd traffic-violation-detector
```

### Step 2: Environment Configuration
```bash
# Copy environment template
cp .env.example .env

# Edit configuration (optional)
nano .env
```

### Step 3: Start Complete System
```bash
# Build and start all services
docker-compose up -d

# Check service status
docker-compose ps

# View logs (optional)
docker-compose logs -f app
```

### Step 4: Access the System
- **🌐 Web Dashboard**: http://localhost
- **📚 API Documentation**: http://localhost/api/docs
- **📊 Monitoring (Grafana)**: http://localhost:3001 (admin/admin)
- **🔍 Metrics (Prometheus)**: http://localhost:9090

### Step 5: Test the System
```bash
# Upload a video through the web interface at http://localhost
# Or use the API directly:
curl -X POST "http://localhost/api/process-video" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@your_video.mp4" \
     -F "camera_id=demo_camera"
```

---

## 🔧 Option 2: Manual Backend + Frontend Setup

### Step 1: Backend Setup

#### Install Python Dependencies
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

#### Initialize Database
```bash
# The database will be created automatically on first run
# For PostgreSQL, ensure your DATABASE_URL is configured in .env
```

#### Start Backend Server
```bash
# Development mode with auto-reload
python -m uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

# Production mode
python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --workers 4
```

**Backend will be available at**: http://localhost:8000
**API Documentation**: http://localhost:8000/docs

### Step 2: Frontend Setup

#### Install Node.js Dependencies
```bash
cd frontend
npm install
```

#### Start Development Server
```bash
# Development mode with hot reload
npm run dev

# Build for production
npm run build
npm run preview
```

**Frontend will be available at**: http://localhost:3000

### Step 3: Verify Connection
- Open http://localhost:3000
- Check that the dashboard loads and shows system statistics
- Verify API connection in browser developer tools

---

## 🎮 Option 3: Demo Mode (No External Dependencies)

### Quick Demo
```bash
# Run complete system demonstration
python complete_demo.py
```

### Process Video Files
```bash
# Basic video processing
python main.py --video sample_traffic.mp4

# With output video
python main.py --video input.mp4 --output processed.mp4 --confidence 0.7
```

### Run Individual Components
```bash
# Simple demo of core features
python demo.py

# Run specific tests
python run_tests.py test_yolo_detector
```

---

## 🔍 Verification & Testing

### 1. Health Check
```bash
# Check API health
curl http://localhost:8000/health

# Check system statistics
curl http://localhost:8000/stats
```

### 2. Run Test Suite
```bash
# All unit tests
python run_tests.py

# Integration tests
python tests/test_integration.py

# Performance tests
python -m pytest tests/ -v --tb=short
```

### 3. Upload Test Video
1. Go to http://localhost:3000
2. Navigate to "Process Video" section
3. Upload a traffic video file
4. Monitor processing progress
5. View results in "Violations" section

---

## 🛠️ Configuration Options

### Backend Configuration (.env)
```bash
# Database
DATABASE_URL=sqlite:///./traffic_violations.db

# Model settings
YOLO_MODEL_PATH=yolov8n.pt
CONFIDENCE_THRESHOLD=0.5

# API settings
API_HOST=0.0.0.0
API_PORT=8000
SECRET_KEY=your-secret-key-here

# Features
SHAP_ENABLED=true
LIME_ENABLED=true
RED_LIGHT_VIOLATION_ENABLED=true
WRONG_WAY_VIOLATION_ENABLED=true
```

### Frontend Configuration (frontend/.env)
```bash
VITE_API_BASE_URL=http://localhost:8000
VITE_APP_TITLE=Traffic Violation Detection
```

---

## 🚨 Troubleshooting

### Common Issues

#### 1. "ModuleNotFoundError" for Python packages
```bash
# Ensure virtual environment is activated
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Reinstall dependencies
pip install -r requirements.txt
```

#### 2. "DeepSORT not available" warning
```bash
# Install DeepSORT (optional for basic functionality)
pip install deep-sort-realtime
```

#### 3. Frontend won't connect to backend
- Ensure backend is running on port 8000
- Check CORS configuration in `src/api/main.py`
- Verify API_BASE_URL in frontend configuration

#### 4. Docker issues
```bash
# Rebuild containers
docker-compose down
docker-compose build --no-cache
docker-compose up -d

# Check container logs
docker-compose logs app
```

#### 5. Database connection errors
```bash
# For SQLite (default), ensure write permissions
chmod 755 .
chmod 644 traffic_violations.db

# For PostgreSQL, check connection string in .env
```

### Performance Issues

#### 1. Slow processing
- Enable GPU acceleration (install CUDA)
- Reduce video resolution in settings
- Lower confidence threshold
- Disable tracking if not needed

#### 2. High memory usage
- Reduce batch sizes
- Enable frame caching limits
- Monitor with `docker stats` or system monitor

---

## 📊 System Monitoring

### Real-time Monitoring
- **Dashboard**: http://localhost:3000
- **API Metrics**: http://localhost:8000/stats
- **Health Status**: http://localhost:8000/health

### Advanced Monitoring (Docker deployment)
- **Grafana**: http://localhost:3001 (admin/admin)
- **Prometheus**: http://localhost:9090
- **Container Stats**: `docker-compose stats`

### Log Monitoring
```bash
# View application logs
docker-compose logs -f app

# View all service logs
docker-compose logs -f

# View specific service logs
docker-compose logs -f db
```

---

## 🎯 Next Steps After Startup

### 1. Configure Your Environment
- Set up lane masks for your camera views
- Configure traffic rules for your jurisdiction
- Adjust detection thresholds for your use case

### 2. Upload Test Data
- Use the web interface to upload traffic videos
- Monitor processing progress in real-time
- Review detected violations and explanations

### 3. Run Security Tests
- Navigate to "Adversarial Testing" in the dashboard
- Run robustness evaluations against different attack types
- Review security reports and recommendations

### 4. Generate Reports
- Go to "Reports" section in the dashboard
- Generate comprehensive audit reports
- Download PDF/HTML reports for analysis

---

## 🆘 Support

### Getting Help
1. **Check Logs**: Always check application logs first
2. **Review Documentation**: README.md, DEPLOYMENT.md
3. **Run Tests**: Verify system functionality with test suite
4. **Check Issues**: Review common troubleshooting steps

### Debug Mode
```bash
# Enable debug logging
export LOG_LEVEL=DEBUG

# Run with verbose output
python complete_demo.py --verbose

# Check system health
python -c "from src.api.main import app; print('System OK')"
```

---

## 🎉 Success Indicators

### ✅ System is Working When:
- Dashboard loads at http://localhost:3000
- API docs accessible at http://localhost:8000/docs
- Health check returns "healthy" status
- Video processing completes without errors
- Violations are detected and stored
- Reports generate successfully

### 🎯 Ready for Demo When:
- All services show "healthy" status
- Sample video processes successfully
- Dashboard displays real-time data
- Adversarial tests complete
- Audit reports generate with charts

**Your traffic violation detection system is now ready for use! 🚀**