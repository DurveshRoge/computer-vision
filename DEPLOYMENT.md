# Traffic Violation Detection System - Deployment Guide

This guide covers deployment options for the Traffic Violation Detection System in various environments.

## Quick Start with Docker

### Prerequisites
- Docker and Docker Compose installed
- At least 4GB RAM available
- 10GB free disk space

### 1. Clone and Setup
```bash
git clone <repository-url>
cd traffic-violation-detector
```

### 2. Environment Configuration
```bash
# Copy environment template
cp .env.example .env

# Edit configuration as needed
nano .env
```

### 3. Start the System
```bash
# Build and start all services
docker-compose up -d

# Check service status
docker-compose ps

# View logs
docker-compose logs -f app
```

### 4. Access the System
- **Web Dashboard**: http://localhost
- **API Documentation**: http://localhost/api/docs
- **Grafana Monitoring**: http://localhost:3001 (admin/admin)
- **Prometheus Metrics**: http://localhost:9090

## Production Deployment

### Environment Variables

Create a `.env` file with production settings:

```bash
# Database
DATABASE_URL=postgresql://user:password@db:5432/traffic_violations

# Security
SECRET_KEY=your-super-secret-key-here
API_HOST=0.0.0.0
API_PORT=8000

# Model Configuration
YOLO_MODEL_PATH=/app/models/yolov8n.pt
CONFIDENCE_THRESHOLD=0.7

# Storage
SNAPSHOTS_DIR=/app/data/snapshots
EXPLANATIONS_DIR=/app/data/explanations
REPORTS_DIR=/app/data/reports

# Features
SHAP_ENABLED=true
LIME_ENABLED=true
RED_LIGHT_VIOLATION_ENABLED=true
WRONG_WAY_VIOLATION_ENABLED=true
```

### SSL/HTTPS Configuration

For production, configure SSL in nginx:

```nginx
server {
    listen 443 ssl http2;
    server_name your-domain.com;
    
    ssl_certificate /etc/ssl/certs/your-cert.pem;
    ssl_certificate_key /etc/ssl/private/your-key.pem;
    
    # ... rest of configuration
}
```

### Database Backup

Set up automated backups:

```bash
# Create backup script
cat > backup.sh << 'EOF'
#!/bin/bash
DATE=$(date +%Y%m%d_%H%M%S)
docker-compose exec -T db pg_dump -U postgres traffic_violations > backup_$DATE.sql
# Upload to cloud storage or remote location
EOF

chmod +x backup.sh

# Add to crontab for daily backups
echo "0 2 * * * /path/to/backup.sh" | crontab -
```

## Kubernetes Deployment

### 1. Create Namespace
```yaml
apiVersion: v1
kind: Namespace
metadata:
  name: traffic-detection
```

### 2. ConfigMap
```yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: app-config
  namespace: traffic-detection
data:
  DATABASE_URL: "postgresql://postgres:password@postgres:5432/traffic_violations"
  CONFIDENCE_THRESHOLD: "0.7"
  # ... other config
```

### 3. Deployment
```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: traffic-detection-app
  namespace: traffic-detection
spec:
  replicas: 3
  selector:
    matchLabels:
      app: traffic-detection
  template:
    metadata:
      labels:
        app: traffic-detection
    spec:
      containers:
      - name: app
        image: traffic-detection:latest
        ports:
        - containerPort: 8000
        envFrom:
        - configMapRef:
            name: app-config
        resources:
          requests:
            memory: "1Gi"
            cpu: "500m"
          limits:
            memory: "2Gi"
            cpu: "1000m"
```

### 4. Service and Ingress
```yaml
apiVersion: v1
kind: Service
metadata:
  name: traffic-detection-service
  namespace: traffic-detection
spec:
  selector:
    app: traffic-detection
  ports:
  - port: 80
    targetPort: 8000
---
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: traffic-detection-ingress
  namespace: traffic-detection
spec:
  rules:
  - host: traffic-detection.your-domain.com
    http:
      paths:
      - path: /
        pathType: Prefix
        backend:
          service:
            name: traffic-detection-service
            port:
              number: 80
```

## Cloud Deployment

### AWS ECS

1. **Create ECR Repository**
```bash
aws ecr create-repository --repository-name traffic-detection
```

2. **Build and Push Image**
```bash
# Build image
docker build -t traffic-detection .

# Tag and push
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin <account>.dkr.ecr.us-east-1.amazonaws.com
docker tag traffic-detection:latest <account>.dkr.ecr.us-east-1.amazonaws.com/traffic-detection:latest
docker push <account>.dkr.ecr.us-east-1.amazonaws.com/traffic-detection:latest
```

3. **Create ECS Task Definition**
```json
{
  "family": "traffic-detection",
  "networkMode": "awsvpc",
  "requiresCompatibilities": ["FARGATE"],
  "cpu": "1024",
  "memory": "2048",
  "executionRoleArn": "arn:aws:iam::<account>:role/ecsTaskExecutionRole",
  "containerDefinitions": [
    {
      "name": "traffic-detection",
      "image": "<account>.dkr.ecr.us-east-1.amazonaws.com/traffic-detection:latest",
      "portMappings": [
        {
          "containerPort": 8000,
          "protocol": "tcp"
        }
      ],
      "environment": [
        {
          "name": "DATABASE_URL",
          "value": "postgresql://user:pass@rds-endpoint:5432/traffic_violations"
        }
      ],
      "logConfiguration": {
        "logDriver": "awslogs",
        "options": {
          "awslogs-group": "/ecs/traffic-detection",
          "awslogs-region": "us-east-1",
          "awslogs-stream-prefix": "ecs"
        }
      }
    }
  ]
}
```

### Google Cloud Run

```bash
# Build and deploy
gcloud builds submit --tag gcr.io/PROJECT-ID/traffic-detection
gcloud run deploy --image gcr.io/PROJECT-ID/traffic-detection --platform managed
```

## Monitoring and Logging

### Prometheus Metrics

The system exposes metrics at `/metrics`:
- Request count and duration
- Detection accuracy metrics
- System resource usage
- Violation detection rates

### Grafana Dashboards

Import the provided dashboard configuration:
```bash
# Copy dashboard config
cp deployment/grafana/dashboards/* /var/lib/grafana/dashboards/
```

### Log Aggregation

For centralized logging, configure log shipping:

```yaml
# docker-compose.override.yml
version: '3.8'
services:
  app:
    logging:
      driver: "fluentd"
      options:
        fluentd-address: "fluentd:24224"
        tag: "traffic-detection.app"
```

## Performance Tuning

### Database Optimization

```sql
-- Create additional indexes for performance
CREATE INDEX CONCURRENTLY idx_violations_composite ON violations(camera_id, timestamp, violation_type);
CREATE INDEX CONCURRENTLY idx_metrics_composite ON performance_metrics(metric_type, timestamp);

-- Analyze tables
ANALYZE violations;
ANALYZE performance_metrics;
```

### Application Tuning

```python
# config/production.py
import multiprocessing

# Gunicorn configuration
bind = "0.0.0.0:8000"
workers = multiprocessing.cpu_count() * 2 + 1
worker_class = "uvicorn.workers.UvicornWorker"
worker_connections = 1000
max_requests = 1000
max_requests_jitter = 100
timeout = 120
keepalive = 5
```

### Resource Requirements

**Minimum Requirements:**
- CPU: 2 cores
- RAM: 4GB
- Storage: 20GB
- Network: 100Mbps

**Recommended for Production:**
- CPU: 4+ cores
- RAM: 8GB+
- Storage: 100GB+ SSD
- Network: 1Gbps

## Security Considerations

### Network Security
- Use HTTPS/TLS for all communications
- Implement rate limiting
- Configure firewall rules
- Use VPN for admin access

### Application Security
- Regular security updates
- Input validation and sanitization
- SQL injection prevention
- XSS protection headers

### Data Protection
- Encrypt sensitive data at rest
- Secure API keys and secrets
- Regular security audits
- GDPR/privacy compliance

## Troubleshooting

### Common Issues

1. **High Memory Usage**
   - Reduce batch sizes
   - Implement frame caching limits
   - Monitor for memory leaks

2. **Slow Detection Performance**
   - Check GPU availability
   - Optimize model parameters
   - Scale horizontally

3. **Database Connection Issues**
   - Check connection pool settings
   - Verify network connectivity
   - Monitor database performance

### Debug Mode

Enable debug logging:
```bash
export LOG_LEVEL=DEBUG
docker-compose up
```

### Health Checks

Monitor system health:
```bash
# Check API health
curl http://localhost/api/health

# Check database
docker-compose exec db pg_isready

# Check logs
docker-compose logs --tail=100 app
```

## Maintenance

### Regular Tasks
- Database cleanup and optimization
- Log rotation and archival
- Security updates
- Performance monitoring
- Backup verification

### Scaling
- Horizontal scaling with load balancers
- Database read replicas
- CDN for static assets
- Caching layers (Redis)

For additional support and advanced configuration options, refer to the main documentation or contact the development team.