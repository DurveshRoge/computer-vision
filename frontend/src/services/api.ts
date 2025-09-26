import axios from 'axios';

// Create axios instance with base configuration
export const apiClient = axios.create({
  baseURL: '/api',
  timeout: 10000,
  headers: {
    'Content-Type': 'application/json',
  },
});

// Request interceptor
apiClient.interceptors.request.use(
  (config) => {
    // Add auth token if available
    const token = localStorage.getItem('authToken');
    if (token) {
      config.headers.Authorization = `Bearer ${token}`;
    }
    return config;
  },
  (error) => {
    return Promise.reject(error);
  }
);

// Response interceptor
apiClient.interceptors.response.use(
  (response) => {
    return response;
  },
  (error) => {
    if (error.response?.status === 401) {
      // Handle unauthorized access
      localStorage.removeItem('authToken');
      window.location.href = '/login';
    }
    return Promise.reject(error);
  }
);

// API service functions
export const api = {
  // System stats
  getSystemStats: () => apiClient.get('/stats'),
  
  // Violations
  getViolations: (params?: any) => apiClient.get('/violations', { params }),
  getViolation: (id: string) => apiClient.get(`/violations/${id}`),
  getViolationSnapshot: (id: string) => apiClient.get(`/violations/${id}/snapshot`, { responseType: 'blob' }),
  generateExplanation: (id: string, method: string) => apiClient.post(`/violations/${id}/explanation`, { method }),
  
  // Video processing
  processVideo: (file: File, cameraId: string) => {
    const formData = new FormData();
    formData.append('file', file);
    formData.append('camera_id', cameraId);
    return apiClient.post('/process-video', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
    });
  },
  
  // Jobs
  getJobStatus: (jobId: string) => apiClient.get(`/jobs/${jobId}`),
  getAllJobs: () => apiClient.get('/jobs'),
  
  // Adversarial testing
  runAdversarialTest: (attackType: string, numSamples: number) => 
    apiClient.post('/adversarial-test', { attack_type: attackType, num_samples: numSamples }),
  getAdversarialTests: () => apiClient.get('/adversarial-tests'),
  
  // Configuration
  getConfiguration: () => apiClient.get('/config'),
  updateDetectionConfig: (confidenceThreshold: number) => 
    apiClient.post('/config/detection', { confidence_threshold: confidenceThreshold }),
  
  // Health check
  healthCheck: () => apiClient.get('/health'),
};