import React, { useState, useEffect } from 'react';
import {
  Box,
  Card,
  CardContent,
  Typography,
  Grid,
  Button,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  Paper,
  Chip,
  Dialog,
  DialogTitle,
  DialogContent,
  DialogActions,
  CircularProgress,
  Alert,
  FormControl,
  InputLabel,
  Select,
  MenuItem,
  TextField,
} from '@mui/material';
import {
  GetApp as DownloadIcon,
  Assessment as ReportIcon,
  Visibility as ViewIcon,
  Refresh as RefreshIcon,
} from '@mui/icons-material';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  BarChart,
  Bar,
} from 'recharts';
import { format, subDays } from 'date-fns';

import { api } from '../services/api';

interface ReportData {
  id: string;
  name: string;
  type: string;
  generated_at: string;
  status: string;
  file_path?: string;
}

interface PerformanceMetric {
  timestamp: string;
  precision: number;
  recall: number;
  f1_score: number;
  accuracy: number;
}

const Reports: React.FC = () => {
  const [reports, setReports] = useState<ReportData[]>([]);
  const [performanceData, setPerformanceData] = useState<PerformanceMetric[]>([]);
  const [loading, setLoading] = useState(true);
  const [generating, setGenerating] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [reportDialogOpen, setReportDialogOpen] = useState(false);
  const [selectedReport, setSelectedReport] = useState<ReportData | null>(null);
  
  // Report generation parameters
  const [reportType, setReportType] = useState('comprehensive');
  const [reportPeriod, setReportPeriod] = useState('weekly');
  const [includeCharts, setIncludeCharts] = useState(true);

  useEffect(() => {
    fetchReports();
    fetchPerformanceData();
  }, []);

  const fetchReports = async () => {
    try {
      // Mock data for demonstration
      const mockReports: ReportData[] = [
        {
          id: '1',
          name: 'Weekly Performance Report',
          type: 'performance',
          generated_at: new Date().toISOString(),
          status: 'completed',
          file_path: '/reports/weekly_performance.pdf',
        },
        {
          id: '2',
          name: 'Fairness Analysis Report',
          type: 'fairness',
          generated_at: subDays(new Date(), 1).toISOString(),
          status: 'completed',
          file_path: '/reports/fairness_analysis.pdf',
        },
        {
          id: '3',
          name: 'Adversarial Robustness Report',
          type: 'adversarial',
          generated_at: subDays(new Date(), 2).toISOString(),
          status: 'completed',
          file_path: '/reports/adversarial_robustness.pdf',
        },
      ];
      
      setReports(mockReports);
      setError(null);
    } catch (err) {
      setError('Failed to fetch reports');
      console.error('Error fetching reports:', err);
    } finally {
      setLoading(false);
    }
  };

  const fetchPerformanceData = async () => {
    try {
      // Mock performance data
      const mockData: PerformanceMetric[] = [];
      for (let i = 30; i >= 0; i--) {
        const date = subDays(new Date(), i);
        mockData.push({
          timestamp: format(date, 'MMM dd'),
          precision: 0.85 + Math.random() * 0.1,
          recall: 0.82 + Math.random() * 0.1,
          f1_score: 0.83 + Math.random() * 0.1,
          accuracy: 0.87 + Math.random() * 0.08,
        });
      }
      setPerformanceData(mockData);
    } catch (err) {
      console.error('Error fetching performance data:', err);
    }
  };

  const handleGenerateReport = async () => {
    try {
      setGenerating(true);
      
      // Mock report generation
      await new Promise(resolve => setTimeout(resolve, 3000));
      
      const newReport: ReportData = {
        id: Date.now().toString(),
        name: `${reportType.charAt(0).toUpperCase() + reportType.slice(1)} Report`,
        type: reportType,
        generated_at: new Date().toISOString(),
        status: 'completed',
        file_path: `/reports/${reportType}_${Date.now()}.pdf`,
      };
      
      setReports(prev => [newReport, ...prev]);
      setError(null);
    } catch (err) {
      setError('Failed to generate report');
      console.error('Error generating report:', err);
    } finally {
      setGenerating(false);
    }
  };

  const handleViewReport = (report: ReportData) => {
    setSelectedReport(report);
    setReportDialogOpen(true);
  };

  const handleDownloadReport = (report: ReportData) => {
    // Mock download
    const link = document.createElement('a');
    link.href = '#';
    link.download = `${report.name}.pdf`;
    link.click();
  };

  const getStatusColor = (status: string) => {
    switch (status) {
      case 'completed':
        return 'success';
      case 'generating':
        return 'warning';
      case 'failed':
        return 'error';
      default:
        return 'default';
    }
  };

  const getTypeColor = (type: string) => {
    switch (type) {
      case 'performance':
        return 'primary';
      case 'fairness':
        return 'secondary';
      case 'adversarial':
        return 'warning';
      case 'comprehensive':
        return 'info';
      default:
        return 'default';
    }
  };

  if (loading) {
    return (
      <Box display="flex" justifyContent="center" alignItems="center" minHeight="400px">
        <CircularProgress />
      </Box>
    );
  }

  return (
    <Box>
      <Box display="flex" justifyContent="space-between" alignItems="center" mb={3}>
        <Typography variant="h4">
          Reports & Analytics
        </Typography>
        <Button
          startIcon={<RefreshIcon />}
          onClick={fetchReports}
          disabled={loading}
        >
          Refresh
        </Button>
      </Box>

      {error && (
        <Alert severity="error" sx={{ mb: 2 }}>
          {error}
        </Alert>
      )}

      <Grid container spacing={3}>
        {/* Performance Charts */}
        <Grid item xs={12}>
          <Card>
            <CardContent>
              <Typography variant="h6" gutterBottom>
                Performance Metrics Trend (Last 30 Days)
              </Typography>
              <ResponsiveContainer width="100%" height={300}>
                <LineChart data={performanceData}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="timestamp" />
                  <YAxis domain={[0.7, 1.0]} />
                  <Tooltip formatter={(value: number) => value.toFixed(3)} />
                  <Legend />
                  <Line type="monotone" dataKey="precision" stroke="#8884d8" strokeWidth={2} />
                  <Line type="monotone" dataKey="recall" stroke="#82ca9d" strokeWidth={2} />
                  <Line type="monotone" dataKey="f1_score" stroke="#ffc658" strokeWidth={2} />
                  <Line type="monotone" dataKey="accuracy" stroke="#ff7300" strokeWidth={2} />
                </LineChart>
              </ResponsiveContainer>
            </CardContent>
          </Card>
        </Grid>

        {/* Report Generation */}
        <Grid item xs={12} md={4}>
          <Card>
            <CardContent>
              <Typography variant="h6" gutterBottom>
                Generate New Report
              </Typography>
              <FormControl fullWidth margin="normal">
                <InputLabel>Report Type</InputLabel>
                <Select
                  value={reportType}
                  label="Report Type"
                  onChange={(e) => setReportType(e.target.value)}
                >
                  <MenuItem value="comprehensive">Comprehensive</MenuItem>
                  <MenuItem value="performance">Performance</MenuItem>
                  <MenuItem value="fairness">Fairness</MenuItem>
                  <MenuItem value="adversarial">Adversarial</MenuItem>
                </Select>
              </FormControl>
              <FormControl fullWidth margin="normal">
                <InputLabel>Period</InputLabel>
                <Select
                  value={reportPeriod}
                  label="Period"
                  onChange={(e) => setReportPeriod(e.target.value)}
                >
                  <MenuItem value="daily">Daily</MenuItem>
                  <MenuItem value="weekly">Weekly</MenuItem>
                  <MenuItem value="monthly">Monthly</MenuItem>
                </Select>
              </FormControl>
              <Box mt={2}>
                <Button
                  variant="contained"
                  fullWidth
                  startIcon={<ReportIcon />}
                  onClick={handleGenerateReport}
                  disabled={generating}
                >
                  {generating ? 'Generating...' : 'Generate Report'}
                </Button>
              </Box>
            </CardContent>
          </Card>
        </Grid>

        {/* Recent Reports */}
        <Grid item xs={12} md={8}>
          <Card>
            <CardContent>
              <Typography variant="h6" gutterBottom>
                Recent Reports
              </Typography>
              <TableContainer component={Paper}>
                <Table>
                  <TableHead>
                    <TableRow>
                      <TableCell>Name</TableCell>
                      <TableCell>Type</TableCell>
                      <TableCell>Generated</TableCell>
                      <TableCell>Status</TableCell>
                      <TableCell>Actions</TableCell>
                    </TableRow>
                  </TableHead>
                  <TableBody>
                    {reports.map((report) => (
                      <TableRow key={report.id}>
                        <TableCell>{report.name}</TableCell>
                        <TableCell>
                          <Chip
                            label={report.type.toUpperCase()}
                            color={getTypeColor(report.type)}
                            size="small"
                          />
                        </TableCell>
                        <TableCell>
                          {format(new Date(report.generated_at), 'MMM dd, yyyy HH:mm')}
                        </TableCell>
                        <TableCell>
                          <Chip
                            label={report.status.toUpperCase()}
                            color={getStatusColor(report.status)}
                            size="small"
                          />
                        </TableCell>
                        <TableCell>
                          <Box display="flex" gap={1}>
                            <Button
                              size="small"
                              startIcon={<ViewIcon />}
                              onClick={() => handleViewReport(report)}
                            >
                              View
                            </Button>
                            {report.status === 'completed' && (
                              <Button
                                size="small"
                                startIcon={<DownloadIcon />}
                                onClick={() => handleDownloadReport(report)}
                              >
                                Download
                              </Button>
                            )}
                          </Box>
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </TableContainer>
            </CardContent>
          </Card>
        </Grid>

        {/* System Health Summary */}
        <Grid item xs={12}>
          <Card>
            <CardContent>
              <Typography variant="h6" gutterBottom>
                System Health Summary
              </Typography>
              <Grid container spacing={3}>
                <Grid item xs={12} sm={6} md={3}>
                  <Box textAlign="center">
                    <Typography variant="h4" color="success.main">
                      98.5%
                    </Typography>
                    <Typography variant="body2" color="textSecondary">
                      System Uptime
                    </Typography>
                  </Box>
                </Grid>
                <Grid item xs={12} sm={6} md={3}>
                  <Box textAlign="center">
                    <Typography variant="h4" color="primary.main">
                      15.2
                    </Typography>
                    <Typography variant="body2" color="textSecondary">
                      Avg FPS
                    </Typography>
                  </Box>
                </Grid>
                <Grid item xs={12} sm={6} md={3}>
                  <Box textAlign="center">
                    <Typography variant="h4" color="warning.main">
                      1,247
                    </Typography>
                    <Typography variant="body2" color="textSecondary">
                      Total Violations
                    </Typography>
                  </Box>
                </Grid>
                <Grid item xs={12} sm={6} md={3}>
                  <Box textAlign="center">
                    <Typography variant="h4" color="info.main">
                      87.3%
                    </Typography>
                    <Typography variant="body2" color="textSecondary">
                      Detection Accuracy
                    </Typography>
                  </Box>
                </Grid>
              </Grid>
            </CardContent>
          </Card>
        </Grid>
      </Grid>

      {/* Report Detail Dialog */}
      <Dialog
        open={reportDialogOpen}
        onClose={() => setReportDialogOpen(false)}
        maxWidth="md"
        fullWidth
      >
        <DialogTitle>
          Report Details
        </DialogTitle>
        <DialogContent>
          {selectedReport && (
            <Box>
              <Typography variant="h6" gutterBottom>
                {selectedReport.name}
              </Typography>
              <Typography><strong>Type:</strong> {selectedReport.type}</Typography>
              <Typography><strong>Generated:</strong> {format(new Date(selectedReport.generated_at), 'MMM dd, yyyy HH:mm:ss')}</Typography>
              <Typography><strong>Status:</strong> {selectedReport.status}</Typography>
              {selectedReport.file_path && (
                <Typography><strong>File:</strong> {selectedReport.file_path}</Typography>
              )}
              
              <Box mt={2}>
                <Typography variant="body2" color="textSecondary">
                  This report contains comprehensive analysis of system performance, 
                  including detection accuracy, fairness metrics, and adversarial robustness 
                  evaluation for the specified time period.
                </Typography>
              </Box>
            </Box>
          )}
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setReportDialogOpen(false)}>
            Close
          </Button>
          {selectedReport?.status === 'completed' && (
            <Button
              onClick={() => handleDownloadReport(selectedReport)}
              startIcon={<DownloadIcon />}
              variant="contained"
            >
              Download
            </Button>
          )}
        </DialogActions>
      </Dialog>
    </Box>
  );
};

export default Reports;