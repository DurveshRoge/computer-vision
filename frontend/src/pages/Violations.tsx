import React, { useState, useEffect } from 'react';
import {
  Box,
  Card,
  CardContent,
  Typography,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  Paper,
  Chip,
  Button,
  TextField,
  Grid,
  Dialog,
  DialogTitle,
  DialogContent,
  DialogActions,
  FormControl,
  InputLabel,
  Select,
  MenuItem,
  Pagination,
  Alert,
  CircularProgress,
} from '@mui/material';
import {
  Visibility as ViewIcon,
  GetApp as DownloadIcon,
  Psychology as ExplainIcon,
} from '@mui/icons-material';
import { format } from 'date-fns';

import { api } from '../services/api';

interface Violation {
  id: number;
  violation_id: string;
  violation_type: string;
  camera_id: string;
  timestamp: string;
  vehicle_bbox: number[];
  confidence_score: number;
  snapshot_path?: string;
  explanation_path?: string;
  processed_status: string;
  track_id?: number;
  vehicle_class?: string;
}

const Violations: React.FC = () => {
  const [violations, setViolations] = useState<Violation[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selectedViolation, setSelectedViolation] = useState<Violation | null>(null);
  const [detailDialogOpen, setDetailDialogOpen] = useState(false);
  const [page, setPage] = useState(1);
  const [totalPages, setTotalPages] = useState(1);
  
  // Filters
  const [filters, setFilters] = useState({
    violation_type: '',
    camera_id: '',
    start_date: '',
    end_date: '',
    processed_status: '',
  });

  useEffect(() => {
    fetchViolations();
  }, [page, filters]);

  const fetchViolations = async () => {
    try {
      setLoading(true);
      const params = {
        ...filters,
        limit: 20,
        offset: (page - 1) * 20,
      };
      
      // Remove empty filters
      Object.keys(params).forEach(key => {
        if (params[key] === '') {
          delete params[key];
        }
      });

      const response = await api.getViolations(params);
      setViolations(response.data);
      
      // Calculate total pages (assuming we get this from headers or response)
      const totalCount = response.headers['x-total-count'] || response.data.length;
      setTotalPages(Math.ceil(totalCount / 20));
      
      setError(null);
    } catch (err) {
      setError('Failed to fetch violations');
      console.error('Error fetching violations:', err);
    } finally {
      setLoading(false);
    }
  };

  const handleFilterChange = (field: string, value: string) => {
    setFilters(prev => ({
      ...prev,
      [field]: value,
    }));
    setPage(1); // Reset to first page when filtering
  };

  const handleViewDetails = (violation: Violation) => {
    setSelectedViolation(violation);
    setDetailDialogOpen(true);
  };

  const handleDownloadSnapshot = async (violationId: string) => {
    try {
      const response = await api.getViolationSnapshot(violationId);
      const url = window.URL.createObjectURL(new Blob([response.data]));
      const link = document.createElement('a');
      link.href = url;
      link.setAttribute('download', `violation_${violationId}_snapshot.jpg`);
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.URL.revokeObjectURL(url);
    } catch (err) {
      console.error('Error downloading snapshot:', err);
    }
  };

  const handleGenerateExplanation = async (violationId: string) => {
    try {
      await api.generateExplanation(violationId, 'shap');
      // Refresh violations to get updated explanation path
      fetchViolations();
    } catch (err) {
      console.error('Error generating explanation:', err);
    }
  };

  const getViolationTypeColor = (type: string) => {
    switch (type) {
      case 'red_light':
        return 'error';
      case 'wrong_way':
        return 'warning';
      case 'speed_limit':
        return 'info';
      default:
        return 'default';
    }
  };

  const getStatusColor = (status: string) => {
    switch (status) {
      case 'completed':
        return 'success';
      case 'processing':
        return 'warning';
      case 'pending':
        return 'default';
      case 'failed':
        return 'error';
      default:
        return 'default';
    }
  };

  if (loading && violations.length === 0) {
    return (
      <Box display="flex" justifyContent="center" alignItems="center" minHeight="400px">
        <CircularProgress />
      </Box>
    );
  }

  return (
    <Box>
      <Typography variant="h4" gutterBottom>
        Traffic Violations
      </Typography>

      {error && (
        <Alert severity="error" sx={{ mb: 2 }}>
          {error}
        </Alert>
      )}

      {/* Filters */}
      <Card sx={{ mb: 3 }}>
        <CardContent>
          <Typography variant="h6" gutterBottom>
            Filters
          </Typography>
          <Grid container spacing={2}>
            <Grid item xs={12} sm={6} md={2}>
              <FormControl fullWidth size="small">
                <InputLabel>Violation Type</InputLabel>
                <Select
                  value={filters.violation_type}
                  label="Violation Type"
                  onChange={(e) => handleFilterChange('violation_type', e.target.value)}
                >
                  <MenuItem value="">All</MenuItem>
                  <MenuItem value="red_light">Red Light</MenuItem>
                  <MenuItem value="wrong_way">Wrong Way</MenuItem>
                  <MenuItem value="speed_limit">Speed Limit</MenuItem>
                </Select>
              </FormControl>
            </Grid>
            <Grid item xs={12} sm={6} md={2}>
              <TextField
                fullWidth
                size="small"
                label="Camera ID"
                value={filters.camera_id}
                onChange={(e) => handleFilterChange('camera_id', e.target.value)}
              />
            </Grid>
            <Grid item xs={12} sm={6} md={2}>
              <TextField
                fullWidth
                size="small"
                label="Start Date"
                type="datetime-local"
                value={filters.start_date}
                onChange={(e) => handleFilterChange('start_date', e.target.value)}
                InputLabelProps={{ shrink: true }}
              />
            </Grid>
            <Grid item xs={12} sm={6} md={2}>
              <TextField
                fullWidth
                size="small"
                label="End Date"
                type="datetime-local"
                value={filters.end_date}
                onChange={(e) => handleFilterChange('end_date', e.target.value)}
                InputLabelProps={{ shrink: true }}
              />
            </Grid>
            <Grid item xs={12} sm={6} md={2}>
              <FormControl fullWidth size="small">
                <InputLabel>Status</InputLabel>
                <Select
                  value={filters.processed_status}
                  label="Status"
                  onChange={(e) => handleFilterChange('processed_status', e.target.value)}
                >
                  <MenuItem value="">All</MenuItem>
                  <MenuItem value="pending">Pending</MenuItem>
                  <MenuItem value="processing">Processing</MenuItem>
                  <MenuItem value="completed">Completed</MenuItem>
                  <MenuItem value="failed">Failed</MenuItem>
                </Select>
              </FormControl>
            </Grid>
            <Grid item xs={12} sm={6} md={2}>
              <Button
                variant="outlined"
                onClick={() => {
                  setFilters({
                    violation_type: '',
                    camera_id: '',
                    start_date: '',
                    end_date: '',
                    processed_status: '',
                  });
                  setPage(1);
                }}
                fullWidth
              >
                Clear Filters
              </Button>
            </Grid>
          </Grid>
        </CardContent>
      </Card>

      {/* Violations Table */}
      <Card>
        <CardContent>
          <TableContainer component={Paper}>
            <Table>
              <TableHead>
                <TableRow>
                  <TableCell>ID</TableCell>
                  <TableCell>Type</TableCell>
                  <TableCell>Camera</TableCell>
                  <TableCell>Vehicle</TableCell>
                  <TableCell>Timestamp</TableCell>
                  <TableCell>Confidence</TableCell>
                  <TableCell>Status</TableCell>
                  <TableCell>Actions</TableCell>
                </TableRow>
              </TableHead>
              <TableBody>
                {violations.map((violation) => (
                  <TableRow key={violation.id}>
                    <TableCell>{violation.violation_id.slice(-8)}</TableCell>
                    <TableCell>
                      <Chip
                        label={violation.violation_type.replace('_', ' ').toUpperCase()}
                        color={getViolationTypeColor(violation.violation_type)}
                        size="small"
                      />
                    </TableCell>
                    <TableCell>{violation.camera_id}</TableCell>
                    <TableCell>
                      {violation.vehicle_class || 'Unknown'}
                      {violation.track_id && ` (ID: ${violation.track_id})`}
                    </TableCell>
                    <TableCell>
                      {format(new Date(violation.timestamp), 'MMM dd, yyyy HH:mm:ss')}
                    </TableCell>
                    <TableCell>{(violation.confidence_score * 100).toFixed(1)}%</TableCell>
                    <TableCell>
                      <Chip
                        label={violation.processed_status.toUpperCase()}
                        color={getStatusColor(violation.processed_status)}
                        size="small"
                      />
                    </TableCell>
                    <TableCell>
                      <Box display="flex" gap={1}>
                        <Button
                          size="small"
                          startIcon={<ViewIcon />}
                          onClick={() => handleViewDetails(violation)}
                        >
                          View
                        </Button>
                        {violation.snapshot_path && (
                          <Button
                            size="small"
                            startIcon={<DownloadIcon />}
                            onClick={() => handleDownloadSnapshot(violation.violation_id)}
                          >
                            Snapshot
                          </Button>
                        )}
                        {!violation.explanation_path && (
                          <Button
                            size="small"
                            startIcon={<ExplainIcon />}
                            onClick={() => handleGenerateExplanation(violation.violation_id)}
                          >
                            Explain
                          </Button>
                        )}
                      </Box>
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </TableContainer>

          {/* Pagination */}
          <Box display="flex" justifyContent="center" mt={2}>
            <Pagination
              count={totalPages}
              page={page}
              onChange={(_, newPage) => setPage(newPage)}
              color="primary"
            />
          </Box>
        </CardContent>
      </Card>

      {/* Violation Detail Dialog */}
      <Dialog
        open={detailDialogOpen}
        onClose={() => setDetailDialogOpen(false)}
        maxWidth="md"
        fullWidth
      >
        <DialogTitle>
          Violation Details
        </DialogTitle>
        <DialogContent>
          {selectedViolation && (
            <Grid container spacing={2}>
              <Grid item xs={12} md={6}>
                <Typography variant="h6" gutterBottom>
                  Basic Information
                </Typography>
                <Typography><strong>ID:</strong> {selectedViolation.violation_id}</Typography>
                <Typography><strong>Type:</strong> {selectedViolation.violation_type.replace('_', ' ').toUpperCase()}</Typography>
                <Typography><strong>Camera:</strong> {selectedViolation.camera_id}</Typography>
                <Typography><strong>Vehicle:</strong> {selectedViolation.vehicle_class || 'Unknown'}</Typography>
                <Typography><strong>Track ID:</strong> {selectedViolation.track_id || 'N/A'}</Typography>
                <Typography><strong>Confidence:</strong> {(selectedViolation.confidence_score * 100).toFixed(1)}%</Typography>
                <Typography><strong>Timestamp:</strong> {format(new Date(selectedViolation.timestamp), 'MMM dd, yyyy HH:mm:ss')}</Typography>
                <Typography><strong>Status:</strong> {selectedViolation.processed_status}</Typography>
              </Grid>
              <Grid item xs={12} md={6}>
                <Typography variant="h6" gutterBottom>
                  Vehicle Detection
                </Typography>
                <Typography><strong>Bounding Box:</strong> [{selectedViolation.vehicle_bbox.join(', ')}]</Typography>
                <Typography><strong>Snapshot:</strong> {selectedViolation.snapshot_path ? 'Available' : 'Not available'}</Typography>
                <Typography><strong>Explanation:</strong> {selectedViolation.explanation_path ? 'Available' : 'Not generated'}</Typography>
              </Grid>
              {selectedViolation.snapshot_path && (
                <Grid item xs={12}>
                  <Typography variant="h6" gutterBottom>
                    Violation Snapshot
                  </Typography>
                  <img
                    src={`/api/violations/${selectedViolation.violation_id}/snapshot`}
                    alt="Violation snapshot"
                    style={{ maxWidth: '100%', height: 'auto' }}
                    onError={(e) => {
                      e.currentTarget.style.display = 'none';
                    }}
                  />
                </Grid>
              )}
            </Grid>
          )}
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setDetailDialogOpen(false)}>
            Close
          </Button>
          {selectedViolation?.snapshot_path && (
            <Button
              onClick={() => handleDownloadSnapshot(selectedViolation.violation_id)}
              startIcon={<DownloadIcon />}
            >
              Download Snapshot
            </Button>
          )}
        </DialogActions>
      </Dialog>
    </Box>
  );
};

export default Violations;