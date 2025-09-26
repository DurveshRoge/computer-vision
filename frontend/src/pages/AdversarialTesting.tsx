import React, { useState, useEffect } from 'react';
import {
  Box,
  Card,
  CardContent,
  Typography,
  Grid,
  Button,
  FormControl,
  InputLabel,
  Select,
  MenuItem,
  TextField,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  Paper,
  Chip,
  LinearProgress,
  Alert,
  Dialog,
  DialogTitle,
  DialogContent,
  DialogActions,
  List,
  ListItem,
  ListItemText,
  ListItemIcon,
} from '@mui/material';
import {
  PlayArrow as RunIcon,
  Security as SecurityIcon,
  Assessment as ResultsIcon,
  Warning as WarningIcon,
  CheckCircle as SuccessIcon,
  Error as ErrorIcon,
} from '@mui/icons-material';
import {
  RadarChart,
  PolarGrid,
  PolarAngleAxis,
  PolarRadiusAxis,
  Radar,
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from 'recharts';

import { api } from '../services/api';

interface AdversarialTest {
  id: string;
  attack_type: string;
  status: string;
  created_at: string;
  results?: {
    detection_failure_rate: number;
    false_positive_rate: number;
    map_drop_percentage: number;
    confidence_shift: number;
  };
}

interface TestJob {
  job_id: string;
  status: string;
  progress: number;
  message: string;
  created_at: string;
}

const AdversarialTesting: React.FC = () => {
  const [tests, setTests] = useState<AdversarialTest[]>([]);
  const [activeJobs, setActiveJobs] = useState<TestJob[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selectedTest, setSelectedTest] = useState<AdversarialTest | null>(null);
  const [detailDialogOpen, setDetailDialogOpen] = useState(false);
  
  // Test configuration
  const [attackType, setAttackType] = useState('fgsm');
  const [numSamples, setNumSamples] = useState(10);
  
  const availableAttacks = [
    { value: 'fgsm', label: 'FGSM (Fast Gradient Sign Method)', description: 'Single-step gradient attack' },
    { value: 'pgd', label: 'PGD (Projected Gradient Descent)', description: 'Multi-step gradient attack' },
    { value: 'patch', label: 'Adversarial Patch', description: 'Physical-world patch attack' },
    { value: 'occlusion', label: 'Occlusion Attack', description: 'Natural occlusion simulation' },
    { value: 'rain', label: 'Weather - Rain', description: 'Rain weather simulation' },
    { value: 'fog', label: 'Weather - Fog', description: 'Fog weather simulation' },
    { value: 'snow', label: 'Weather - Snow', description: 'Snow weather simulation' },
  ];

  useEffect(() => {
    fetchTests();
    fetchActiveJobs();
    
    // Poll for job updates
    const interval = setInterval(() => {
      fetchActiveJobs();
    }, 5000);
    
    return () => clearInterval(interval);
  }, []);

  const fetchTests = async () => {
    try {
      // Mock data for demonstration
      const mockTests: AdversarialTest[] = [
        {
          id: '1',
          attack_type: 'fgsm',
          status: 'completed',
          created_at: new Date().toISOString(),
          results: {
            detection_failure_rate: 0.15,
            false_positive_rate: 0.08,
            map_drop_percentage: 12.5,
            confidence_shift: -0.23,
          },
        },
        {
          id: '2',
          attack_type: 'pgd',
          status: 'completed',
          created_at: new Date(Date.now() - 3600000).toISOString(),
          results: {
            detection_failure_rate: 0.28,
            false_positive_rate: 0.12,
            map_drop_percentage: 22.1,
            confidence_shift: -0.35,
          },
        },
        {
          id: '3',
          attack_type: 'occlusion',
          status: 'completed',
          created_at: new Date(Date.now() - 7200000).toISOString(),
          results: {
            detection_failure_rate: 0.09,
            false_positive_rate: 0.05,
            map_drop_percentage: 8.3,
            confidence_shift: -0.12,
          },
        },
      ];
      
      setTests(mockTests);
    } catch (err) {
      setError('Failed to fetch adversarial tests');
      console.error('Error fetching tests:', err);
    }
  };

  const fetchActiveJobs = async () => {
    try {
      const response = await api.getAllJobs();
      const adversarialJobs = response.data.filter((job: TestJob) => 
        job.job_id.includes('adversarial') && job.status !== 'completed'
      );
      setActiveJobs(adversarialJobs);
    } catch (err) {
      console.error('Error fetching jobs:', err);
    }
  };

  const handleRunTest = async () => {
    try {
      setLoading(true);
      const response = await api.runAdversarialTest(attackType, numSamples);
      
      // Add to active jobs
      setActiveJobs(prev => [...prev, response.data]);
      
      setError(null);
    } catch (err) {
      setError('Failed to start adversarial test');
      console.error('Error running test:', err);
    } finally {
      setLoading(false);
    }
  };

  const handleViewResults = (test: AdversarialTest) => {
    setSelectedTest(test);
    setDetailDialogOpen(true);
  };

  const getStatusColor = (status: string) => {
    switch (status) {
      case 'completed':
        return 'success';
      case 'running':
        return 'warning';
      case 'failed':
        return 'error';
      default:
        return 'default';
    }
  };

  const getAttackSeverity = (results: AdversarialTest['results']) => {
    if (!results) return 'unknown';
    
    const avgImpact = (results.detection_failure_rate + results.false_positive_rate + 
                      results.map_drop_percentage / 100) / 3;
    
    if (avgImpact > 0.3) return 'high';
    if (avgImpact > 0.15) return 'medium';
    return 'low';
  };

  const getSeverityColor = (severity: string) => {
    switch (severity) {
      case 'high':
        return 'error';
      case 'medium':
        return 'warning';
      case 'low':
        return 'success';
      default:
        return 'default';
    }
  };

  // Prepare radar chart data
  const radarData = tests
    .filter(test => test.results)
    .map(test => ({
      attack: test.attack_type.toUpperCase(),
      'Detection Failure Rate': test.results!.detection_failure_rate * 100,
      'False Positive Rate': test.results!.false_positive_rate * 100,
      'mAP Drop': test.results!.map_drop_percentage,
      'Confidence Shift': Math.abs(test.results!.confidence_shift) * 100,
    }));

  return (
    <Box>
      <Typography variant="h4" gutterBottom>
        Adversarial Testing
      </Typography>

      {error && (
        <Alert severity="error" sx={{ mb: 2 }}>
          {error}
        </Alert>
      )}

      <Grid container spacing={3}>
        {/* Test Configuration */}
        <Grid item xs={12} md={4}>
          <Card>
            <CardContent>
              <Typography variant="h6" gutterBottom>
                Run New Test
              </Typography>
              <FormControl fullWidth margin="normal">
                <InputLabel>Attack Type</InputLabel>
                <Select
                  value={attackType}
                  label="Attack Type"
                  onChange={(e) => setAttackType(e.target.value)}
                >
                  {availableAttacks.map((attack) => (
                    <MenuItem key={attack.value} value={attack.value}>
                      {attack.label}
                    </MenuItem>
                  ))}
                </Select>
              </FormControl>
              <TextField
                fullWidth
                type="number"
                label="Number of Samples"
                value={numSamples}
                onChange={(e) => setNumSamples(parseInt(e.target.value))}
                margin="normal"
                inputProps={{ min: 1, max: 100 }}
              />
              <Box mt={2}>
                <Typography variant="body2" color="textSecondary" gutterBottom>
                  {availableAttacks.find(a => a.value === attackType)?.description}
                </Typography>
              </Box>
              <Button
                variant="contained"
                fullWidth
                startIcon={<RunIcon />}
                onClick={handleRunTest}
                disabled={loading}
                sx={{ mt: 2 }}
              >
                {loading ? 'Starting Test...' : 'Run Adversarial Test'}
              </Button>
            </CardContent>
          </Card>
        </Grid>

        {/* Active Jobs */}
        <Grid item xs={12} md={8}>
          <Card>
            <CardContent>
              <Typography variant="h6" gutterBottom>
                Active Tests
              </Typography>
              {activeJobs.length === 0 ? (
                <Typography color="textSecondary">
                  No active tests running
                </Typography>
              ) : (
                <List>
                  {activeJobs.map((job) => (
                    <ListItem key={job.job_id}>
                      <ListItemIcon>
                        <SecurityIcon />
                      </ListItemIcon>
                      <ListItemText
                        primary={`Test ${job.job_id.slice(-8)}`}
                        secondary={
                          <Box>
                            <Typography variant="body2">
                              {job.message}
                            </Typography>
                            <LinearProgress
                              variant="determinate"
                              value={job.progress * 100}
                              sx={{ mt: 1 }}
                            />
                          </Box>
                        }
                      />
                    </ListItem>
                  ))}
                </List>
              )}
            </CardContent>
          </Card>
        </Grid>

        {/* Robustness Overview */}
        <Grid item xs={12} md={8}>
          <Card>
            <CardContent>
              <Typography variant="h6" gutterBottom>
                Robustness Analysis
              </Typography>
              {radarData.length > 0 ? (
                <ResponsiveContainer width="100%" height={300}>
                  <RadarChart data={radarData}>
                    <PolarGrid />
                    <PolarAngleAxis dataKey="attack" />
                    <PolarRadiusAxis angle={90} domain={[0, 50]} />
                    <Radar
                      name="Impact (%)"
                      dataKey="Detection Failure Rate"
                      stroke="#8884d8"
                      fill="#8884d8"
                      fillOpacity={0.6}
                    />
                  </RadarChart>
                </ResponsiveContainer>
              ) : (
                <Typography color="textSecondary">
                  No test results available for visualization
                </Typography>
              )}
            </CardContent>
          </Card>
        </Grid>

        {/* Summary Stats */}
        <Grid item xs={12} md={4}>
          <Card>
            <CardContent>
              <Typography variant="h6" gutterBottom>
                Security Summary
              </Typography>
              <Grid container spacing={2}>
                <Grid item xs={12}>
                  <Box display="flex" alignItems="center" gap={1}>
                    <SuccessIcon color="success" />
                    <Box>
                      <Typography variant="body2">Tests Passed</Typography>
                      <Typography variant="h6">
                        {tests.filter(t => getAttackSeverity(t.results) === 'low').length}
                      </Typography>
                    </Box>
                  </Box>
                </Grid>
                <Grid item xs={12}>
                  <Box display="flex" alignItems="center" gap={1}>
                    <WarningIcon color="warning" />
                    <Box>
                      <Typography variant="body2">Medium Risk</Typography>
                      <Typography variant="h6">
                        {tests.filter(t => getAttackSeverity(t.results) === 'medium').length}
                      </Typography>
                    </Box>
                  </Box>
                </Grid>
                <Grid item xs={12}>
                  <Box display="flex" alignItems="center" gap={1}>
                    <ErrorIcon color="error" />
                    <Box>
                      <Typography variant="body2">High Risk</Typography>
                      <Typography variant="h6">
                        {tests.filter(t => getAttackSeverity(t.results) === 'high').length}
                      </Typography>
                    </Box>
                  </Box>
                </Grid>
              </Grid>
            </CardContent>
          </Card>
        </Grid>

        {/* Test Results Table */}
        <Grid item xs={12}>
          <Card>
            <CardContent>
              <Typography variant="h6" gutterBottom>
                Test Results History
              </Typography>
              <TableContainer component={Paper}>
                <Table>
                  <TableHead>
                    <TableRow>
                      <TableCell>Attack Type</TableCell>
                      <TableCell>Status</TableCell>
                      <TableCell>Detection Failure Rate</TableCell>
                      <TableCell>False Positive Rate</TableCell>
                      <TableCell>mAP Drop</TableCell>
                      <TableCell>Severity</TableCell>
                      <TableCell>Actions</TableCell>
                    </TableRow>
                  </TableHead>
                  <TableBody>
                    {tests.map((test) => (
                      <TableRow key={test.id}>
                        <TableCell>{test.attack_type.toUpperCase()}</TableCell>
                        <TableCell>
                          <Chip
                            label={test.status.toUpperCase()}
                            color={getStatusColor(test.status)}
                            size="small"
                          />
                        </TableCell>
                        <TableCell>
                          {test.results ? `${(test.results.detection_failure_rate * 100).toFixed(1)}%` : 'N/A'}
                        </TableCell>
                        <TableCell>
                          {test.results ? `${(test.results.false_positive_rate * 100).toFixed(1)}%` : 'N/A'}
                        </TableCell>
                        <TableCell>
                          {test.results ? `${test.results.map_drop_percentage.toFixed(1)}%` : 'N/A'}
                        </TableCell>
                        <TableCell>
                          <Chip
                            label={getAttackSeverity(test.results).toUpperCase()}
                            color={getSeverityColor(getAttackSeverity(test.results))}
                            size="small"
                          />
                        </TableCell>
                        <TableCell>
                          <Button
                            size="small"
                            startIcon={<ResultsIcon />}
                            onClick={() => handleViewResults(test)}
                            disabled={!test.results}
                          >
                            View Results
                          </Button>
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </TableContainer>
            </CardContent>
          </Card>
        </Grid>
      </Grid>

      {/* Test Results Detail Dialog */}
      <Dialog
        open={detailDialogOpen}
        onClose={() => setDetailDialogOpen(false)}
        maxWidth="md"
        fullWidth
      >
        <DialogTitle>
          Adversarial Test Results - {selectedTest?.attack_type.toUpperCase()}
        </DialogTitle>
        <DialogContent>
          {selectedTest?.results && (
            <Grid container spacing={2}>
              <Grid item xs={12} md={6}>
                <Typography variant="h6" gutterBottom>
                  Impact Metrics
                </Typography>
                <Typography>
                  <strong>Detection Failure Rate:</strong> {(selectedTest.results.detection_failure_rate * 100).toFixed(1)}%
                </Typography>
                <Typography>
                  <strong>False Positive Rate:</strong> {(selectedTest.results.false_positive_rate * 100).toFixed(1)}%
                </Typography>
                <Typography>
                  <strong>mAP Drop:</strong> {selectedTest.results.map_drop_percentage.toFixed(1)}%
                </Typography>
                <Typography>
                  <strong>Confidence Shift:</strong> {selectedTest.results.confidence_shift.toFixed(3)}
                </Typography>
              </Grid>
              <Grid item xs={12} md={6}>
                <Typography variant="h6" gutterBottom>
                  Risk Assessment
                </Typography>
                <Chip
                  label={`${getAttackSeverity(selectedTest.results).toUpperCase()} RISK`}
                  color={getSeverityColor(getAttackSeverity(selectedTest.results))}
                  size="large"
                />
                <Box mt={2}>
                  <Typography variant="body2" color="textSecondary">
                    This attack type shows {getAttackSeverity(selectedTest.results)} impact on the model's 
                    performance. Consider implementing appropriate defenses if the risk level is concerning.
                  </Typography>
                </Box>
              </Grid>
            </Grid>
          )}
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setDetailDialogOpen(false)}>
            Close
          </Button>
        </DialogActions>
      </Dialog>
    </Box>
  );
};

export default AdversarialTesting;