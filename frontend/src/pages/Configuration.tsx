import React, { useState, useEffect } from 'react';
import {
  Box,
  Card,
  CardContent,
  Typography,
  Grid,
  TextField,
  Button,
  Switch,
  FormControlLabel,
  Slider,
  Alert,
  Snackbar,
  Divider,
  Accordion,
  AccordionSummary,
  AccordionDetails,
  List,
  ListItem,
  ListItemText,
  ListItemSecondaryAction,
  IconButton,
} from '@mui/material';
import {
  ExpandMore as ExpandMoreIcon,
  Save as SaveIcon,
  Refresh as RefreshIcon,
  Delete as DeleteIcon,
  Add as AddIcon,
} from '@mui/icons-material';

import { api } from '../services/api';

interface Configuration {
  detection: {
    confidence_threshold: number;
    model_path: string;
    tracking_enabled: boolean;
  };
  adversarial: {
    available_attacks: string[];
    epsilon: number;
    iterations: number;
  };
  explainability: {
    available_methods: string[];
    shap_enabled: boolean;
    lime_enabled: boolean;
  };
  storage: {
    snapshots_dir: string;
    explanations_dir: string;
    reports_dir: string;
  };
}

const Configuration: React.FC = () => {
  const [config, setConfig] = useState<Configuration | null>(null);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState(false);
  const [newCameraId, setNewCameraId] = useState('');
  const [cameraList, setCameraList] = useState<string[]>(['camera_001', 'camera_002']);

  useEffect(() => {
    fetchConfiguration();
  }, []);

  const fetchConfiguration = async () => {
    try {
      setLoading(true);
      const response = await api.getConfiguration();
      setConfig(response.data);
      setError(null);
    } catch (err) {
      setError('Failed to fetch configuration');
      console.error('Error fetching configuration:', err);
    } finally {
      setLoading(false);
    }
  };

  const handleSaveDetectionConfig = async () => {
    if (!config) return;

    try {
      setSaving(true);
      await api.updateDetectionConfig(config.detection.confidence_threshold);
      setSuccess(true);
      setError(null);
    } catch (err) {
      setError('Failed to save detection configuration');
      console.error('Error saving detection config:', err);
    } finally {
      setSaving(false);
    }
  };

  const handleConfigChange = (section: keyof Configuration, field: string, value: any) => {
    if (!config) return;

    setConfig(prev => ({
      ...prev!,
      [section]: {
        ...prev![section],
        [field]: value,
      },
    }));
  };

  const handleAddCamera = () => {
    if (newCameraId && !cameraList.includes(newCameraId)) {
      setCameraList(prev => [...prev, newCameraId]);
      setNewCameraId('');
    }
  };

  const handleRemoveCamera = (cameraId: string) => {
    setCameraList(prev => prev.filter(id => id !== cameraId));
  };

  if (loading) {
    return (
      <Box display="flex" justifyContent="center" alignItems="center" minHeight="400px">
        <Typography>Loading configuration...</Typography>
      </Box>
    );
  }

  if (!config) {
    return (
      <Alert severity="error">
        Failed to load configuration. Please try refreshing the page.
      </Alert>
    );
  }

  return (
    <Box>
      <Box display="flex" justifyContent="space-between" alignItems="center" mb={3}>
        <Typography variant="h4">
          System Configuration
        </Typography>
        <Button
          startIcon={<RefreshIcon />}
          onClick={fetchConfiguration}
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
        {/* Detection Configuration */}
        <Grid item xs={12}>
          <Accordion defaultExpanded>
            <AccordionSummary expandIcon={<ExpandMoreIcon />}>
              <Typography variant="h6">Detection Configuration</Typography>
            </AccordionSummary>
            <AccordionDetails>
              <Grid container spacing={3}>
                <Grid item xs={12} md={6}>
                  <Card>
                    <CardContent>
                      <Typography variant="h6" gutterBottom>
                        Model Settings
                      </Typography>
                      <Box mb={3}>
                        <Typography gutterBottom>
                          Confidence Threshold: {config.detection.confidence_threshold}
                        </Typography>
                        <Slider
                          value={config.detection.confidence_threshold}
                          onChange={(_, value) => 
                            handleConfigChange('detection', 'confidence_threshold', value)
                          }
                          min={0.1}
                          max={1.0}
                          step={0.05}
                          marks={[
                            { value: 0.1, label: '0.1' },
                            { value: 0.5, label: '0.5' },
                            { value: 1.0, label: '1.0' },
                          ]}
                        />
                      </Box>
                      <TextField
                        fullWidth
                        label="Model Path"
                        value={config.detection.model_path}
                        onChange={(e) => 
                          handleConfigChange('detection', 'model_path', e.target.value)
                        }
                        margin="normal"
                      />
                      <FormControlLabel
                        control={
                          <Switch
                            checked={config.detection.tracking_enabled}
                            onChange={(e) => 
                              handleConfigChange('detection', 'tracking_enabled', e.target.checked)
                            }
                          />
                        }
                        label="Enable Vehicle Tracking"
                      />
                      <Box mt={2}>
                        <Button
                          variant="contained"
                          startIcon={<SaveIcon />}
                          onClick={handleSaveDetectionConfig}
                          disabled={saving}
                        >
                          {saving ? 'Saving...' : 'Save Detection Config'}
                        </Button>
                      </Box>
                    </CardContent>
                  </Card>
                </Grid>

                <Grid item xs={12} md={6}>
                  <Card>
                    <CardContent>
                      <Typography variant="h6" gutterBottom>
                        Camera Management
                      </Typography>
                      <Box display="flex" gap={1} mb={2}>
                        <TextField
                          size="small"
                          label="New Camera ID"
                          value={newCameraId}
                          onChange={(e) => setNewCameraId(e.target.value)}
                          onKeyPress={(e) => e.key === 'Enter' && handleAddCamera()}
                        />
                        <Button
                          variant="outlined"
                          startIcon={<AddIcon />}
                          onClick={handleAddCamera}
                        >
                          Add
                        </Button>
                      </Box>
                      <List dense>
                        {cameraList.map((cameraId) => (
                          <ListItem key={cameraId}>
                            <ListItemText primary={cameraId} />
                            <ListItemSecondaryAction>
                              <IconButton
                                edge="end"
                                onClick={() => handleRemoveCamera(cameraId)}
                              >
                                <DeleteIcon />
                              </IconButton>
                            </ListItemSecondaryAction>
                          </ListItem>
                        ))}
                      </List>
                    </CardContent>
                  </Card>
                </Grid>
              </Grid>
            </AccordionDetails>
          </Accordion>
        </Grid>

        {/* Explainability Configuration */}
        <Grid item xs={12}>
          <Accordion>
            <AccordionSummary expandIcon={<ExpandMoreIcon />}>
              <Typography variant="h6">Explainability Configuration</Typography>
            </AccordionSummary>
            <AccordionDetails>
              <Card>
                <CardContent>
                  <Grid container spacing={3}>
                    <Grid item xs={12} md={6}>
                      <Typography variant="h6" gutterBottom>
                        Available Methods
                      </Typography>
                      <List>
                        {config.explainability.available_methods.map((method) => (
                          <ListItem key={method}>
                            <ListItemText 
                              primary={method.toUpperCase()}
                              secondary={`${method} explanation method`}
                            />
                          </ListItem>
                        ))}
                      </List>
                    </Grid>
                    <Grid item xs={12} md={6}>
                      <Typography variant="h6" gutterBottom>
                        Method Settings
                      </Typography>
                      <FormControlLabel
                        control={
                          <Switch
                            checked={config.explainability.shap_enabled}
                            onChange={(e) => 
                              handleConfigChange('explainability', 'shap_enabled', e.target.checked)
                            }
                          />
                        }
                        label="Enable SHAP Explanations"
                      />
                      <br />
                      <FormControlLabel
                        control={
                          <Switch
                            checked={config.explainability.lime_enabled}
                            onChange={(e) => 
                              handleConfigChange('explainability', 'lime_enabled', e.target.checked)
                            }
                          />
                        }
                        label="Enable LIME Explanations"
                      />
                    </Grid>
                  </Grid>
                </CardContent>
              </Card>
            </AccordionDetails>
          </Accordion>
        </Grid>

        {/* Adversarial Testing Configuration */}
        <Grid item xs={12}>
          <Accordion>
            <AccordionSummary expandIcon={<ExpandMoreIcon />}>
              <Typography variant="h6">Adversarial Testing Configuration</Typography>
            </AccordionSummary>
            <AccordionDetails>
              <Card>
                <CardContent>
                  <Grid container spacing={3}>
                    <Grid item xs={12} md={6}>
                      <Typography variant="h6" gutterBottom>
                        Available Attacks
                      </Typography>
                      <List>
                        {config.adversarial.available_attacks.map((attack) => (
                          <ListItem key={attack}>
                            <ListItemText 
                              primary={attack.toUpperCase()}
                              secondary={`${attack} adversarial attack`}
                            />
                          </ListItem>
                        ))}
                      </List>
                    </Grid>
                    <Grid item xs={12} md={6}>
                      <Typography variant="h6" gutterBottom>
                        Attack Parameters
                      </Typography>
                      <Box mb={3}>
                        <Typography gutterBottom>
                          Epsilon: {config.adversarial.epsilon}
                        </Typography>
                        <Slider
                          value={config.adversarial.epsilon}
                          onChange={(_, value) => 
                            handleConfigChange('adversarial', 'epsilon', value)
                          }
                          min={0.01}
                          max={0.1}
                          step={0.01}
                          marks={[
                            { value: 0.01, label: '0.01' },
                            { value: 0.05, label: '0.05' },
                            { value: 0.1, label: '0.1' },
                          ]}
                        />
                      </Box>
                      <TextField
                        fullWidth
                        type="number"
                        label="Iterations"
                        value={config.adversarial.iterations}
                        onChange={(e) => 
                          handleConfigChange('adversarial', 'iterations', parseInt(e.target.value))
                        }
                        margin="normal"
                      />
                    </Grid>
                  </Grid>
                </CardContent>
              </Card>
            </AccordionDetails>
          </Accordion>
        </Grid>

        {/* Storage Configuration */}
        <Grid item xs={12}>
          <Accordion>
            <AccordionSummary expandIcon={<ExpandMoreIcon />}>
              <Typography variant="h6">Storage Configuration</Typography>
            </AccordionSummary>
            <AccordionDetails>
              <Card>
                <CardContent>
                  <Grid container spacing={3}>
                    <Grid item xs={12} md={4}>
                      <TextField
                        fullWidth
                        label="Snapshots Directory"
                        value={config.storage.snapshots_dir}
                        onChange={(e) => 
                          handleConfigChange('storage', 'snapshots_dir', e.target.value)
                        }
                        margin="normal"
                      />
                    </Grid>
                    <Grid item xs={12} md={4}>
                      <TextField
                        fullWidth
                        label="Explanations Directory"
                        value={config.storage.explanations_dir}
                        onChange={(e) => 
                          handleConfigChange('storage', 'explanations_dir', e.target.value)
                        }
                        margin="normal"
                      />
                    </Grid>
                    <Grid item xs={12} md={4}>
                      <TextField
                        fullWidth
                        label="Reports Directory"
                        value={config.storage.reports_dir}
                        onChange={(e) => 
                          handleConfigChange('storage', 'reports_dir', e.target.value)
                        }
                        margin="normal"
                      />
                    </Grid>
                  </Grid>
                </CardContent>
              </Card>
            </AccordionDetails>
          </Accordion>
        </Grid>
      </Grid>

      <Snackbar
        open={success}
        autoHideDuration={6000}
        onClose={() => setSuccess(false)}
      >
        <Alert onClose={() => setSuccess(false)} severity="success">
          Configuration saved successfully!
        </Alert>
      </Snackbar>
    </Box>
  );
};

export default Configuration;