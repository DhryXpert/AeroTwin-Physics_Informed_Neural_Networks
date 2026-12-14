export type TemperatureUnit = 'K' | 'C';

export type SimulationStatus = 'draft' | 'ready' | 'running' | 'completed' | 'failed';
export type TrainingStatus = 'queued' | 'running' | 'completed' | 'cancelled' | 'failed';
export type ScenarioType = 'forward_transient' | 'sparse_sensor' | 'inverse_conductivity';
export type DataSourceType = 'experimental' | 'cfd_generated' | 'synthetic';

export interface Project {
  id: string;
  name: string;
  code: string;
  description: string;
  turbineFamily: string;
  materialAlloy: string;
  status: 'active' | 'archived';
  updatedAt: string;
}

export interface GeometryOption {
  id: string;
  name: string;
  dimension: 2 | 3;
  chordM: number;
  description: string;
}

export interface SimulationInput {
  name: string;
  geometryId: string;
  scenarioType: ScenarioType;
  initialTempK: number;
  boundaryTempK: number;
  coolingTempK: number;
  thermalConductivity: number;
  density: number;
  specificHeat: number;
  heatSource: number;
  durationSec: number;
}

export interface SimulationRecord extends SimulationInput {
  id: string;
  projectId: string;
  status: SimulationStatus;
  tMinK: number;
  tMaxK: number;
  tMeanK: number;
  relativeL2Error: number | null;
  pdeResidual: number | null;
  createdAt: string;
  isDemo: true;
}

export interface PINNArchitectureConfig {
  name: string;
  architectureType: 'mlp' | 'fourier_mlp' | 'resnet_pinn';
  hiddenLayers: number;
  neuronsPerLayer: number;
  activation: 'tanh' | 'sin' | 'gelu';
  collocationPoints: number;
  adamEpochs: number;
  lbfgsEpochs: number;
  learningRate: number;
  lambdaPde: number;
  lambdaBc: number;
  lambdaIc: number;
  lambdaData: number;
  inverseEnabled: boolean;
}

export interface LossEpochPoint {
  epoch: number;
  totalLoss: number;
  dataLoss: number;
  physicsLoss: number;
  bcLoss: number;
  icLoss: number;
  estimatedK?: number;
}

export interface TrainingRun {
  id: string;
  projectId: string;
  simulationName: string;
  modelName: string;
  modelVersion: string;
  architecture: PINNArchitectureConfig;
  status: TrainingStatus;
  currentEpoch: number;
  maxEpochs: number;
  totalLoss: number;
  dataLoss: number;
  physicsLoss: number;
  bcLoss: number;
  estimatedK: number | null;
  relativeL2Error: number | null;
  inferenceMs: number | null;
  startedAt: string;
  isDemo: true;
}

export interface DatasetRecord {
  id: string;
  projectId: string;
  name: string;
  sourceType: DataSourceType;
  fileFormat: 'csv' | 'parquet' | 'npz' | 'h5';
  rowCount: number;
  fileSizeLabel: string;
  license: string;
  columns: string[];
  missingValues: Record<string, number>;
  previewRows: Array<Record<string, string | number>>;
  description: string;
  isDemo: true;
}

export interface SensorReadingPoint {
  timeSec: number;
  syntheticTempK: number;
  pinnPredictedK: number;
  residualK: number;
}

export interface SensorNode {
  id: string;
  code: string;
  locationLabel: string;
  zone: 'Leading Edge' | 'Suction Side' | 'Pressure Side' | 'Trailing Edge' | 'Cooling Channel';
  coordX: number;
  coordY: number;
  currentTempK: number;
  status: 'nominal' | 'elevated' | 'warning';
  history: SensorReadingPoint[];
  isSynthetic: true;
}

export interface BenchmarkComparison {
  id: string;
  modelName: string;
  solverType: 'PINN (Demo)' | 'FDM Baseline (Demo)';
  relativeL2Pct: number;
  rmseK: number;
  maeK: number;
  meanPdeResidual: number;
  inferenceMs: number;
  speedupFactor: number;
  isDemo: true;
}

export interface WorkspaceSettings {
  workspaceName: string;
  organization: string;
  defaultUnit: TemperatureUnit;
  compactTables: boolean;
  showDemoBanners: boolean;
  defaultInitialTempK: number;
  defaultBoundaryTempK: number;
  defaultConductivity: number;
  defaultDensity: number;
  defaultSpecificHeat: number;
  apiBaseUrl: string;
  pollingIntervalMs: number;
}
