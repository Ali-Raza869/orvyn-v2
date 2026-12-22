
export type MLTask = "regression" | "clustering";

export type SearchMethod = "grid" | "random";

export type RunStatus =
  | "queued"
  | "running"
  | "completed"
  | "failed";

export type ModelId = string;
export type DatasetId = string;
export type ProjectId = string;
export type AlgorithmId = string;

export type MetricValues = Record<string, number>;

export type ParameterValues = Record<string, unknown>;

export type ParameterSpace = Record<string, unknown[]>;

// -----------------------------------------------------------------------------
// MODEL REGISTRY
// -----------------------------------------------------------------------------

export interface ModelDefinition {
  algorithm: AlgorithmId;
  displayName: string;
  task: MLTask;
  description: string;
  defaultParameters: ParameterValues;
  optimisableParameters: string[];
}

// -----------------------------------------------------------------------------
// DATASETS
// -----------------------------------------------------------------------------

export interface ModelDataset {
  datasetId: DatasetId;
  name: string;
  description?: string;
  columns: string[];
  rowCount: number;
  numericColumns: string[];
  categoricalColumns: string[];
  createdAt?: string;
}

// -----------------------------------------------------------------------------
// TRAINING CONFIGURATION
// -----------------------------------------------------------------------------

interface BaseTrainingConfig {
  algorithm: AlgorithmId;
  features: string[];
  preprocessingConfig?: Record<string, unknown>;
  modelParameters?: ParameterValues;
  testSize?: number;
  randomState?: number;
}

export interface RegressionTrainingConfig
  extends BaseTrainingConfig {
  task: "regression";
  targetColumn: string;
}

export interface ClusteringTrainingConfig
  extends BaseTrainingConfig {
  task: "clustering";
  targetColumn?: never;
}

export type TrainingConfig =
  | RegressionTrainingConfig
  | ClusteringTrainingConfig;

// -----------------------------------------------------------------------------
// TRAINING RESULTS
// -----------------------------------------------------------------------------

export interface TrainingResult {
  algorithm: AlgorithmId;
  task: MLTask;
  modelId?: ModelId;
  featureNames: string[];
  targetColumn?: string;
  parameters: ParameterValues;
  metrics: MetricValues;
  createdAt?: string;
}

export interface TrainingRun {
  runId: string;
  datasetId: DatasetId;
  projectId?: ProjectId;
  config: TrainingConfig;
  status: RunStatus;
  result?: TrainingResult;
  error?: string;
  startedAt?: string;
  completedAt?: string;
}

// -----------------------------------------------------------------------------
// STORED MODEL
// -----------------------------------------------------------------------------

export interface ModelRecord {
  modelId: ModelId;

  // Engine metadata
  algorithm: AlgorithmId;
  task: MLTask;
  createdAt: string;
  parameters: ParameterValues;
  featureNames: string[];
  targetColumn?: string;

  // Application-level metadata
  name: string;
  description?: string;
  datasetId?: DatasetId;
  projectId?: ProjectId;
  metrics?: MetricValues;
  status: "ready" | "archived" | "error";
}

// -----------------------------------------------------------------------------
// OPTIMISATION
// -----------------------------------------------------------------------------

interface BaseOptimisationConfig {
  method: SearchMethod;
  parameterSpace: ParameterSpace;
  nIter?: number;
}

export interface RegressionOptimisationConfig
  extends BaseOptimisationConfig {
  task: "regression";
  scoring: string;
  cv: number;
}

export interface ClusteringOptimisationConfig
  extends BaseOptimisationConfig {
  task: "clustering";
  metric: string;
}

export type OptimisationConfig =
  | RegressionOptimisationConfig
  | ClusteringOptimisationConfig;

export interface OptimisationCandidate {
  parameters: ParameterValues;
  score: number;
  rank?: number;
}

export interface OptimisationResult {
  method: SearchMethod;
  bestParameters: ParameterValues;
  bestScore: number;
  candidatesEvaluated: number;
  candidates?: OptimisationCandidate[];
}

export interface OptimisationRun {
  runId: string;
  modelId?: ModelId;
  datasetId: DatasetId;
  config: OptimisationConfig;
  status: RunStatus;
  result?: OptimisationResult;
  error?: string;
  startedAt?: string;
  completedAt?: string;
}

// -----------------------------------------------------------------------------
// INFERENCE
// -----------------------------------------------------------------------------

export interface InferenceResult {
  modelId: ModelId;
  algorithm: AlgorithmId;
  task: MLTask;
  predictions: Array<number | string | null>;
  featureNames: string[];
  sampleCount: number;
}

export interface InferenceRun {
  runId: string;
  modelId: ModelId;
  datasetId?: DatasetId;
  sampleCount: number;
  status: RunStatus;
  result?: InferenceResult;
  error?: string;
  startedAt?: string;
  completedAt?: string;
}

// -----------------------------------------------------------------------------
// MODULE OVERVIEW
// -----------------------------------------------------------------------------

export interface MLModelsOverview {
  totalModels: number;
  regressionModels: number;
  clusteringModels: number;
  totalTrainingRuns: number;
  recentTrainingRuns: TrainingRun[];
  recentOptimisationRuns: OptimisationRun[];
  recentInferenceRuns: InferenceRun[];
}
