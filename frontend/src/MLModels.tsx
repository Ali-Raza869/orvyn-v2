import { useMemo, useState } from "react";
import {
  Activity,
  Archive,
  ArrowUpDown,
  BrainCircuit,
  Boxes,
  Check,
  CheckCircle2,
  ChevronDown,
  Clock3,
  Database,
  FlaskConical,
  History,
  Layers3,
  Search,
  Settings2,
  SlidersHorizontal,
  Sparkles,
  Workflow,
  X,
} from "lucide-react";
import type { ModelRecord, MLTask } from "./MLModels.types";
import "./MLModels.css";

type MLSection =
  | "Overview"
  | "Model Library"
  | "Train Model"
  | "Optimisation"
  | "Inference";

type WorkspaceDataset = {
  id: string;
  name: string;
  records: number;
  columns: string[];
  previewRows: Record<string, string>[];
  status: "Available" | "Unavailable";
};

type Algorithm = {
  id: string;
  name: string;
  task: MLTask;
  description: string;
};

const sections: {
  name: MLSection;
  description: string;
  icon: typeof BrainCircuit;
}[] = [
  {
    name: "Overview",
    description: "Model activity and performance",
    icon: Activity,
  },
  {
    name: "Model Library",
    description: "Manage trained models",
    icon: Layers3,
  },
  {
    name: "Train Model",
    description: "Configure model training",
    icon: FlaskConical,
  },
  {
    name: "Optimisation",
    description: "Tune model parameters",
    icon: SlidersHorizontal,
  },
  {
    name: "Inference",
    description: "Generate predictions",
    icon: Workflow,
  },
];

const algorithms: Algorithm[] = [
  {
    id: "linear_regression",
    name: "Linear Regression",
    task: "regression",
    description: "Ordinary least-squares regression.",
  },
  {
    id: "polynomial_regression",
    name: "Polynomial Regression",
    task: "regression",
    description: "Regression using polynomial feature relationships.",
  },
  {
    id: "ridge_regression",
    name: "Ridge Regression",
    task: "regression",
    description: "Linear regression with L2 regularisation.",
  },
  {
    id: "lasso_regression",
    name: "Lasso Regression",
    task: "regression",
    description: "Linear regression with L1 regularisation.",
  },
  {
    id: "elastic_net_regression",
    name: "Elastic Net Regression",
    task: "regression",
    description: "Regression combining L1 and L2 regularisation.",
  },
  {
    id: "decision_tree_regression",
    name: "Decision Tree Regression",
    task: "regression",
    description: "Tree-based regression using decision rules.",
  },
  {
    id: "random_forest_regression",
    name: "Random Forest Regression",
    task: "regression",
    description: "Ensemble regression using decision trees.",
  },
  {
    id: "gradient_boosting_regression",
    name: "Gradient Boosting Regression",
    task: "regression",
    description: "Boosted decision-tree regression.",
  },
  {
    id: "kmeans",
    name: "K-Means",
    task: "clustering",
    description: "Centroid-based partitioning into clusters.",
  },
  {
    id: "kmedoids",
    name: "K-Medoids",
    task: "clustering",
    description: "Partitioning around representative observations.",
  },
  {
    id: "hierarchical",
    name: "Hierarchical Clustering",
    task: "clustering",
    description: "Builds a hierarchy of nested clusters.",
  },
  {
    id: "dbscan",
    name: "DBSCAN",
    task: "clustering",
    description: "Density-based clustering with noise detection.",
  },
  {
    id: "hdbscan",
    name: "HDBSCAN",
    task: "clustering",
    description: "Hierarchical density-based clustering.",
  },
  {
    id: "gaussian_mixture",
    name: "Gaussian Mixture Models",
    task: "clustering",
    description: "Probabilistic clustering using Gaussian mixtures.",
  },
  {
    id: "spectral_clustering",
    name: "Spectral Clustering",
    task: "clustering",
    description: "Graph-based clustering using spectral methods.",
  },
];

const sectionDescriptions: Record<MLSection, string> = {
  Overview: "Monitor your machine learning workspace.",
  "Model Library": "Browse and manage your trained models.",
  "Train Model": "Configure a training workflow using a workspace dataset.",
  Optimisation: "Improve model performance through parameter search.",
  Inference: "Generate predictions using trained models.",
};

function MLModels({
  datasets = [],
}: {
  datasets?: WorkspaceDataset[];
}) {
  const [activeSection, setActiveSection] =
    useState<MLSection>("Overview");

  const [models, setModels] = useState<ModelRecord[]>([]);

  const ActiveIcon =
    sections.find((section) => section.name === activeSection)?.icon ??
    BrainCircuit;

  const availableDatasets = datasets.filter(
    (dataset) => dataset.status === "Available",
  );

  return (
    <div className="ml-models">
      <header className="ml-header">
        <div className="ml-header-copy">
          <span className="ml-eyebrow">
            ORVYN WORKSPACE / MACHINE LEARNING
          </span>
          <h1>ML / AI Models</h1>
          <p>
            Develop, train, optimise and manage analytical models
            within your workspace.
          </p>
        </div>

        <div className="ml-header-indicator">
          <BrainCircuit size={19} />
          <span>ML ENGINE</span>
          <span className="ml-status-dot" />
        </div>
      </header>

      <nav className="ml-section-nav" aria-label="ML model sections">
        {sections.map((section) => {
          const Icon = section.icon;
          const isActive = activeSection === section.name;

          return (
            <button
              key={section.name}
              type="button"
              className={`ml-nav-item ${isActive ? "active" : ""}`}
              onClick={() => setActiveSection(section.name)}
              aria-current={isActive ? "page" : undefined}
            >
              <Icon size={17} strokeWidth={1.8} />
              <span>{section.name}</span>
            </button>
          );
        })}
      </nav>

      <main className="ml-section-content">
        {activeSection === "Overview" ? (
          <OverviewSection
            models={models}
            datasets={availableDatasets}
            onNavigate={setActiveSection}
          />
        ) : activeSection === "Model Library" ? (
          <ModelLibrarySection
            models={models}
            onUpdate={setModels}
          />
        ) : activeSection === "Train Model" ? (
          <TrainModelSection datasets={availableDatasets} />
        ) : (
          <SectionPlaceholder
            title={activeSection}
            description={sectionDescriptions[activeSection]}
            icon={ActiveIcon}
          />
        )}
      </main>
    </div>
  );
}

/* =========================================================
   OVERVIEW
========================================================= */

function OverviewSection({
  models,
  datasets,
  onNavigate,
}: {
  models: ModelRecord[];
  datasets: WorkspaceDataset[];
  onNavigate: (section: MLSection) => void;
}) {
  const activeModels = models.filter(
    (model) => model.status === "ready",
  );

  const regressionModels = activeModels.filter(
    (model) => model.task === "regression",
  );

  const clusteringModels = activeModels.filter(
    (model) => model.task === "clustering",
  );

  const metrics = [
    {
      label: "Total models",
      value: activeModels.length,
      detail: "Available trained models",
      icon: Boxes,
    },
    {
      label: "Regression models",
      value: regressionModels.length,
      detail: "Available regression models",
      icon: Activity,
    },
    {
      label: "Clustering models",
      value: clusteringModels.length,
      detail: "Available clustering models",
      icon: Layers3,
    },
    {
      label: "Datasets",
      value: datasets.length,
      detail: "Available workspace datasets",
      icon: Database,
    },
  ];

  return (
    <div className="ml-overview">
      <div className="ml-page-heading">
        <div>
          <span className="ml-eyebrow">WORKSPACE OVERVIEW</span>
          <h2>Model workspace</h2>
          <p>
            A central view of your models, datasets and machine
            learning workflows.
          </p>
        </div>
      </div>

      <section className="ml-metrics-grid">
        {metrics.map((metric) => {
          const Icon = metric.icon;

          return (
            <article className="ml-metric-card" key={metric.label}>
              <div className="ml-metric-top">
                <span>{metric.label}</span>
                <div className="ml-metric-icon">
                  <Icon size={19} strokeWidth={1.7} />
                </div>
              </div>
              <strong>{metric.value}</strong>
              <p>{metric.detail}</p>
            </article>
          );
        })}
      </section>

      <div className="ml-overview-grid">
        <section className="ml-panel ml-activity-panel">
          <div className="ml-panel-heading">
            <div>
              <h3>Recent models</h3>
              <p>Your latest trained models.</p>
            </div>
            <History size={19} />
          </div>

          {activeModels.length === 0 ? (
            <div className="ml-empty-state">
              <div className="ml-empty-icon">
                <Activity size={23} />
              </div>
              <h4>No trained models</h4>
              <p>
                Models will appear here after training has been
                connected and completed successfully.
              </p>
              <button
                type="button"
                onClick={() => onNavigate("Train Model")}
              >
                Configure a model
              </button>
            </div>
          ) : (
            <div className="ml-overview-model-list">
              {activeModels.slice(0, 5).map((model) => (
                <div className="ml-overview-model-row" key={model.modelId}>
                  <div className="ml-overview-model-icon">
                    <BrainCircuit size={17} />
                  </div>
                  <div>
                    <strong>{model.name}</strong>
                    <span>
                      {model.algorithm} · {model.task}
                    </span>
                  </div>
                  <span className="ml-model-status">Ready</span>
                </div>
              ))}
            </div>
          )}
        </section>

        <section className="ml-panel ml-quick-actions">
          <div className="ml-panel-heading">
            <div>
              <h3>Quick actions</h3>
              <p>Start a machine learning workflow.</p>
            </div>
            <Sparkles size={19} />
          </div>

          <button
            type="button"
            className="ml-quick-action"
            onClick={() => onNavigate("Train Model")}
          >
            <div className="ml-quick-action-icon">
              <FlaskConical size={19} />
            </div>
            <div>
              <strong>Train a model</strong>
              <span>Configure a new training run.</span>
            </div>
            <span className="ml-action-arrow">→</span>
          </button>

          <button
            type="button"
            className="ml-quick-action"
            onClick={() => onNavigate("Model Library")}
          >
            <div className="ml-quick-action-icon">
              <Database size={19} />
            </div>
            <div>
              <strong>Explore model library</strong>
              <span>View and manage saved models.</span>
            </div>
            <span className="ml-action-arrow">→</span>
          </button>

          <button
            type="button"
            className="ml-quick-action"
            onClick={() => onNavigate("Optimisation")}
          >
            <div className="ml-quick-action-icon">
              <Settings2 size={19} />
            </div>
            <div>
              <strong>Optimise a model</strong>
              <span>Explore hyperparameter tuning.</span>
            </div>
            <span className="ml-action-arrow">→</span>
          </button>
        </section>
      </div>
    </div>
  );
}

/* =========================================================
   MODEL LIBRARY
========================================================= */

function ModelLibrarySection({
  models,
  onUpdate,
}: {
  models: ModelRecord[];
  onUpdate: React.Dispatch<React.SetStateAction<ModelRecord[]>>;
}) {
  const [search, setSearch] = useState("");
  const [taskFilter, setTaskFilter] = useState<
    "all" | MLTask
  >("all");
  const [statusFilter, setStatusFilter] = useState<
    "all" | "ready" | "archived" | "error"
  >("all");
  const [sortBy, setSortBy] = useState<
    "newest" | "oldest" | "name"
  >("newest");
  const [selectedModel, setSelectedModel] =
    useState<ModelRecord | null>(null);

  const filteredModels = useMemo(() => {
    const query = search.trim().toLowerCase();

    const result = models.filter((model) => {
      const matchesSearch =
        !query ||
        model.name.toLowerCase().includes(query) ||
        model.algorithm.toLowerCase().includes(query) ||
        model.description?.toLowerCase().includes(query);

      const matchesTask =
        taskFilter === "all" || model.task === taskFilter;

      const matchesStatus =
        statusFilter === "all" || model.status === statusFilter;

      return matchesSearch && matchesTask && matchesStatus;
    });

    return result.sort((a, b) => {
      if (sortBy === "name") {
        return a.name.localeCompare(b.name);
      }

      const dateA = new Date(a.createdAt).getTime();
      const dateB = new Date(b.createdAt).getTime();

      return sortBy === "newest"
        ? dateB - dateA
        : dateA - dateB;
    });
  }, [models, search, taskFilter, statusFilter, sortBy]);

  function archiveModel(modelId: string) {
    onUpdate((current) =>
      current.map((model) =>
        model.modelId === modelId
          ? { ...model, status: "archived" }
          : model,
      ),
    );

    setSelectedModel(null);
  }

  function restoreModel(modelId: string) {
    onUpdate((current) =>
      current.map((model) =>
        model.modelId === modelId
          ? { ...model, status: "ready" }
          : model,
      ),
    );

    setSelectedModel(null);
  }

  return (
    <div className="ml-library">
      <div className="ml-page-heading">
        <div>
          <span className="ml-eyebrow">MODEL MANAGEMENT</span>
          <h2>Model library</h2>
          <p>
            Search, inspect and manage your trained machine learning
            models.
          </p>
        </div>

        <div className="ml-library-count">
          <BrainCircuit size={16} />
          {models.length} models
        </div>
      </div>

      <section className="ml-panel ml-library-panel">
        <div className="ml-library-toolbar">
          <label className="ml-search-field">
            <Search size={16} />
            <input
              value={search}
              onChange={(event) => setSearch(event.target.value)}
              placeholder="Search models..."
            />
          </label>

          <label className="ml-filter-control">
            <span>Task</span>
            <select
              value={taskFilter}
              onChange={(event) =>
                setTaskFilter(event.target.value as "all" | MLTask)
              }
            >
              <option value="all">All tasks</option>
              <option value="regression">Regression</option>
              <option value="clustering">Clustering</option>
            </select>
          </label>

          <label className="ml-filter-control">
            <span>Status</span>
            <select
              value={statusFilter}
              onChange={(event) =>
                setStatusFilter(
                  event.target.value as
                    | "all"
                    | "ready"
                    | "archived"
                    | "error",
                )
              }
            >
              <option value="all">All statuses</option>
              <option value="ready">Ready</option>
              <option value="archived">Archived</option>
              <option value="error">Error</option>
            </select>
          </label>

          <label className="ml-filter-control">
            <span>Sort</span>
            <select
              value={sortBy}
              onChange={(event) =>
                setSortBy(
                  event.target.value as "newest" | "oldest" | "name",
                )
              }
            >
              <option value="newest">Newest first</option>
              <option value="oldest">Oldest first</option>
              <option value="name">Name</option>
            </select>
          </label>
        </div>

        {filteredModels.length === 0 ? (
          <div className="ml-library-empty">
            <div className="ml-empty-icon">
              <Layers3 size={23} />
            </div>
            <h3>
              {models.length === 0
                ? "Your model library is empty"
                : "No matching models"}
            </h3>
            <p>
              {models.length === 0
                ? "Successfully trained models will be listed here. Start by configuring a training workflow."
                : "Try changing your search or filter criteria."}
            </p>
            {models.length === 0 && (
              <span className="ml-library-empty-note">
                No sample or placeholder models are being displayed.
              </span>
            )}
          </div>
        ) : (
          <div className="ml-table-wrap">
            <table className="ml-model-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Algorithm</th>
                  <th>Task</th>
                  <th>Dataset</th>
                  <th>Created</th>
                  <th>Status</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {filteredModels.map((model) => (
                  <tr key={model.modelId}>
                    <td>
                      <button
                        className="ml-model-name-button"
                        type="button"
                        onClick={() => setSelectedModel(model)}
                      >
                        <span className="ml-table-model-icon">
                          <BrainCircuit size={16} />
                        </span>
                        <span>{model.name}</span>
                      </button>
                    </td>
                    <td>{model.algorithm}</td>
                    <td>
                      <span className="ml-task-tag">
                        {model.task}
                      </span>
                    </td>
                    <td>{model.datasetId ?? "—"}</td>
                    <td>{formatDate(model.createdAt)}</td>
                    <td>
                      <span
                        className={`ml-status-tag ${model.status}`}
                      >
                        {model.status}
                      </span>
                    </td>
                    <td>
                      <button
                        className="ml-table-action"
                        type="button"
                        onClick={() => setSelectedModel(model)}
                        aria-label={`View ${model.name}`}
                      >
                        <ChevronDown size={16} />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        <div className="ml-library-footer">
          <span>
            Showing {filteredModels.length} of {models.length} models
          </span>
          <span>
            <ArrowUpDown size={13} />
            Workspace model records
          </span>
        </div>
      </section>

      {selectedModel && (
        <div
          className="ml-modal-backdrop"
          role="presentation"
          onMouseDown={(event) => {
            if (event.target === event.currentTarget) {
              setSelectedModel(null);
            }
          }}
        >
          <section
            className="ml-model-detail-modal"
            role="dialog"
            aria-modal="true"
            aria-labelledby="ml-model-detail-title"
          >
            <div className="ml-modal-heading">
              <div>
                <span className="ml-eyebrow">MODEL DETAILS</span>
                <h3 id="ml-model-detail-title">
                  {selectedModel.name}
                </h3>
              </div>
              <button
                type="button"
                className="ml-modal-close"
                onClick={() => setSelectedModel(null)}
                aria-label="Close details"
              >
                <X size={18} />
              </button>
            </div>

            <div className="ml-detail-grid">
              <DetailItem
                label="Algorithm"
                value={selectedModel.algorithm}
              />
              <DetailItem
                label="Task"
                value={selectedModel.task}
              />
              <DetailItem
                label="Status"
                value={selectedModel.status}
              />
              <DetailItem
                label="Created"
                value={formatDate(selectedModel.createdAt)}
              />
              <DetailItem
                label="Dataset ID"
                value={selectedModel.datasetId ?? "Not specified"}
              />
              <DetailItem
                label="Model ID"
                value={selectedModel.modelId}
              />
            </div>

            {selectedModel.description && (
              <div className="ml-detail-description">
                <span>Description</span>
                <p>{selectedModel.description}</p>
              </div>
            )}

            <div className="ml-detail-description">
              <span>Features</span>
              <p>
                {selectedModel.featureNames.join(", ") || "None recorded"}
              </p>
            </div>

            {selectedModel.targetColumn && (
              <div className="ml-detail-description">
                <span>Target column</span>
                <p>{selectedModel.targetColumn}</p>
              </div>
            )}

            <div className="ml-detail-description">
              <span>Parameters</span>
              <pre>
                {JSON.stringify(selectedModel.parameters, null, 2)}
              </pre>
            </div>

            {selectedModel.metrics &&
              Object.keys(selectedModel.metrics).length > 0 && (
                <div className="ml-detail-description">
                  <span>Metrics</span>
                  <div className="ml-detail-metrics">
                    {Object.entries(selectedModel.metrics).map(
                      ([key, value]) => (
                        <div key={key}>
                          <span>{key}</span>
                          <strong>{formatMetric(value)}</strong>
                        </div>
                      ),
                    )}
                  </div>
                </div>
              )}

            <div className="ml-modal-actions">
              {selectedModel.status === "archived" ? (
                <button
                  type="button"
                  className="ml-primary-button"
                  onClick={() => restoreModel(selectedModel.modelId)}
                >
                  <Check size={15} /> Restore model
                </button>
              ) : (
                <button
                  type="button"
                  className="ml-secondary-button"
                  onClick={() => archiveModel(selectedModel.modelId)}
                >
                  <Archive size={15} /> Archive model
                </button>
              )}
            </div>
          </section>
        </div>
      )}
    </div>
  );
}

/* =========================================================
   TRAIN MODEL
========================================================= */

function TrainModelSection({
  datasets,
}: {
  datasets: WorkspaceDataset[];
}) {
  const [task, setTask] = useState<MLTask>("regression");
  const [datasetId, setDatasetId] = useState("");
  const [algorithm, setAlgorithm] = useState("linear_regression");
  const [features, setFeatures] = useState<string[]>([]);
  const [targetColumn, setTargetColumn] = useState("");
  const [testSize, setTestSize] = useState(0.2);
  const [randomState, setRandomState] = useState("42");
  const [modelName, setModelName] = useState("");
  const [parameters, setParameters] = useState("{}");
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [configurationReady, setConfigurationReady] = useState(false);
  const [validationError, setValidationError] = useState("");

  const selectedDataset =
    datasets.find((dataset) => dataset.id === datasetId) ?? null;

  const taskAlgorithms = algorithms.filter(
    (item) => item.task === task,
  );

  const selectedAlgorithm =
    taskAlgorithms.find((item) => item.id === algorithm) ??
    taskAlgorithms[0];

  function changeTask(nextTask: MLTask) {
    setTask(nextTask);
    setAlgorithm(
      algorithms.find((item) => item.task === nextTask)?.id ?? "",
    );
    setFeatures([]);
    setTargetColumn("");
    setConfigurationReady(false);
    setValidationError("");
  }

  function changeDataset(nextId: string) {
    setDatasetId(nextId);
    setFeatures([]);
    setTargetColumn("");
    setConfigurationReady(false);
    setValidationError("");
  }

  function toggleFeature(column: string) {
    setFeatures((current) =>
      current.includes(column)
        ? current.filter((item) => item !== column)
        : [...current, column],
    );
    setConfigurationReady(false);
  }

  function validateConfiguration() {
    setValidationError("");
    setConfigurationReady(false);

    if (!selectedDataset) {
      setValidationError("Select an available dataset first.");
      return;
    }

    if (!selectedAlgorithm) {
      setValidationError("Select a supported algorithm.");
      return;
    }

    if (features.length === 0) {
      setValidationError("Select at least one feature column.");
      return;
    }

    if (task === "regression" && !targetColumn) {
      setValidationError("Select a target column for regression.");
      return;
    }

    if (task === "regression" && features.includes(targetColumn)) {
      setValidationError(
        "The target column cannot also be selected as a feature.",
      );
      return;
    }

    let parsedParameters: Record<string, unknown>;

    try {
      const parsed: unknown = JSON.parse(parameters);
      if (
        parsed === null ||
        Array.isArray(parsed) ||
        typeof parsed !== "object"
      ) {
        throw new Error("Parameters must be a JSON object.");
      }
      parsedParameters = parsed as Record<string, unknown>;
    } catch {
      setValidationError(
        "Model parameters must be a valid JSON object.",
      );
      return;
    }

    if (
      !Number.isFinite(Number(randomState)) ||
      randomState.trim() === ""
    ) {
      setValidationError("Random state must be a valid number.");
      return;
    }

    if (task === "regression" && (testSize <= 0 || testSize >= 1)) {
      setValidationError("Test split must be between 1% and 99%.");
      return;
    }

    // Keep the validated configuration available for the review panel.
    void parsedParameters;
    setConfigurationReady(true);
  }

  return (
    <div className="ml-train">
      <div className="ml-page-heading">
        <div>
          <span className="ml-eyebrow">MODEL DEVELOPMENT</span>
          <h2>Train a model</h2>
          <p>
            Select a workspace dataset, define the learning task and
            configure your model.
          </p>
        </div>
        <div className="ml-train-heading-icon">
          <FlaskConical size={20} />
        </div>
      </div>

      <div className="ml-train-layout">
        <div className="ml-train-main">
          <section className="ml-panel ml-train-panel">
            <div className="ml-train-section-heading">
              <div className="ml-step-number">01</div>
              <div>
                <h3>Learning task</h3>
                <p>Choose the type of machine learning workflow.</p>
              </div>
            </div>

            <div className="ml-task-options">
              <button
                type="button"
                className={`ml-task-option ${
                  task === "regression" ? "selected" : ""
                }`}
                onClick={() => changeTask("regression")}
              >
                <div className="ml-task-option-icon">
                  <Activity size={20} />
                </div>
                <div>
                  <strong>Regression</strong>
                  <span>
                    Predict a continuous numerical value.
                  </span>
                </div>
                {task === "regression" && (
                  <CheckCircle2 size={18} />
                )}
              </button>

              <button
                type="button"
                className={`ml-task-option ${
                  task === "clustering" ? "selected" : ""
                }`}
                onClick={() => changeTask("clustering")}
              >
                <div className="ml-task-option-icon">
                  <Layers3 size={20} />
                </div>
                <div>
                  <strong>Clustering</strong>
                  <span>
                    Identify groups and patterns in observations.
                  </span>
                </div>
                {task === "clustering" && (
                  <CheckCircle2 size={18} />
                )}
              </button>
            </div>
          </section>

          <section className="ml-panel ml-train-panel">
            <div className="ml-train-section-heading">
              <div className="ml-step-number">02</div>
              <div>
                <h3>Dataset selection</h3>
                <p>
                  Choose an available dataset from your workspace.
                </p>
              </div>
            </div>

            {datasets.length === 0 ? (
              <div className="ml-train-no-datasets">
                <Database size={22} />
                <div>
                  <strong>No available datasets</strong>
                  <p>
                    Import a dataset in the Datasets workspace before
                    configuring a training workflow.
                  </p>
                </div>
              </div>
            ) : (
              <>
                <label className="ml-form-field">
                  <span>Source dataset</span>
                  <select
                    value={datasetId}
                    onChange={(event) =>
                      changeDataset(event.target.value)
                    }
                  >
                    <option value="">Select a dataset</option>
                    {datasets.map((dataset) => (
                      <option key={dataset.id} value={dataset.id}>
                        {dataset.name} · {dataset.records.toLocaleString()} records
                      </option>
                    ))}
                  </select>
                </label>

                {selectedDataset && (
                  <div className="ml-dataset-summary">
                    <div className="ml-dataset-summary-icon">
                      <Database size={18} />
                    </div>
                    <div>
                      <strong>{selectedDataset.name}</strong>
                      <span>
                        {selectedDataset.records.toLocaleString()} records
                        {" · "}
                        {selectedDataset.columns.length} columns
                      </span>
                    </div>
                    <span className="ml-status-tag ready">Available</span>
                  </div>
                )}
              </>
            )}
          </section>

          <section className="ml-panel ml-train-panel">
            <div className="ml-train-section-heading">
              <div className="ml-step-number">03</div>
              <div>
                <h3>Algorithm</h3>
                <p>
                  Select an algorithm compatible with your learning task.
                </p>
              </div>
            </div>

            <label className="ml-form-field">
              <span>Model algorithm</span>
              <select
                value={algorithm}
                onChange={(event) => {
                  setAlgorithm(event.target.value);
                  setConfigurationReady(false);
                }}
              >
                {taskAlgorithms.map((item) => (
                  <option key={item.id} value={item.id}>
                    {item.name}
                  </option>
                ))}
              </select>
            </label>

            {selectedAlgorithm && (
              <div className="ml-algorithm-description">
                <BrainCircuit size={17} />
                <span>{selectedAlgorithm.description}</span>
              </div>
            )}
          </section>

          <section className="ml-panel ml-train-panel">
            <div className="ml-train-section-heading">
              <div className="ml-step-number">04</div>
              <div>
                <h3>Feature configuration</h3>
                <p>
                  Define the columns used by the selected algorithm.
                </p>
              </div>
            </div>

            {!selectedDataset ? (
              <div className="ml-inline-notice">
                Select a dataset to configure its columns.
              </div>
            ) : (
              <>
                <div className="ml-feature-header">
                  <span>Available columns</span>
                  <span>{features.length} selected</span>
                </div>

                <div className="ml-feature-list">
                  {selectedDataset.columns.map((column) => {
                    const isTarget = column === targetColumn;
                    const checked = features.includes(column);

                    return (
                      <label
                        className={`ml-feature-option ${
                          isTarget ? "is-target" : ""
                        }`}
                        key={column}
                      >
                        <input
                          type="checkbox"
                          checked={checked}
                          disabled={isTarget}
                          onChange={() => toggleFeature(column)}
                        />
                        <span className="ml-feature-checkbox">
                          {checked && <Check size={12} />}
                        </span>
                        <span>{column}</span>
                        {isTarget && (
                          <small>Target column</small>
                        )}
                      </label>
                    );
                  })}
                </div>

                {task === "regression" && (
                  <label className="ml-form-field ml-target-field">
                    <span>Target column</span>
                    <select
                      value={targetColumn}
                      onChange={(event) => {
                        const nextTarget = event.target.value;
                        setTargetColumn(nextTarget);
                        setFeatures((current) =>
                          current.filter(
                            (feature) => feature !== nextTarget,
                          ),
                        );
                        setConfigurationReady(false);
                      }}
                    >
                      <option value="">Select target column</option>
                      {selectedDataset.columns.map((column) => (
                        <option key={column} value={column}>
                          {column}
                        </option>
                      ))}
                    </select>
                    <small>
                      The target is the numerical value the regression
                      model will learn to predict.
                    </small>
                  </label>
                )}
              </>
            )}
          </section>

          <section className="ml-panel ml-train-panel">
            <div className="ml-train-section-heading">
              <div className="ml-step-number">05</div>
              <div>
                <h3>Training settings</h3>
                <p>
                  Configure the training and evaluation parameters.
                </p>
              </div>
            </div>

            {task === "regression" && (
              <label className="ml-form-field">
                <span>
                  Test split
                  <strong>{Math.round(testSize * 100)}%</strong>
                </span>
                <input
                  className="ml-range-input"
                  type="range"
                  min="0.1"
                  max="0.4"
                  step="0.05"
                  value={testSize}
                  onChange={(event) => {
                    setTestSize(Number(event.target.value));
                    setConfigurationReady(false);
                  }}
                />
                <small>
                  {Math.round((1 - testSize) * 100)}% training data
                  {" · "}
                  {Math.round(testSize * 100)}% testing data
                </small>
              </label>
            )}

            <label className="ml-form-field">
              <span>Random state</span>
              <input
                type="number"
                value={randomState}
                onChange={(event) => {
                  setRandomState(event.target.value);
                  setConfigurationReady(false);
                }}
              />
              <small>
                A fixed random state helps make supported operations
                reproducible.
              </small>
            </label>
          </section>

          <section className="ml-panel ml-train-panel">
            <button
              type="button"
              className="ml-advanced-toggle"
              onClick={() => setShowAdvanced((current) => !current)}
            >
              <div>
                <Settings2 size={17} />
                <span>Advanced model parameters</span>
              </div>
              <ChevronDown
                size={17}
                className={showAdvanced ? "rotated" : ""}
              />
            </button>

            {showAdvanced && (
              <div className="ml-advanced-content">
                <label className="ml-form-field">
                  <span>Model name</span>
                  <input
                    value={modelName}
                    onChange={(event) => {
                      setModelName(event.target.value);
                      setConfigurationReady(false);
                    }}
                    placeholder="Optional model name"
                  />
                </label>

                <label className="ml-form-field">
                  <span>Model parameters (JSON)</span>
                  <textarea
                    value={parameters}
                    onChange={(event) => {
                      setParameters(event.target.value);
                      setConfigurationReady(false);
                    }}
                    spellCheck={false}
                    rows={6}
                  />
                  <small>
                    Supply parameters supported by the selected
                    algorithm. An empty object uses backend defaults.
                  </small>
                </label>
              </div>
            )}
          </section>

          {validationError && (
            <div className="ml-validation-error">
              <X size={16} />
              {validationError}
            </div>
          )}

          {configurationReady && (
            <div className="ml-validation-success">
              <CheckCircle2 size={17} />
              <div>
                <strong>Configuration validated</strong>
                <span>
                  The selected dataset and training settings have
                  passed the frontend configuration checks.
                </span>
              </div>
            </div>
          )}

          <div className="ml-train-submit-row">
            <button
              type="button"
              className="ml-primary-button"
              disabled={!selectedDataset}
              onClick={validateConfiguration}
            >
              <CheckCircle2 size={16} />
              Validate configuration
            </button>
          </div>
        </div>

        <aside className="ml-train-sidebar">
          <section className="ml-panel ml-config-summary">
            <div className="ml-panel-heading">
              <div>
                <h3>Configuration summary</h3>
                <p>Current training setup.</p>
              </div>
              <FlaskConical size={18} />
            </div>

            <div className="ml-summary-item">
              <span>Learning task</span>
              <strong>
                {task === "regression" ? "Regression" : "Clustering"}
              </strong>
            </div>

            <div className="ml-summary-item">
              <span>Dataset</span>
              <strong>{selectedDataset?.name ?? "Not selected"}</strong>
            </div>

            <div className="ml-summary-item">
              <span>Algorithm</span>
              <strong>{selectedAlgorithm?.name ?? "Not selected"}</strong>
            </div>

            <div className="ml-summary-item">
              <span>Features</span>
              <strong>{features.length} selected</strong>
            </div>

            {task === "regression" && (
              <div className="ml-summary-item">
                <span>Target</span>
                <strong>{targetColumn || "Not selected"}</strong>
              </div>
            )}

            {task === "regression" && (
              <div className="ml-summary-item">
                <span>Test split</span>
                <strong>{Math.round(testSize * 100)}%</strong>
              </div>
            )}

            <div className="ml-summary-item">
              <span>Random state</span>
              <strong>{randomState || "Not set"}</strong>
            </div>

            <div className="ml-summary-divider" />

            <div className="ml-summary-readiness">
              <span
                className={`ml-readiness-dot ${
                  configurationReady ? "ready" : ""
                }`}
              />
              <span>
                {configurationReady
                  ? "Configuration validated"
                  : "Configuration not yet validated"}
              </span>
            </div>
          </section>

          <section className="ml-panel ml-training-note">
            <div className="ml-training-note-icon">
              <Clock3 size={18} />
            </div>
            <h3>Training execution</h3>
            <p>
              This screen currently builds and validates the training
              configuration. Executing a training run and saving the
              resulting model will be connected through the service
              layer.
            </p>
          </section>
        </aside>
      </div>
    </div>
  );
}

/* =========================================================
   SHARED COMPONENTS
========================================================= */

function DetailItem({
  label,
  value,
}: {
  label: string;
  value: string;
}) {
  return (
    <div className="ml-detail-item">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function SectionPlaceholder({
  title,
  description,
  icon: Icon,
}: {
  title: string;
  description: string;
  icon: typeof BrainCircuit;
}) {
  return (
    <section className="ml-section-placeholder">
      <div className="ml-placeholder-icon">
        <Icon size={25} strokeWidth={1.6} />
      </div>
      <span className="ml-eyebrow">ML / AI MODELS</span>
      <h2>{title}</h2>
      <p>{description}</p>
      <span className="ml-placeholder-note">
        This workspace section is being developed.
      </span>
    </section>
  );
}

function formatDate(value: string) {
  if (!value) return "—";

  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "—";

  return new Intl.DateTimeFormat("en", {
    day: "numeric",
    month: "short",
    year: "numeric",
  }).format(date);
}

function formatMetric(value: number) {
  return Number.isFinite(value) ? value.toFixed(4) : "—";
}

export default MLModels;