
import { useState } from "react";
import {
  Activity,
  BrainCircuit,
  Boxes,
  ChartNoAxesCombined,
  Database,
  FlaskConical,
  History,
  Layers3,
  Settings2,
  SlidersHorizontal,
  Sparkles,
  Workflow,
} from "lucide-react";
import "./MLModels.css";

type MLSection =
  | "Overview"
  | "Model Library"
  | "Train Model"
  | "Optimisation"
  | "Inference";

const sections: {
  name: MLSection;
  description: string;
  icon: typeof BrainCircuit;
}[] = [
  {
    name: "Overview",
    description: "Model activity and performance",
    icon: ChartNoAxesCombined,
  },
  {
    name: "Model Library",
    description: "Manage trained models",
    icon: Layers3,
  },
  {
    name: "Train Model",
    description: "Configure and train models",
    icon: FlaskConical,
  },
  {
    name: "Optimisation",
    description: "Tune model parameters",
    icon: SlidersHorizontal,
  },
  {
    name: "Inference",
    description: "Generate model predictions",
    icon: Workflow,
  },
];

const sectionDescriptions: Record<MLSection, string> = {
  Overview:
    "Monitor your machine learning workspace, model activity and performance.",
  "Model Library":
    "Browse, organise and manage your trained regression and clustering models.",
  "Train Model":
    "Configure datasets, select algorithms and train machine learning models.",
  Optimisation:
    "Improve model performance through systematic hyperparameter search.",
  Inference:
    "Apply supported trained models to new observations and generate results.",
};

function MLModels() {
  const [activeSection, setActiveSection] =
    useState<MLSection>("Overview");

  const ActiveIcon =
    sections.find((section) => section.name === activeSection)?.icon ??
    BrainCircuit;

  return (
    <div className="ml-models">
      <header className="ml-header">
        <div className="ml-header-copy">
          <span className="ml-eyebrow">ORVYN WORKSPACE / MACHINE LEARNING</span>
          <h1>ML / AI Models</h1>
          <p>
            Develop, train, optimise and deploy analytical models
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
          <OverviewSection onNavigate={setActiveSection} />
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

function OverviewSection({
  onNavigate,
}: {
  onNavigate: (section: MLSection) => void;
}) {
  const metrics = [
    {
      label: "Total models",
      value: "0",
      detail: "No trained models yet",
      icon: Boxes,
    },
    {
      label: "Regression models",
      value: "0",
      detail: "Trained regression models",
      icon: ChartNoAxesCombined,
    },
    {
      label: "Clustering models",
      value: "0",
      detail: "Trained clustering models",
      icon: Layers3,
    },
    {
      label: "Training runs",
      value: "0",
      detail: "Total training executions",
      icon: Activity,
    },
  ];

  return (
    <div className="ml-overview">
      <div className="ml-page-heading">
        <div>
          <span className="ml-eyebrow">WORKSPACE OVERVIEW</span>
          <h2>Model workspace</h2>
          <p>
            A central view of your models, training activity and
            machine learning workflows.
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
              <h3>Recent activity</h3>
              <p>Your latest machine learning operations.</p>
            </div>
            <History size={19} />
          </div>

          <div className="ml-empty-state">
            <div className="ml-empty-icon">
              <Activity size={23} />
            </div>
            <h4>No activity recorded</h4>
            <p>
              Training, optimisation and inference activity will
              appear here once you begin working with models.
            </p>
            <button
              type="button"
              onClick={() => onNavigate("Train Model")}
            >
              Start training
            </button>
          </div>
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

export default MLModels;
