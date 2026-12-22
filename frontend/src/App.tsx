import { useMemo, useRef, useState } from "react";
import type { ChangeEvent } from "react";
import type { LucideIcon } from "lucide-react";
import {
  Activity, ArrowLeft, ArrowRight, ArrowUpRight, BarChart3, BrainCircuit,
  Check, ChevronDown, ChevronsLeft, ChevronsRight, Clock3, Database,
  FileJson, FileSpreadsheet, FolderKanban, HardDrive,
  LayoutDashboard, Lightbulb, LineChart, List, MoreHorizontal, Plus,
  Search, Settings, Sparkles, Table2, Trash2, Upload, Users, Workflow, X,
} from "lucide-react";
import Analysis from "./Analysis";
import type { AnalysisDataset } from "./Analysis";
import MLModels from "./MLModels";
import Visualisations from "./Visualisations";
import type {
  VisualisationRecord,
  VisualisationDataset,
  VisualisationProject,
  VisualisationAnalysis,
} from "./Visualisations";
import "./App.css";
import "./Projects.css";
import "./Datasets.css";
import "./Analysis.css";

import "./Visualisations.css";

/* =========================================================
   CORE TYPES
========================================================= */

type NavigationItem = { label: string; icon: LucideIcon };
type NavigationGroup = { label: string; items: NavigationItem[] };
type ProjectStatus = "Active" | "On hold" | "Archived";

type Project = {
  id: string;
  name: string;
  description: string;
  status: ProjectStatus;
  createdAt: string;
  updatedAt: string;
  datasets: string[];
  analyses: number;
  models: number;
  members: string[];
};

type DatasetStatus = "Available" | "Unavailable";

type Dataset = {
  id: string;
  name: string;
  fileName: string;
  format: "CSV" | "JSON";
  sizeBytes: number;
  records: number;
  columns: string[];
  previewRows: Record<string, string>[];
  status: DatasetStatus;
  createdAt: string;
  updatedAt: string;
};

const navigationGroups: NavigationGroup[] = [
  {
    label: "WORKSPACE",
    items: [
      { label: "Overview", icon: LayoutDashboard },
      { label: "Projects", icon: FolderKanban },
      { label: "Datasets", icon: Database },
    ],
  },
  {
    label: "ANALYTICS",
    items: [
      { label: "Analysis", icon: LineChart },
      { label: "ML / AI Models", icon: BrainCircuit },
      { label: "Visualisations", icon: BarChart3 },
      { label: "Insights", icon: Lightbulb },
    ],
  },
  { label: "ORGANISATION", items: [{ label: "Teams", icon: Users }] },
  { label: "PREFERENCES", items: [{ label: "Settings", icon: Settings }] },
];

const metrics: { label: string; description: string; icon: LucideIcon }[] = [
  { label: "Projects", description: "Analytical projects in this workspace", icon: FolderKanban },
  { label: "Datasets", description: "Available data resources", icon: Database },
  { label: "Analyses", description: "Statistical and analytical operations", icon: LineChart },
  { label: "Models", description: "Created and trained models", icon: BrainCircuit },
];

const projectSections = [
  { label: "Overview", icon: LayoutDashboard },
  { label: "Datasets", icon: Database },
  { label: "Analyses", icon: LineChart },
  { label: "ML / AI Models", icon: BrainCircuit },
  { label: "Visualisations", icon: BarChart3 },
  { label: "Dashboards", icon: Table2 },
  { label: "Activity", icon: Activity },
  { label: "Settings", icon: Settings },
] as const;

type ProjectSection = (typeof projectSections)[number]["label"];

const datasetSections = [
  { label: "Overview", icon: LayoutDashboard },
  { label: "Data Preview", icon: Table2 },
  { label: "Analysis", icon: LineChart },
  { label: "ML / AI Models", icon: BrainCircuit },
  { label: "Visualisations", icon: BarChart3 },
  { label: "Versions", icon: Clock3 },
  { label: "Settings", icon: Settings },
] as const;

type DatasetSection = (typeof datasetSections)[number]["label"];

/* =========================================================
   APPLICATION
========================================================= */

function App() {
  const [activePage, setActivePage] = useState("Overview");
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);

  const [projects, setProjects] = useState<Project[]>([]);
  const [selectedProjectId, setSelectedProjectId] = useState<string | null>(null);
  const [projectSection, setProjectSection] = useState<ProjectSection>("Overview");
  const [createOpen, setCreateOpen] = useState(false);

  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [selectedDatasetId, setSelectedDatasetId] = useState<string | null>(null);
  const [datasetSection, setDatasetSection] = useState<DatasetSection>("Overview");
  const [importOpen, setImportOpen] = useState(false);

  // Analysis resources are independent workspace resources.
  const [analyses, setAnalyses] = useState<any[]>([]);

  // Visualisations are independent, reusable workspace resources.
  const [visualisations, setVisualisations] = useState<VisualisationRecord[]>([]);

  const selectedProject =
    projects.find((project) => project.id === selectedProjectId) ?? null;

  const selectedDataset =
    datasets.find((dataset) => dataset.id === selectedDatasetId) ?? null;

  function navigate(page: string) {
    setActivePage(page);
    setSelectedProjectId(null);
    setSelectedDatasetId(null);
  }

  function openProject(projectId: string) {
    setSelectedProjectId(projectId);
    setSelectedDatasetId(null);
    setProjectSection("Overview");
    setActivePage("Projects");
  }

  function openDataset(datasetId: string) {
    setSelectedDatasetId(datasetId);
    setSelectedProjectId(null);
    setDatasetSection("Overview");
    setActivePage("Datasets");
  }

  function createProject(name: string, description: string) {
    const now = new Date().toISOString();

    const project: Project = {
      id: `project-${Date.now()}`,
      name: name.trim(),
      description: description.trim(),
      status: "Active",
      createdAt: now,
      updatedAt: now,
      datasets: [],
      analyses: 0,
      models: 0,
      members: ["AR"],
    };

    setProjects((current) => [project, ...current]);
    setCreateOpen(false);
    openProject(project.id);
  }

  function updateProject(updated: Project) {
    setProjects((current) =>
      current.map((project) =>
        project.id === updated.id ? updated : project,
      ),
    );
  }

  function createDataset(dataset: Dataset) {
    setDatasets((current) => [dataset, ...current]);
    setImportOpen(false);
    openDataset(dataset.id);
  }

  function updateDataset(updated: Dataset) {
    setDatasets((current) =>
      current.map((dataset) =>
        dataset.id === updated.id ? updated : dataset,
      ),
    );
  }

  function deleteDataset(datasetId: string) {
    setDatasets((current) =>
      current.filter((dataset) => dataset.id !== datasetId),
    );

    setProjects((current) =>
      current.map((project) => ({
        ...project,
        datasets: project.datasets.filter((id) => id !== datasetId),
      })),
    );

    setAnalyses((current) =>
      current.map((analysis) => ({
        ...analysis,
        datasets: (analysis.datasets ?? []).filter(
          (dataset: AnalysisDataset | string) =>
            typeof dataset === "string"
              ? dataset !== datasetId
              : dataset.id !== datasetId,
        ),
      })),
    );

    // Remove only the deleted dataset association.
    // The visualisation itself remains available.
    setVisualisations((current) =>
      current.map((visualisation) => {
        const remainingDatasetIds = visualisation.datasetIds.filter(
          (id) => id !== datasetId,
        );

        return {
          ...visualisation,
          datasetIds: remainingDatasetIds,
          sourceDatasetId:
            visualisation.sourceDatasetId === datasetId
              ? remainingDatasetIds[0]
              : visualisation.sourceDatasetId,
        };
      }),
    );

    setSelectedDatasetId(null);
    setActivePage("Datasets");
  }

  /* -------------------------
     ANALYSIS RESOURCE HANDLERS
  ------------------------- */

  function createAnalysis(analysis: any) {
    setAnalyses((current) => [analysis, ...current]);

    if (analysis.projectId) {
      setProjects((current) =>
        current.map((project) =>
          project.id === analysis.projectId
            ? {
                ...project,
                analyses: project.analyses + 1,
                updatedAt: new Date().toISOString(),
              }
            : project,
        ),
      );
    }
  }

  function updateAnalysis(updated: any) {
    setAnalyses((current) => {
      const previous = current.find(
        (analysis) => analysis.id === updated.id,
      );

      if (previous?.projectId !== updated.projectId) {
        setProjects((projectsCurrent) =>
          projectsCurrent.map((project) => {
            if (project.id === previous?.projectId) {
              return {
                ...project,
                analyses: Math.max(0, project.analyses - 1),
                updatedAt: new Date().toISOString(),
              };
            }

            if (project.id === updated.projectId) {
              return {
                ...project,
                analyses: project.analyses + 1,
                updatedAt: new Date().toISOString(),
              };
            }

            return project;
          }),
        );
      }

      return current.map((analysis) =>
        analysis.id === updated.id ? updated : analysis,
      );
    });
  }

  function deleteAnalysis(analysisId: string) {
    const existing = analyses.find(
      (analysis) => analysis.id === analysisId,
    );

    setAnalyses((current) =>
      current.filter((analysis) => analysis.id !== analysisId),
    );

    // Remove the deleted analysis association without deleting
    // any visualisation that referenced it.
    setVisualisations((current) =>
      current.map((visualisation) => ({
        ...visualisation,
        analysisIds: visualisation.analysisIds.filter(
          (id) => id !== analysisId,
        ),
      })),
    );

    if (existing?.projectId) {
      setProjects((current) =>
        current.map((project) =>
          project.id === existing.projectId
            ? {
                ...project,
                analyses: Math.max(0, project.analyses - 1),
                updatedAt: new Date().toISOString(),
              }
            : project,
        ),
      );
    }
  }

  /* -------------------------
     VISUALISATION RESOURCE HANDLERS
  ------------------------- */

  function createVisualisation(visualisation: VisualisationRecord) {
    setVisualisations((current) => [visualisation, ...current]);
  }

  function updateVisualisation(updated: VisualisationRecord) {
    setVisualisations((current) =>
      current.map((visualisation) =>
        visualisation.id === updated.id ? updated : visualisation,
      ),
    );
  }

  function deleteVisualisation(visualisationId: string) {
    setVisualisations((current) =>
      current.filter(
        (visualisation) => visualisation.id !== visualisationId,
      ),
    );
  }

  /* -------------------------
     RESOURCE MAPPINGS
  ------------------------- */

  const visualisationDatasets: VisualisationDataset[] = datasets.map(
    (dataset) => ({
      id: dataset.id,
      name: dataset.name,
      format: dataset.format,
      records: dataset.records,
      columns: dataset.columns,
      previewRows: dataset.previewRows,
    }),
  );

  const visualisationProjects: VisualisationProject[] = projects.map(
    (project) => ({
      id: project.id,
      name: project.name,
    }),
  );

  const visualisationAnalyses: VisualisationAnalysis[] = analyses.map(
    (analysis) => ({
      id: analysis.id,
      name: analysis.name,
    }),
  );

  const breadcrumb = selectedProject
    ? `Projects / ${selectedProject.name} / ${projectSection}`
    : selectedDataset
      ? `Datasets / ${selectedDataset.name} / ${datasetSection}`
      : `Workspace / ${activePage}`;

  return (
    <div className={`app-shell ${sidebarCollapsed ? "sidebar-collapsed" : ""}`}>
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-symbol">
            <Activity size={23} strokeWidth={1.8} />
          </div>

          {!sidebarCollapsed && (
            <div className="brand-copy">
              <span className="brand-name">ORVYN</span>
              <span className="brand-subtitle">BY NEXORA</span>
            </div>
          )}
        </div>

        <button
          className="workspace-selector"
          type="button"
          title="Current workspace"
        >
          <div className="workspace-avatar">P</div>
          {!sidebarCollapsed && (
            <>
              <div className="workspace-info">
                <span className="workspace-name">Personal Workspace</span>
                <span className="workspace-type">Personal workspace</span>
              </div>
              <ChevronDown size={15} className="workspace-chevron" />
            </>
          )}
        </button>

        <nav className="sidebar-navigation">
          {navigationGroups.map((group) => (
            <div className="navigation-group" key={group.label}>
              {!sidebarCollapsed && (
                <span className="navigation-label">{group.label}</span>
              )}

              {group.items.map((item) => {
                const Icon = item.icon;
                const isActive = selectedProject
                  ? item.label === "Projects"
                  : selectedDataset
                    ? item.label === "Datasets"
                    : activePage === item.label;

                return (
                  <button
                    key={item.label}
                    type="button"
                    className={`navigation-item ${isActive ? "active" : ""}`}
                    onClick={() => navigate(item.label)}
                    title={sidebarCollapsed ? item.label : undefined}
                    aria-current={isActive ? "page" : undefined}
                  >
                    <Icon size={18} strokeWidth={1.8} />
                    {!sidebarCollapsed && <span>{item.label}</span>}
                  </button>
                );
              })}
            </div>
          ))}
        </nav>

        <div className="sidebar-footer">
          {!sidebarCollapsed && (
            <div className="sidebar-version">
              <span>ORVYN</span>
              <span>VERSION 2.0.0</span>
            </div>
          )}

          <button
            className="collapse-button"
            type="button"
            onClick={() =>
              setSidebarCollapsed((current) => !current)
            }
            aria-label={
              sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"
            }
            title={
              sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"
            }
          >
            {sidebarCollapsed
              ? <ChevronsRight size={18} />
              : <ChevronsLeft size={18} />}
          </button>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="breadcrumb">
            {breadcrumb.split(" / ").map((part, index, all) => (
              <span key={`${part}-${index}`}>
                {index > 0 && (
                  <span className="breadcrumb-separator">/</span>
                )}
                {index === all.length - 1
                  ? <strong>{part}</strong>
                  : <span>{part}</span>}
              </span>
            ))}
          </div>

          <div className="topbar-actions">
            <label className="global-search">
              <Search size={17} />
              <input
                type="search"
                placeholder="Search workspace..."
                aria-label="Search workspace"
              />
              <kbd>Ctrl K</kbd>
            </label>

            <div className="topbar-divider" />

            <button className="account-control" type="button">
              <div className="account-avatar">AR</div>
              <div className="account-details">
                <span className="account-name">Account</span>
                <span className="account-role">Workspace owner</span>
              </div>
              <ChevronDown size={15} />
            </button>
          </div>
        </header>

        <div className="page-content">
          {activePage === "Overview" ? (
            <OverviewPage onNavigate={navigate} />
          ) : activePage === "Projects" ? (
            selectedProject ? (
              <ProjectWorkspace
                project={selectedProject}
                datasets={datasets}
                visualisations={visualisations}
                section={projectSection}
                onSectionChange={setProjectSection}
                onBack={() => setSelectedProjectId(null)}
                onUpdate={updateProject}
                onNavigate={navigate}
                onOpenDataset={openDataset}
                analyses={analyses}
                onOpenAnalysis={() => navigate("Analysis")}
              />
            ) : (
              <ProjectsLibrary
                projects={projects}
                onCreate={() => setCreateOpen(true)}
                onOpen={openProject}
              />
            )
          ) : activePage === "Datasets" ? (
            selectedDataset ? (
              <DatasetWorkspace
                dataset={selectedDataset}
                visualisations={visualisations}
                section={datasetSection}
                onSectionChange={setDatasetSection}
                onBack={() => setSelectedDatasetId(null)}
                onUpdate={updateDataset}
                onDelete={() => deleteDataset(selectedDataset.id)}
                onOpenAnalysis={() => navigate("Analysis")}
                onOpenVisualisations={() => navigate("Visualisations")}
              />
            ) : (
              <DatasetsLibrary
                datasets={datasets}
                projects={projects}
                onImport={() => setImportOpen(true)}
                onOpen={openDataset}
              />
            )
          ) : activePage === "Analysis" ? (
            <Analysis
              analyses={analyses}
              projects={projects}
              datasets={datasets.map((dataset) => ({
                ...dataset,
                columns: dataset.columns.length,
              }))}
              onCreate={createAnalysis}
              onUpdate={updateAnalysis}
              onDelete={deleteAnalysis}
            />
                    ) : activePage === "Visualisations" ? (
            <Visualisations
              visualisations={visualisations}
              datasets={visualisationDatasets}
              projects={visualisationProjects}
              analyses={visualisationAnalyses}
              onCreate={createVisualisation}
              onUpdate={updateVisualisation}
              onDelete={deleteVisualisation}
            />
          ) : activePage === "ML / AI Models" ? (
            <MLModels  datasets={datasets}  />
          ) : (
            <ModulePlaceholder page={activePage} />
          )}
        </div>
      </main>

      {createOpen && (
        <CreateProjectModal
          onClose={() => setCreateOpen(false)}
          onCreate={createProject}
        />
      )}

      {importOpen && (
        <ImportDatasetModal
          onClose={() => setImportOpen(false)}
          onImport={createDataset}
        />
      )}
    </div>
  );
}

/* =========================================================
   OVERVIEW
========================================================= */

function OverviewPage({ onNavigate }: { onNavigate: (page: string) => void }) {
  return (
    <div className="overview-page">
      <section className="overview-heading">
        <div>
          <span className="eyebrow">WORKSPACE OVERVIEW</span>
          <h1>Good to have you back.</h1>
          <p>Your analytical workspace, resources and recent operations in one place.</p>
        </div>
        <div className="workspace-context">
          <div className="context-indicator" />
          <span>Personal workspace</span>
        </div>
      </section>

      <section className="overview-banner">
        <div className="banner-content">
          <span className="banner-eyebrow">
            <Sparkles size={13} /> NEXORA ORVYN · VERSION 2
          </span>
          <h2>Turn your data into understanding.</h2>
          <p>
            Organise your datasets, explore statistical methods, develop predictive
            models and discover meaningful insights.
          </p>
          <button
            type="button"
            className="banner-action"
            onClick={() => onNavigate("Projects")}
          >
            Explore your workspace <ArrowRight size={16} />
          </button>
        </div>

        <div className="banner-visual" aria-hidden="true">
          <div className="visual-ring ring-outer" />
          <div className="visual-ring ring-middle" />
          <div className="visual-ring ring-inner" />
          <div className="visual-core">
            <Activity size={42} strokeWidth={1.3} />
          </div>
          <div className="visual-node node-one" />
          <div className="visual-node node-two" />
          <div className="visual-node node-three" />
        </div>
      </section>

      <section className="overview-section metrics-section">
        <div className="section-heading">
          <div>
            <h2>Workspace at a glance</h2>
            <p>A summary of your analytical resources.</p>
          </div>
        </div>

        <div className="metrics-grid">
          {metrics.map((metric) => {
            const Icon = metric.icon;
            return (
              <div className="metric-card" key={metric.label}>
                <div className="metric-top">
                  <div className="metric-icon">
                    <Icon size={19} strokeWidth={1.8} />
                  </div>
                  <span className="metric-status">Overview</span>
                </div>
                <div className="metric-value">—</div>
                <h3>{metric.label}</h3>
                <p>{metric.description}</p>
              </div>
            );
          })}
        </div>
      </section>

      <section className="overview-section">
        <div className="section-heading">
          <div>
            <h2>Recent projects</h2>
            <p>Continue working on your analytical projects.</p>
          </div>
          <button
            className="text-action"
            type="button"
            onClick={() => onNavigate("Projects")}
          >
            View all projects <ArrowUpRight size={15} />
          </button>
        </div>
        <EmptyState
          icon={FolderKanban}
          title="No projects yet"
          description="Your projects will appear here once you create your first analytical workspace project."
          actionLabel="Go to Projects"
          onAction={() => onNavigate("Projects")}
        />
      </section>

      <section className="overview-section">
        <div className="section-heading">
          <div>
            <h2>Dataset overview</h2>
            <p>Recently added datasets and their preparation status.</p>
          </div>
          <button
            className="text-action"
            type="button"
            onClick={() => onNavigate("Datasets")}
          >
            View all datasets <ArrowUpRight size={15} />
          </button>
        </div>

        <div className="dataset-empty-panel">
          <div className="dataset-empty-icon">
            <FileSpreadsheet size={22} strokeWidth={1.6} />
          </div>
          <div className="dataset-empty-copy">
            <h3>No datasets available</h3>
            <p>Import a dataset to begin exploring, preparing and analysing your data.</p>
          </div>
          <button
            type="button"
            className="secondary-action"
            onClick={() => onNavigate("Datasets")}
          >
            <Upload size={15} /> Import dataset
          </button>
        </div>
      </section>

      <section className="overview-section">
        <div className="section-heading">
          <div>
            <h2>Analytical activity</h2>
            <p>Recent statistical analyses and model operations.</p>
          </div>
          <button
            className="text-action"
            type="button"
            onClick={() => onNavigate("Analysis")}
          >
            Open Analysis <ArrowUpRight size={15} />
          </button>
        </div>

        <div className="activity-grid">
          <ActivityPanel
            icon={LineChart}
            title="Recent analyses"
            description="Your statistical tests, regression, clustering and other analytical operations will appear here."
            onAction={() => onNavigate("Analysis")}
            actionLabel="Open Analysis"
          />
          <ActivityPanel
            icon={BrainCircuit}
            title="Model operations"
            description="Your machine learning models, training runs and evaluation activity will appear here."
            onAction={() => onNavigate("ML / AI Models")}
            actionLabel="Open Models"
          />
        </div>
      </section>

      <section className="overview-section">
        <div className="section-heading">
          <div>
            <h2>Recent activity</h2>
            <p>A timeline of important workspace operations.</p>
          </div>
          <div className="activity-period">
            <Clock3 size={14} />
            <span>All activity</span>
          </div>
        </div>
        <div className="timeline-empty">
          <div className="timeline-empty-icon">
            <Workflow size={22} />
          </div>
          <h3>Your activity will appear here</h3>
          <p>
            Project updates, dataset imports, analysis executions and model
            operations will be recorded in this timeline.
          </p>
        </div>
      </section>

      <section className="overview-section quick-actions-section">
        <div className="section-heading">
          <div>
            <h2>Quick actions</h2>
            <p>Get started with your analytical work.</p>
          </div>
        </div>
        <div className="quick-actions-grid">
          <QuickAction
            icon={Plus}
            title="Create a project"
            description="Organise a new analytical initiative."
            onClick={() => onNavigate("Projects")}
          />
          <QuickAction
            icon={Upload}
            title="Import a dataset"
            description="Bring your data into Orvyn."
            onClick={() => onNavigate("Datasets")}
          />
          <QuickAction
            icon={LineChart}
            title="Start an analysis"
            description="Explore statistical methods."
            onClick={() => onNavigate("Analysis")}
          />
          <QuickAction
            icon={BrainCircuit}
            title="Train a model"
            description="Begin a machine learning workflow."
            onClick={() => onNavigate("ML / AI Models")}
          />
        </div>
      </section>

      <footer className="page-footer">
        <span>NEXORA ORVYN</span>
        <span>ANALYTICS WORKSPACE · V2.0.0</span>
      </footer>
    </div>
  );
}

function EmptyState({ icon: Icon, title, description, actionLabel, onAction }: {
  icon: LucideIcon;
  title: string;
  description: string;
  actionLabel: string;
  onAction: () => void;
}) {
  return (
    <div className="empty-state">
      <div className="empty-state-icon">
        <Icon size={22} strokeWidth={1.6} />
      </div>
      <h3>{title}</h3>
      <p>{description}</p>
      <button
        className="empty-state-action"
        type="button"
        onClick={onAction}
      >
        {actionLabel}<ArrowRight size={14} />
      </button>
    </div>
  );
}

function ActivityPanel({ icon: Icon, title, description, actionLabel, onAction }: {
  icon: LucideIcon;
  title: string;
  description: string;
  actionLabel: string;
  onAction: () => void;
}) {
  return (
    <div className="activity-panel">
      <div className="activity-panel-icon">
        <Icon size={20} strokeWidth={1.7} />
      </div>
      <h3>{title}</h3>
      <p>{description}</p>
      <button
        type="button"
        className="panel-action"
        onClick={onAction}
      >
        {actionLabel}<ArrowRight size={14} />
      </button>
    </div>
  );
}

function QuickAction({ icon: Icon, title, description, onClick }: {
  icon: LucideIcon;
  title: string;
  description: string;
  onClick: () => void;
}) {
  return (
    <button
      className="quick-action-card"
      type="button"
      onClick={onClick}
    >
      <div className="quick-action-icon">
        <Icon size={19} strokeWidth={1.8} />
      </div>
      <div className="quick-action-copy">
        <h3>{title}</h3>
        <p>{description}</p>
      </div>
      <ArrowUpRight size={17} className="quick-action-arrow" />
    </button>
  );
}

/* =========================================================
   PROJECTS LIBRARY
========================================================= */

function ProjectsLibrary({ projects, onCreate, onOpen }: {
  projects: Project[];
  onCreate: () => void;
  onOpen: (id: string) => void;
}) {
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState<"All" | ProjectStatus>("All");
  const [view, setView] = useState<"grid" | "list">("grid");
  const [sort, setSort] = useState("recent");

  const filtered = useMemo(
    () =>
      projects
        .filter((project) => filter === "All" || project.status === filter)
        .filter((project) =>
          `${project.name} ${project.description}`
            .toLowerCase()
            .includes(query.toLowerCase()),
        )
        .sort((a, b) =>
          sort === "name"
            ? a.name.localeCompare(b.name)
            : b.updatedAt.localeCompare(a.updatedAt),
        ),
    [projects, query, filter, sort],
  );

  const activeCount = projects.filter(
    (project) => project.status === "Active",
  ).length;

  const archivedCount = projects.filter(
    (project) => project.status === "Archived",
  ).length;

  return (
    <div className="projects-page">
      <section className="projects-heading">
        <div>
          <span className="eyebrow">WORKSPACE / PROJECTS</span>
          <h1>Projects</h1>
          <p>
            Organise analytical work, connect resources and manage each
            initiative in one place.
          </p>
        </div>
        <button
          className="project-primary-button"
          type="button"
          onClick={onCreate}
        >
          <Plus size={16} /> Create project
        </button>
      </section>

      <section className="project-stat-grid">
        <ProjectStat
          label="Total projects"
          value={projects.length}
          icon={FolderKanban}
        />
        <ProjectStat
          label="Active"
          value={activeCount}
          icon={Activity}
        />
        <ProjectStat
          label="Archived"
          value={archivedCount}
          icon={Clock3}
        />
      </section>

      <section className="project-library-section">
        <div className="project-library-heading">
          <div>
            <h2>Project library</h2>
            <p>
              {projects.length === 1
                ? "1 project in this workspace"
                : `${projects.length} projects in this workspace`}
            </p>
          </div>
        </div>

        <div className="project-toolbar">
          <label className="project-search">
            <Search size={16} />
            <input
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Search projects..."
            />
          </label>

          <div className="project-toolbar-controls">
            <select
              aria-label="Filter projects by status"
              value={filter}
              onChange={(event) =>
                setFilter(event.target.value as typeof filter)
              }
            >
              <option value="All">All statuses</option>
              <option value="Active">Active</option>
              <option value="On hold">On hold</option>
              <option value="Archived">Archived</option>
            </select>

            <select
              aria-label="Sort projects"
              value={sort}
              onChange={(event) => setSort(event.target.value)}
            >
              <option value="recent">Recently updated</option>
              <option value="name">Name</option>
            </select>

            <div className="project-view-toggle" aria-label="Project display">
              <button
                type="button"
                className={view === "grid" ? "selected" : ""}
                onClick={() => setView("grid")}
                aria-label="Card view"
              >
                <LayoutDashboard size={16} />
              </button>
              <button
                type="button"
                className={view === "list" ? "selected" : ""}
                onClick={() => setView("list")}
                aria-label="List view"
              >
                <List size={16} />
              </button>
            </div>
          </div>
        </div>

        {filtered.length === 0 ? (
          <div className="projects-empty">
            <div className="projects-empty-icon">
              <FolderKanban size={25} />
            </div>
            <h3>
              {projects.length === 0
                ? "Your project library is empty"
                : "No matching projects"}
            </h3>
            <p>
              {projects.length === 0
                ? "Create a project to give your analytical work a home. You can add datasets and other resources later."
                : "Try changing your search or status filter."}
            </p>
            {projects.length === 0 && (
              <button
                className="project-primary-button"
                type="button"
                onClick={onCreate}
              >
                <Plus size={16} /> Create your first project
              </button>
            )}
          </div>
        ) : (
          <div className={view === "grid" ? "project-card-grid" : "project-list"}>
            {filtered.map((project) => (
              <ProjectCard
                key={project.id}
                project={project}
                view={view}
                onOpen={() => onOpen(project.id)}
              />
            ))}
          </div>
        )}
      </section>

      <footer className="page-footer">
        <span>NEXORA ORVYN</span>
        <span>PROJECT LIBRARY · V2.0.0</span>
      </footer>
    </div>
  );
}

function ProjectStat({ label, value, icon: Icon }: {
  label: string;
  value: number;
  icon: LucideIcon;
}) {
  return (
    <div className="project-stat">
      <div className="project-stat-icon">
        <Icon size={18} />
      </div>
      <div>
        <span>{label}</span>
        <strong>{value}</strong>
      </div>
    </div>
  );
}

function ProjectCard({ project, view, onOpen }: {
  project: Project;
  view: "grid" | "list";
  onOpen: () => void;
}) {
  return (
    <article
      className={`project-card ${view === "list" ? "project-card-list" : ""}`}
    >
      <div className="project-card-top">
        <div className="project-card-icon">
          <FolderKanban size={19} />
        </div>
        <StatusPill status={project.status} />
        <button
          className="project-more-button"
          type="button"
          aria-label={`More options for ${project.name}`}
          title="More options"
        >
          <MoreHorizontal size={18} />
        </button>
      </div>
      <button
        className="project-card-title"
        type="button"
        onClick={onOpen}
      >
        {project.name}
      </button>
      <p className="project-card-description">
        {project.description || "No description added."}
      </p>
      <div className="project-card-resources">
        <span>
          <Database size={14} /> {project.datasets.length} datasets
        </span>
        <span>
          <LineChart size={14} /> {project.analyses} analyses
        </span>
        <span>
          <BrainCircuit size={14} /> {project.models} models
        </span>
      </div>
      <div className="project-card-footer">
        <span>
          <Clock3 size={13} /> Updated {formatDate(project.updatedAt)}
        </span>
        <button type="button" onClick={onOpen}>
          Open project <ArrowRight size={14} />
        </button>
      </div>
    </article>
  );
}

function StatusPill({ status }: { status: ProjectStatus }) {
  return (
    <span
      className={`project-status status-${status
        .toLowerCase()
        .replace(" ", "-")}`}
    >
      {status}
    </span>
  );
}

/* =========================================================
   PROJECT WORKSPACE
========================================================= */

function ProjectWorkspace({
  project,
  datasets,
  visualisations,
  section,
  onSectionChange,
  onBack,
  onUpdate,
  onNavigate,
  onOpenDataset,
  analyses,
  onOpenAnalysis,
}: {
  project: Project;
  datasets: Dataset[];
  visualisations: VisualisationRecord[];
  section: ProjectSection;
  onSectionChange: (section: ProjectSection) => void;
  onBack: () => void;
  onUpdate: (project: Project) => void;
  onNavigate: (page: string) => void;
  onOpenDataset: (id: string) => void;
  analyses: any[];
  onOpenAnalysis: () => void;
}) {
  const projectAnalyses = analyses.filter(
    (analysis) => analysis.projectId === project.id,
  );

  const projectVisualisations = visualisations.filter(
    (visualisation) => visualisation.projectId === project.id,
  );

  return (
    <div className="project-workspace">
      <button
        className="back-to-projects"
        type="button"
        onClick={onBack}
      >
        <ArrowLeft size={15} /> All projects
      </button>

      <section className="project-workspace-heading">
        <div className="project-workspace-title-row">
          <div className="project-workspace-mark">
            <FolderKanban size={22} />
          </div>
          <div>
            <span className="eyebrow">PROJECT WORKSPACE</span>
            <h1>{project.name}</h1>
          </div>
          <StatusPill status={project.status} />
        </div>
        <p>{project.description || "No project description has been added."}</p>
        <div className="project-meta-line">
          <span>Created {formatDate(project.createdAt)}</span>
          <span>Last updated {formatDate(project.updatedAt)}</span>
          <span>Personal workspace</span>
        </div>
      </section>

      <nav className="project-secondary-nav" aria-label="Project sections">
        {projectSections.map(({ label, icon: Icon }) => (
          <button
            key={label}
            type="button"
            className={section === label ? "active" : ""}
            onClick={() => onSectionChange(label)}
          >
            <Icon size={16} />
            {label}
          </button>
        ))}
      </nav>

      {section === "Overview" ? (
        <ProjectOverview
          project={project}
          onSectionChange={onSectionChange}
          onNavigate={onNavigate}
        />
      ) : section === "Settings" ? (
        <ProjectSettings project={project} onUpdate={onUpdate} />
      ) : section === "Datasets" ? (
        <ProjectDatasets
          project={project}
          datasets={datasets}
          onUpdate={onUpdate}
          onOpenDataset={onOpenDataset}
          onNavigate={onNavigate}
        />
      ) : section === "Analyses" ? (
        <div className="project-section-content">
          <section className="project-content-panel">
            <div className="project-panel-heading">
              <div>
                <h2>Project analyses</h2>
                <p>Analyses associated with this project.</p>
              </div>
              <button type="button" onClick={onOpenAnalysis}>
                Open Analysis <ArrowUpRight size={14} />
              </button>
            </div>

            {projectAnalyses.length === 0 ? (
              <ProjectResourceEmpty
                title="No analyses associated"
                description="Create an analysis in the Analysis workspace and optionally associate it with this project."
                icon={LineChart}
                actionLabel="Create an analysis"
                onAction={onOpenAnalysis}
              />
            ) : (
              <div className="project-connected-list">
                {projectAnalyses.map((analysis) => (
                  <div className="project-connected-row" key={analysis.id}>
                    <div className="dataset-file-icon">
                      <LineChart size={18} />
                    </div>
                    <div className="project-connected-info">
                      <strong>{analysis.name}</strong>
                      <span>
                        {analysis.type ?? "Analysis"} · {analysis.status ?? "Draft"}
                      </span>
                    </div>
                    <button type="button" onClick={onOpenAnalysis}>
                      Open Analysis <ArrowUpRight size={13} />
                    </button>
                  </div>
                ))}
              </div>
            )}
          </section>
        </div>
      ) : section === "ML / AI Models" ? (
        <ProjectResourceEmpty
          title="Project models"
          description="Machine learning and AI models associated with this project will appear here."
          icon={BrainCircuit}
          actionLabel="Open Models"
          onAction={() => onNavigate("ML / AI Models")}
        />
      ) : section === "Visualisations" ? (
        <div className="project-section-content">
          <section className="project-content-panel">
            <div className="project-panel-heading">
              <div>
                <h2>Project visualisations</h2>
                <p>
                  Visualisations associated with this project. Each visualisation
                  remains an independent workspace resource.
                </p>
              </div>
              <button
                type="button"
                onClick={() => onNavigate("Visualisations")}
              >
                Open library <ArrowUpRight size={14} />
              </button>
            </div>

            {projectVisualisations.length === 0 ? (
              <ProjectResourceEmpty
                title="No visualisations associated"
                description="Create a visualisation in the Visualisations workspace and associate it with this project."
                icon={BarChart3}
                actionLabel="Open Visualisations"
                onAction={() => onNavigate("Visualisations")}
              />
            ) : (
              <div className="project-connected-list">
                {projectVisualisations.map((visualisation) => (
                  <div
                    className="project-connected-row"
                    key={visualisation.id}
                  >
                    <div className="dataset-file-icon">
                      <BarChart3 size={18} />
                    </div>
                    <div className="project-connected-info">
                      <strong>{visualisation.name}</strong>
                      <span>
                        {visualisation.chartType} · {visualisation.status}
                      </span>
                    </div>
                    <button
                      type="button"
                      onClick={() => onNavigate("Visualisations")}
                    >
                      Open library <ArrowUpRight size={13} />
                    </button>
                  </div>
                ))}
              </div>
            )}
          </section>
        </div>
      ) : section === "Dashboards" ? (
        <ProjectResourceEmpty
          title="Project dashboards"
          description="Dashboards connected to this project will appear here."
          icon={Table2}
          actionLabel="Open Insights"
          onAction={() => onNavigate("Insights")}
        />
      ) : (
        <ProjectResourceEmpty
          title="Project activity"
          description="A record of project changes, resource associations and analytical operations will appear here."
          icon={Activity}
        />
      )}
    </div>
  );
}

function ProjectOverview({ project, onSectionChange, onNavigate }: {
  project: Project;
  onSectionChange: (section: ProjectSection) => void;
  onNavigate: (page: string) => void;
}) {
  return (
    <div className="project-section-content">
      <div className="project-overview-stats">
        <ProjectStat
          label="Datasets"
          value={project.datasets.length}
          icon={Database}
        />
        <ProjectStat
          label="Analyses"
          value={project.analyses}
          icon={LineChart}
        />
        <ProjectStat
          label="ML / AI models"
          value={project.models}
          icon={BrainCircuit}
        />
      </div>

      <div className="project-content-grid">
        <section className="project-content-panel project-resource-panel">
          <div className="project-panel-heading">
            <div>
              <h2>Project resources</h2>
              <p>Resources connected to this project.</p>
            </div>
            <button
              type="button"
              onClick={() => onSectionChange("Datasets")}
            >
              Manage resources <ArrowRight size={14} />
            </button>
          </div>
          <div className="project-resource-empty">
            <div className="project-resource-icon">
              <Database size={20} />
            </div>
            <div>
              <strong>
                {project.datasets.length
                  ? `${project.datasets.length} connected dataset(s)`
                  : "No datasets connected"}
              </strong>
              <span>
                Add an existing workspace dataset when you're ready. A dataset
                can be referenced by multiple projects.
              </span>
            </div>
            <button
              type="button"
              onClick={() => onSectionChange("Datasets")}
            >
              Explore datasets
            </button>
          </div>
        </section>

        <section className="project-content-panel">
          <div className="project-panel-heading">
            <div>
              <h2>Project activity</h2>
              <p>Recent changes and operations.</p>
            </div>
          </div>
          <div className="project-activity-empty">
            <Activity size={20} />
            <span>Activity will appear as work is carried out in this project.</span>
          </div>
        </section>
      </div>

      <div className="project-next-step">
        <div className="project-next-step-icon">
          <Sparkles size={19} />
        </div>
        <div>
          <strong>Build your analytical workspace</strong>
          <p>
            Start by connecting a dataset, or continue configuring this
            project before adding resources.
          </p>
        </div>
        <button
          type="button"
          onClick={() => onNavigate("Datasets")}
        >
          Browse datasets <ArrowRight size={14} />
        </button>
      </div>
    </div>
  );
}

function ProjectDatasets({ project, datasets, onUpdate, onOpenDataset, onNavigate }: {
  project: Project;
  datasets: Dataset[];
  onUpdate: (project: Project) => void;
  onOpenDataset: (id: string) => void;
  onNavigate: (page: string) => void;
}) {
  const [selectedId, setSelectedId] = useState("");

  const connected = datasets.filter((dataset) =>
    project.datasets.includes(dataset.id),
  );

  const available = datasets.filter(
    (dataset) => !project.datasets.includes(dataset.id),
  );

  function connectDataset() {
    if (!selectedId) return;

    onUpdate({
      ...project,
      datasets: [...project.datasets, selectedId],
      updatedAt: new Date().toISOString(),
    });

    setSelectedId("");
  }

  function disconnectDataset(datasetId: string) {
    onUpdate({
      ...project,
      datasets: project.datasets.filter((id) => id !== datasetId),
      updatedAt: new Date().toISOString(),
    });
  }

  return (
    <div className="project-section-content">
      <section className="project-content-panel project-dataset-panel">
        <div className="project-panel-heading">
          <div>
            <h2>Connected datasets</h2>
            <p>
              Reference workspace datasets from this project without
              duplicating them.
            </p>
          </div>
          <span className="dataset-count-label">
            {connected.length} connected
          </span>
        </div>

        {connected.length === 0 ? (
          <div className="project-resource-empty-state">
            <div className="project-resource-icon">
              <Database size={22} />
            </div>
            <h2>No datasets connected</h2>
            <p>
              Connect an existing workspace dataset below. Datasets remain
              independent resources and can be shared across projects.
            </p>
          </div>
        ) : (
          <div className="project-connected-list">
            {connected.map((dataset) => (
              <div className="project-connected-row" key={dataset.id}>
                <div className="dataset-file-icon">
                  <FileSpreadsheet size={18} />
                </div>
                <div className="project-connected-info">
                  <strong>{dataset.name}</strong>
                  <span>
                    {dataset.records.toLocaleString()} records ·{" "}
                    {dataset.columns.length} columns · {dataset.format}
                  </span>
                </div>
                <button
                  type="button"
                  onClick={() => onOpenDataset(dataset.id)}
                >
                  Open <ArrowUpRight size={13} />
                </button>
                <button
                  className="project-disconnect-button"
                  type="button"
                  onClick={() => disconnectDataset(dataset.id)}
                  title="Disconnect dataset"
                  aria-label={`Disconnect ${dataset.name}`}
                >
                  <X size={15} />
                </button>
              </div>
            ))}
          </div>
        )}
      </section>

      <section className="project-content-panel project-connect-panel">
        <div className="project-panel-heading">
          <div>
            <h2>Connect a dataset</h2>
            <p>Select an existing resource from your workspace.</p>
          </div>
        </div>

        {available.length === 0 ? (
          <div className="project-connect-empty">
            <span>
              {datasets.length === 0
                ? "Your workspace does not contain any datasets yet."
                : "All available datasets are already connected."}
            </span>
            <button
              type="button"
              className="project-secondary-button"
              onClick={() => onNavigate("Datasets")}
            >
              Browse Datasets <ArrowRight size={14} />
            </button>
          </div>
        ) : (
          <div className="project-connect-controls">
            <select
              value={selectedId}
              onChange={(event) => setSelectedId(event.target.value)}
              aria-label="Choose a dataset"
            >
              <option value="">Select a dataset...</option>
              {available.map((dataset) => (
                <option key={dataset.id} value={dataset.id}>
                  {dataset.name}
                </option>
              ))}
            </select>
            <button
              className="project-primary-button"
              type="button"
              disabled={!selectedId}
              onClick={connectDataset}
            >
              <Plus size={15} /> Connect dataset
            </button>
          </div>
        )}
      </section>
    </div>
  );
}

function ProjectResourceEmpty({ title, description, icon: Icon, actionLabel, onAction }: {
  title: string;
  description: string;
  icon: LucideIcon;
  actionLabel?: string;
  onAction?: () => void;
}) {
  return (
    <div className="project-section-content">
      <section className="project-content-panel project-resource-empty-state">
        <div className="project-resource-icon">
          <Icon size={22} />
        </div>
        <h2>{title}</h2>
        <p>{description}</p>
        {actionLabel && onAction && (
          <button
            className="project-secondary-button"
            type="button"
            onClick={onAction}
          >
            {actionLabel}<ArrowUpRight size={14} />
          </button>
        )}
      </section>
    </div>
  );
}

function ProjectSettings({ project, onUpdate }: {
  project: Project;
  onUpdate: (project: Project) => void;
}) {
  const [name, setName] = useState(project.name);
  const [description, setDescription] = useState(project.description);
  const [status, setStatus] = useState<ProjectStatus>(project.status);
  const [saved, setSaved] = useState(false);

  function save() {
    if (!name.trim()) return;

    onUpdate({
      ...project,
      name: name.trim(),
      description: description.trim(),
      status,
      updatedAt: new Date().toISOString(),
    });

    setSaved(true);
  }

  return (
    <div className="project-section-content">
      <section className="project-content-panel project-settings-panel">
        <div className="project-panel-heading">
          <div>
            <h2>Project details</h2>
            <p>Manage the identity and status of this project.</p>
          </div>
        </div>

        <label>
          Project name
          <input
            value={name}
            onChange={(event) => {
              setName(event.target.value);
              setSaved(false);
            }}
            maxLength={80}
          />
        </label>

        <label>
          Description
          <textarea
            value={description}
            onChange={(event) => {
              setDescription(event.target.value);
              setSaved(false);
            }}
            rows={4}
            maxLength={500}
            placeholder="Describe the purpose and scope of this project..."
          />
        </label>

        <label>
          Project status
          <select
            value={status}
            onChange={(event) => {
              setStatus(event.target.value as ProjectStatus);
              setSaved(false);
            }}
          >
            <option>Active</option>
            <option>On hold</option>
            <option>Archived</option>
          </select>
        </label>

        <div className="project-settings-footer">
          {saved && (
            <span className="project-saved">
              <Check size={14} /> Changes saved locally
            </span>
          )}
          <button
            className="project-primary-button"
            type="button"
            disabled={!name.trim()}
            onClick={save}
          >
            Save changes
          </button>
        </div>
        <p className="project-local-note">
          Changes currently exist only in this browser session. Backend
          persistence will be implemented later.
        </p>
      </section>
    </div>
  );
}

function CreateProjectModal({ onClose, onCreate }: {
  onClose: () => void;
  onCreate: (name: string, description: string) => void;
}) {
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const canCreate = name.trim().length > 0;

  return (
    <div
      className="project-modal-backdrop"
      role="presentation"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <section
        className="project-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="create-project-title"
      >
        <div className="project-modal-header">
          <div>
            <span className="eyebrow">NEW WORKSPACE RESOURCE</span>
            <h2 id="create-project-title">Create a project</h2>
            <p>Set up a space for an analytical initiative.</p>
          </div>
          <button
            type="button"
            className="project-modal-close"
            onClick={onClose}
            aria-label="Close dialog"
          >
            <X size={19} />
          </button>
        </div>

        <form
          onSubmit={(event) => {
            event.preventDefault();
            if (canCreate) onCreate(name, description);
          }}
        >
          <label>
            Project name <span className="required-mark">*</span>
            <input
              autoFocus
              value={name}
              onChange={(event) => setName(event.target.value)}
              placeholder="e.g. Customer segmentation study"
              maxLength={80}
              required
            />
          </label>

          <label>
            Description <span className="optional-mark">OPTIONAL</span>
            <textarea
              value={description}
              onChange={(event) => setDescription(event.target.value)}
              placeholder="What is this project intended to explore?"
              rows={4}
              maxLength={500}
            />
          </label>

          <div className="project-creation-note">
            <Database size={17} />
            <span>
              You can create an empty project and connect datasets, analyses
              and models later.
            </span>
          </div>

          <div className="project-modal-actions">
            <button
              type="button"
              className="project-cancel-button"
              onClick={onClose}
            >
              Cancel
            </button>
            <button
              type="submit"
              className="project-primary-button"
              disabled={!canCreate}
            >
              <Plus size={15} /> Create project
            </button>
          </div>
        </form>
      </section>
    </div>
  );
}

/* =========================================================
   DATASETS LIBRARY
========================================================= */

function DatasetsLibrary({ datasets, projects, onImport, onOpen }: {
  datasets: Dataset[];
  projects: Project[];
  onImport: () => void;
  onOpen: (id: string) => void;
}) {
  const [query, setQuery] = useState("");
  const [formatFilter, setFormatFilter] = useState("All");
  const [statusFilter, setStatusFilter] = useState("All");
  const [sort, setSort] = useState("recent");
  const [view, setView] = useState<"grid" | "list">("grid");

  const filtered = useMemo(
    () =>
      datasets
        .filter(
          (dataset) =>
            formatFilter === "All" || dataset.format === formatFilter,
        )
        .filter(
          (dataset) =>
            statusFilter === "All" || dataset.status === statusFilter,
        )
        .filter((dataset) =>
          `${dataset.name} ${dataset.fileName}`
            .toLowerCase()
            .includes(query.toLowerCase()),
        )
        .sort((a, b) =>
          sort === "name"
            ? a.name.localeCompare(b.name)
            : sort === "size"
              ? b.sizeBytes - a.sizeBytes
              : b.updatedAt.localeCompare(a.updatedAt),
        ),
    [datasets, query, formatFilter, statusFilter, sort],
  );

  const totalRecords = datasets.reduce(
    (sum, dataset) => sum + dataset.records,
    0,
  );

  const totalBytes = datasets.reduce(
    (sum, dataset) => sum + dataset.sizeBytes,
    0,
  );

  const linkedCount = datasets.filter((dataset) =>
    projects.some((project) => project.datasets.includes(dataset.id)),
  ).length;

  return (
    <div className="datasets-page">
      <section className="datasets-heading">
        <div>
          <span className="eyebrow">WORKSPACE / DATASETS</span>
          <h1>Datasets</h1>
          <p>
            Manage, inspect and organise the data resources available across
            your workspace.
          </p>
        </div>
        <button
          className="dataset-primary-button"
          type="button"
          onClick={onImport}
        >
          <Upload size={16} /> Import dataset
        </button>
      </section>

      <section className="dataset-stat-grid">
        <DatasetStat
          label="Total datasets"
          value={datasets.length.toLocaleString()}
          icon={Database}
          detail="Resources in this workspace"
        />
        <DatasetStat
          label="Total records"
          value={totalRecords.toLocaleString()}
          icon={Table2}
          detail="Across all available datasets"
        />
        <DatasetStat
          label="Storage used"
          value={formatBytes(totalBytes)}
          icon={HardDrive}
          detail="Original imported file sizes"
        />
      </section>

      <section className="dataset-library-section">
        <div className="dataset-library-heading">
          <div>
            <h2>Dataset library</h2>
            <p>
              {datasets.length === 1
                ? "1 dataset in this workspace"
                : `${datasets.length} datasets in this workspace`}
            </p>
          </div>
          <span className="dataset-library-linked">
            {linkedCount} linked to projects
          </span>
        </div>

        <div className="dataset-toolbar">
          <label className="dataset-search">
            <Search size={16} />
            <input
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Search datasets..."
            />
          </label>

          <div className="dataset-toolbar-controls">
            <select
              aria-label="Filter by format"
              value={formatFilter}
              onChange={(event) => setFormatFilter(event.target.value)}
            >
              <option value="All">All formats</option>
              <option value="CSV">CSV</option>
              <option value="JSON">JSON</option>
            </select>

            <select
              aria-label="Filter by availability"
              value={statusFilter}
              onChange={(event) => setStatusFilter(event.target.value)}
            >
              <option value="All">All statuses</option>
              <option value="Available">Available</option>
              <option value="Unavailable">Unavailable</option>
            </select>

            <select
              aria-label="Sort datasets"
              value={sort}
              onChange={(event) => setSort(event.target.value)}
            >
              <option value="recent">Recently added</option>
              <option value="name">Name</option>
              <option value="size">File size</option>
            </select>

            <div className="dataset-view-toggle" aria-label="Dataset display">
              <button
                type="button"
                className={view === "grid" ? "selected" : ""}
                onClick={() => setView("grid")}
                aria-label="Card view"
              >
                <LayoutDashboard size={16} />
              </button>
              <button
                type="button"
                className={view === "list" ? "selected" : ""}
                onClick={() => setView("list")}
                aria-label="List view"
              >
                <List size={16} />
              </button>
            </div>
          </div>
        </div>

        {filtered.length === 0 ? (
          <div className="datasets-empty">
            <div className="datasets-empty-icon">
              <Database size={25} />
            </div>
            <h3>
              {datasets.length === 0
                ? "Your dataset library is empty"
                : "No matching datasets"}
            </h3>
            <p>
              {datasets.length === 0
                ? "Import a CSV or JSON file to create your first workspace dataset. You can then inspect its structure and connect it to projects."
                : "Try changing your search or filters."}
            </p>
            {datasets.length === 0 && (
              <button
                className="dataset-primary-button"
                type="button"
                onClick={onImport}
              >
                <Upload size={15} /> Import your first dataset
              </button>
            )}
          </div>
        ) : (
          <div className={view === "grid" ? "dataset-card-grid" : "dataset-list"}>
            {filtered.map((dataset) => (
              <DatasetCard
                key={dataset.id}
                dataset={dataset}
                view={view}
                onOpen={() => onOpen(dataset.id)}
              />
            ))}
          </div>
        )}
      </section>

      <section className="dataset-activity-section">
        <div className="dataset-activity-heading">
          <div>
            <h2>Dataset activity</h2>
            <p>Recent changes across your workspace data resources.</p>
          </div>
          <span>
            <Clock3 size={14} /> Activity overview
          </span>
        </div>

        {datasets.length === 0 ? (
          <div className="dataset-activity-empty">
            <Activity size={20} />
            <span>
              Dataset imports, updates and other resource activity will
              appear here.
            </span>
          </div>
        ) : (
          <div className="dataset-activity-list">
            {datasets.slice(0, 4).map((dataset) => (
              <div className="dataset-activity-row" key={dataset.id}>
                <div className="dataset-activity-icon">
                  <FileSpreadsheet size={16} />
                </div>
                <div>
                  <strong>{dataset.name}</strong>
                  <span>Added to the dataset library</span>
                </div>
                <time>{formatDate(dataset.createdAt)}</time>
              </div>
            ))}
          </div>
        )}
      </section>

      <footer className="page-footer">
        <span>NEXORA ORVYN</span>
        <span>DATASET LIBRARY · V2.0.0</span>
      </footer>
    </div>
  );
}

function DatasetStat({ label, value, icon: Icon, detail }: {
  label: string;
  value: string;
  icon: LucideIcon;
  detail: string;
}) {
  return (
    <div className="dataset-stat">
      <div className="dataset-stat-icon">
        <Icon size={18} />
      </div>
      <div className="dataset-stat-copy">
        <span>{label}</span>
        <strong>{value}</strong>
        <small>{detail}</small>
      </div>
    </div>
  );
}

function DatasetCard({ dataset, view, onOpen }: {
  dataset: Dataset;
  view: "grid" | "list";
  onOpen: () => void;
}) {
  const FileIcon =
    dataset.format === "JSON" ? FileJson : FileSpreadsheet;

  return (
    <article
      className={`dataset-card ${view === "list" ? "dataset-card-list" : ""}`}
    >
      <div className="dataset-card-top">
        <div className="dataset-file-icon">
          <FileIcon size={19} />
        </div>
        <span
          className={`dataset-format dataset-format-${dataset.format.toLowerCase()}`}
        >
          {dataset.format}
        </span>
        <span
          className={`dataset-availability ${
            dataset.status === "Available" ? "is-available" : ""
          }`}
        >
          <span />
          {dataset.status}
        </span>
        <button
          type="button"
          className="dataset-more-button"
          title="Dataset options"
          aria-label={`Options for ${dataset.name}`}
        >
          <MoreHorizontal size={18} />
        </button>
      </div>

      <button
        type="button"
        className="dataset-card-title"
        onClick={onOpen}
      >
        {dataset.name}
      </button>
      <p className="dataset-card-filename">{dataset.fileName}</p>

      <div className="dataset-card-metrics">
        <span>
          <Table2 size={14} /> {dataset.records.toLocaleString()} records
        </span>
        <span>
          <Database size={14} /> {dataset.columns.length} columns
        </span>
        <span>
          <HardDrive size={14} /> {formatBytes(dataset.sizeBytes)}
        </span>
      </div>

      <div className="dataset-card-footer">
        <span>
          <Clock3 size={13} /> Added {formatDate(dataset.createdAt)}
        </span>
        <button type="button" onClick={onOpen}>
          Open dataset <ArrowRight size={14} />
        </button>
      </div>
    </article>
  );
}

/* =========================================================
   IMPORT DATASET
========================================================= */

function ImportDatasetModal({ onClose, onImport }: {
  onClose: () => void;
  onImport: (dataset: Dataset) => void;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [datasetName, setDatasetName] = useState("");
  const [error, setError] = useState("");
  const [reading, setReading] = useState(false);

  function selectFile(event: ChangeEvent<HTMLInputElement>) {
    const selected = event.target.files?.[0] ?? null;
    setError("");
    setFile(selected);

    if (selected) {
      setDatasetName(selected.name.replace(/\.[^/.]+$/, ""));
    }
  }

  function importFile() {
    if (!file || !datasetName.trim()) return;

    const extension = file.name.split(".").pop()?.toLowerCase();

    if (extension !== "csv" && extension !== "json") {
      setError(
        "Only CSV and JSON files are supported in this frontend import workflow.",
      );
      return;
    }

    setReading(true);
    setError("");

    const reader = new FileReader();

    reader.onload = () => {
      try {
        const content = String(reader.result ?? "");
        let columns: string[] = [];
        let previewRows: Record<string, string>[] = [];
        let records = 0;
        let format: Dataset["format"];

        if (extension === "csv") {
          const parsed = parseCSV(content);
          columns = parsed.columns;
          previewRows = parsed.rows.slice(0, 100);
          records = parsed.rows.length;
          format = "CSV";
        } else {
          const parsed = JSON.parse(content);

          if (!Array.isArray(parsed)) {
            throw new Error(
              "The JSON file must contain an array of objects.",
            );
          }

          if (
            parsed.length > 0 &&
            (
              typeof parsed[0] !== "object" ||
              parsed[0] === null ||
              Array.isArray(parsed[0])
            )
          ) {
            throw new Error(
              "The JSON file must contain an array of objects.",
            );
          }

          columns = Array.from(
            new Set(parsed.flatMap((row) => Object.keys(row))),
          );

          previewRows = parsed.slice(0, 100).map((row) => {
            const converted: Record<string, string> = {};

            columns.forEach((column) => {
              const value = row[column];

              converted[column] =
                value === null || value === undefined
                  ? ""
                  : typeof value === "object"
                    ? JSON.stringify(value)
                    : String(value);
            });

            return converted;
          });

          records = parsed.length;
          format = "JSON";
        }

        if (columns.length === 0) {
          throw new Error(
            "No columns were found. Check that the file contains tabular data.",
          );
        }

        const now = new Date().toISOString();

        onImport({
          id: `dataset-${Date.now()}`,
          name: datasetName.trim(),
          fileName: file.name,
          format,
          sizeBytes: file.size,
          records,
          columns,
          previewRows,
          status: "Available",
          createdAt: now,
          updatedAt: now,
        });
      } catch (caught) {
        setError(
          caught instanceof Error
            ? caught.message
            : "The selected file could not be read.",
        );
        setReading(false);
      }
    };

    reader.onerror = () => {
      setError("The selected file could not be read.");
      setReading(false);
    };

    reader.readAsText(file);
  }

  return (
    <div
      className="project-modal-backdrop"
      role="presentation"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <section
        className="project-modal dataset-import-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="import-dataset-title"
      >
        <div className="project-modal-header">
          <div>
            <span className="eyebrow">DATASET LIBRARY</span>
            <h2 id="import-dataset-title">Import a dataset</h2>
            <p>Bring a tabular data file into your workspace.</p>
          </div>
          <button
            type="button"
            className="project-modal-close"
            onClick={onClose}
            aria-label="Close dialog"
          >
            <X size={19} />
          </button>
        </div>

        <div className="dataset-import-content">
          <button
            className={`dataset-dropzone ${file ? "has-file" : ""}`}
            type="button"
            onClick={() => inputRef.current?.click()}
          >
            <div className="dataset-dropzone-icon">
              {file
                ? <FileSpreadsheet size={24} />
                : <Upload size={24} />}
            </div>
            <strong>
              {file ? file.name : "Choose a file to import"}
            </strong>
            <span>
              {file
                ? `${formatBytes(file.size)} · ${file.type || "Data file"}`
                : "Select a CSV or JSON file from your computer"}
            </span>
            <small>Supported formats: .csv, .json</small>
          </button>

          <input
            ref={inputRef}
            type="file"
            accept=".csv,.json,text/csv,application/json"
            hidden
            onChange={selectFile}
          />

          <label className="dataset-import-label">
            Dataset name
            <input
              value={datasetName}
              onChange={(event) => setDatasetName(event.target.value)}
              placeholder="Enter a name for this dataset"
              maxLength={100}
            />
          </label>

          {error && (
            <p className="dataset-import-error">{error}</p>
          )}

          <div className="dataset-import-note">
            <Lightbulb size={16} />
            <span>
              This frontend-only workflow reads the selected file in your
              browser to extract metadata and a preview. It does not upload
              or permanently store the original file.
            </span>
          </div>
        </div>

        <div className="project-modal-actions">
          <button
            type="button"
            className="project-cancel-button"
            onClick={onClose}
          >
            Cancel
          </button>
          <button
            type="button"
            className="project-primary-button"
            disabled={!file || !datasetName.trim() || reading}
            onClick={importFile}
          >
            <Upload size={15} />
            {reading ? "Reading file..." : "Import dataset"}
          </button>
        </div>
      </section>
    </div>
  );
}

/* =========================================================
   DATASET WORKSPACE
========================================================= */

function DatasetWorkspace({
  dataset,
  visualisations,
  section,
  onSectionChange,
  onBack,
  onUpdate,
  onDelete,
  onOpenAnalysis,
  onOpenVisualisations,
}: {
  dataset: Dataset;
  visualisations: VisualisationRecord[];
  section: DatasetSection;
  onSectionChange: (section: DatasetSection) => void;
  onBack: () => void;
  onUpdate: (dataset: Dataset) => void;
  onDelete: () => void;
  onOpenAnalysis: () => void;
  onOpenVisualisations: () => void;
}) {
  const FileIcon =
    dataset.format === "JSON" ? FileJson : FileSpreadsheet;

  const datasetVisualisations = visualisations.filter(
    (visualisation) => visualisation.datasetIds.includes(dataset.id),
  );

  return (
    <div className="dataset-workspace">
      <button
        className="dataset-back-button"
        type="button"
        onClick={onBack}
      >
        <ArrowLeft size={15} /> Dataset library
      </button>

      <section className="dataset-workspace-heading">
        <div className="dataset-workspace-title-row">
          <div className="dataset-workspace-mark">
            <FileIcon size={23} />
          </div>
          <div className="dataset-workspace-title-copy">
            <span className="eyebrow">DATASET WORKSPACE</span>
            <h1>{dataset.name}</h1>
          </div>
          <span className="dataset-format dataset-format-large">
            {dataset.format}
          </span>
          <span className="dataset-availability is-available">
            <span />
            {dataset.status}
          </span>
        </div>
        <p>{dataset.fileName}</p>
        <div className="dataset-meta-line">
          <span>{dataset.records.toLocaleString()} records</span>
          <span>{dataset.columns.length} columns</span>
          <span>{formatBytes(dataset.sizeBytes)}</span>
          <span>Added {formatDate(dataset.createdAt)}</span>
        </div>
      </section>

      <nav className="dataset-secondary-nav" aria-label="Dataset sections">
        {datasetSections.map(({ label, icon: Icon }) => (
          <button
            key={label}
            type="button"
            className={section === label ? "active" : ""}
            onClick={() => onSectionChange(label)}
          >
            <Icon size={16} />
            {label}
          </button>
        ))}
      </nav>

      {section === "Overview" ? (
        <DatasetOverview
          dataset={dataset}
          onSectionChange={onSectionChange}
        />
      ) : section === "Data Preview" ? (
        <DatasetPreview dataset={dataset} />
      ) : section === "Settings" ? (
        <DatasetSettings
          dataset={dataset}
          onUpdate={onUpdate}
          onDelete={onDelete}
        />
      ) : section === "Versions" ? (
        <DatasetVersions dataset={dataset} />
      ) : section === "Analysis" ? (
        <DatasetSectionPlaceholder
          title="Analysis"
          description="Create an analysis in the Analysis workspace and select this dataset as a source."
          icon={LineChart}
          actionLabel="Open Analysis"
          onAction={onOpenAnalysis}
        />
      ) : section === "ML / AI Models" ? (
        <DatasetSectionPlaceholder
          title="ML / AI Models"
          description="Models that use this dataset will be listed and managed here."
          icon={BrainCircuit}
        />
      ) : (
        <DatasetVisualisations
          visualisations={datasetVisualisations}
          onOpenVisualisations={onOpenVisualisations}
        />
      )}
    </div>
  );
}

function DatasetVisualisations({
  visualisations,
  onOpenVisualisations,
}: {
  visualisations: VisualisationRecord[];
  onOpenVisualisations: () => void;
}) {
  return (
    <div className="dataset-section-content">
      <section className="dataset-content-panel">
        <div className="dataset-panel-heading">
          <div>
            <h2>Dataset visualisations</h2>
            <p>
              Visualisations that reference this dataset. These remain
              independent workspace resources.
            </p>
          </div>
          <button
            type="button"
            onClick={onOpenVisualisations}
          >
            Open library <ArrowUpRight size={14} />
          </button>
        </div>

        {visualisations.length === 0 ? (
          <div className="dataset-module-placeholder">
            <div className="dataset-placeholder-icon">
              <BarChart3 size={23} />
            </div>
            <h2>No visualisations linked</h2>
            <p>
              Create a visualisation in the Visualisations workspace and
              select this dataset as a data source.
            </p>
            <button
              type="button"
              className="project-secondary-button"
              onClick={onOpenVisualisations}
            >
              Open Visualisations <ArrowUpRight size={14} />
            </button>
            <span className="dataset-placeholder-note">
              Visualisations can reference multiple datasets and can be
              reused across projects and analyses.
            </span>
          </div>
        ) : (
          <div className="project-connected-list">
            {visualisations.map((visualisation) => (
              <div
                className="project-connected-row"
                key={visualisation.id}
              >
                <div className="dataset-file-icon">
                  <BarChart3 size={18} />
                </div>
                <div className="project-connected-info">
                  <strong>{visualisation.name}</strong>
                  <span>
                    {visualisation.chartType} · {visualisation.status}
                  </span>
                </div>
                <button
                  type="button"
                  onClick={onOpenVisualisations}
                >
                  Open library <ArrowUpRight size={13} />
                </button>
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}

function DatasetOverview({ dataset, onSectionChange }: {
  dataset: Dataset;
  onSectionChange: (section: DatasetSection) => void;
}) {
  const previewColumns = dataset.columns.slice(0, 6);

  return (
    <div className="dataset-section-content">
      <div className="dataset-overview-stats">
        <DatasetStat
          label="Records"
          value={dataset.records.toLocaleString()}
          icon={Table2}
          detail="Rows in imported file"
        />
        <DatasetStat
          label="Columns"
          value={dataset.columns.length.toLocaleString()}
          icon={Database}
          detail="Detected data fields"
        />
        <DatasetStat
          label="File size"
          value={formatBytes(dataset.sizeBytes)}
          icon={HardDrive}
          detail="Original file size"
        />
      </div>

      <div className="dataset-overview-grid">
        <section className="dataset-content-panel">
          <div className="dataset-panel-heading">
            <div>
              <h2>Dataset structure</h2>
              <p>Fields detected in the imported file.</p>
            </div>
            <button
              type="button"
              onClick={() => onSectionChange("Data Preview")}
            >
              View data <ArrowRight size={14} />
            </button>
          </div>

          <div className="dataset-column-list">
            {dataset.columns.slice(0, 8).map((column, index) => (
              <div className="dataset-column-row" key={column}>
                <span className="dataset-column-index">
                  {String(index + 1).padStart(2, "0")}
                </span>
                <strong>{column}</strong>
                <span className="dataset-column-type">
                  Detected field
                </span>
              </div>
            ))}
            {dataset.columns.length > 8 && (
              <div className="dataset-column-more">
                + {dataset.columns.length - 8} additional columns
              </div>
            )}
          </div>
        </section>

        <section className="dataset-content-panel">
          <div className="dataset-panel-heading">
            <div>
              <h2>Resource information</h2>
              <p>Dataset metadata and availability.</p>
            </div>
          </div>

          <div className="dataset-information-list">
            <DatasetInfo label="Dataset name" value={dataset.name} />
            <DatasetInfo label="Original file" value={dataset.fileName} />
            <DatasetInfo label="Format" value={dataset.format} />
            <DatasetInfo label="Availability" value={dataset.status} />
            <DatasetInfo
              label="Date added"
              value={formatDate(dataset.createdAt)}
            />
            <DatasetInfo
              label="Last updated"
              value={formatDate(dataset.updatedAt)}
            />
          </div>
        </section>
      </div>

      <section className="dataset-content-panel dataset-overview-preview">
        <div className="dataset-panel-heading">
          <div>
            <h2>Data preview</h2>
            <p>A quick look at the first records in this dataset.</p>
          </div>
          <button
            type="button"
            onClick={() => onSectionChange("Data Preview")}
          >
            Open full preview <ArrowRight size={14} />
          </button>
        </div>

        {dataset.previewRows.length === 0 ? (
          <div className="dataset-no-preview">
            No preview records are available.
          </div>
        ) : (
          <div className="dataset-table-wrap">
            <table className="dataset-data-table">
              <thead>
                <tr>
                  {previewColumns.map((column) => (
                    <th key={column}>{column}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {dataset.previewRows.slice(0, 4).map((row, index) => (
                  <tr key={index}>
                    {previewColumns.map((column) => (
                      <td key={column}>{row[column] || "—"}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}

function DatasetInfo({ label, value }: {
  label: string;
  value: string;
}) {
  return (
    <div className="dataset-info-row">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function DatasetPreview({ dataset }: { dataset: Dataset }) {
  const [page, setPage] = useState(0);
  const pageSize = 20;
  const totalPages = Math.max(
    1,
    Math.ceil(dataset.previewRows.length / pageSize),
  );

  const visibleRows = dataset.previewRows.slice(
    page * pageSize,
    (page + 1) * pageSize,
  );

  return (
    <div className="dataset-section-content">
      <section className="dataset-content-panel dataset-preview-panel">
        <div className="dataset-panel-heading">
          <div>
            <h2>Data preview</h2>
            <p>Inspect the imported records and detected fields.</p>
          </div>
          <span className="dataset-preview-count">
            {dataset.records.toLocaleString()} total records
          </span>
        </div>

        {dataset.previewRows.length === 0 ? (
          <div className="dataset-no-preview">
            No preview records are available.
          </div>
        ) : (
          <>
            <div className="dataset-table-wrap">
              <table className="dataset-data-table">
                <thead>
                  <tr>
                    <th className="dataset-row-number">#</th>
                    {dataset.columns.map((column) => (
                      <th key={column}>{column}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {visibleRows.map((row, index) => (
                    <tr key={page * pageSize + index}>
                      <td className="dataset-row-number">
                        {page * pageSize + index + 1}
                      </td>
                      {dataset.columns.map((column) => (
                        <td key={column} title={row[column]}>
                          {row[column] || "—"}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="dataset-pagination">
              <span>
                Showing {page * pageSize + 1}–
                {Math.min(
                  (page + 1) * pageSize,
                  dataset.previewRows.length,
                )}{" "}
                of {dataset.previewRows.length} preview records
              </span>
              <div>
                <button
                  type="button"
                  disabled={page === 0}
                  onClick={() =>
                    setPage((current) => Math.max(0, current - 1))
                  }
                >
                  Previous
                </button>
                <span>
                  Page {page + 1} of {totalPages}
                </span>
                <button
                  type="button"
                  disabled={page >= totalPages - 1}
                  onClick={() =>
                    setPage((current) =>
                      Math.min(totalPages - 1, current + 1),
                    )
                  }
                >
                  Next
                </button>
              </div>
            </div>
          </>
        )}

        <p className="dataset-local-note">
          The current preview is limited to the first 100 records read during
          import. Full-scale data processing will be handled by the backend
          in a later development phase.
        </p>
      </section>
    </div>
  );
}

function DatasetVersions({ dataset }: { dataset: Dataset }) {
  return (
    <div className="dataset-section-content">
      <section className="dataset-content-panel dataset-versions-panel">
        <div className="dataset-panel-heading">
          <div>
            <h2>Version history</h2>
            <p>Track changes and revisions to this dataset.</p>
          </div>
        </div>
        <div className="dataset-version-row">
          <div className="dataset-version-marker">
            <Check size={14} />
          </div>
          <div className="dataset-version-copy">
            <strong>Version 1 · Initial import</strong>
            <span>{dataset.fileName}</span>
            <small>
              {formatDate(dataset.createdAt)} ·{" "}
              {dataset.records.toLocaleString()} records ·{" "}
              {dataset.columns.length} columns
            </small>
          </div>
          <span className="dataset-current-version">Current</span>
        </div>
        <p className="dataset-local-note">
          Version snapshots and rollback functionality will be introduced
          with backend storage.
        </p>
      </section>
    </div>
  );
}

function DatasetSettings({ dataset, onUpdate, onDelete }: {
  dataset: Dataset;
  onUpdate: (dataset: Dataset) => void;
  onDelete: () => void;
}) {
  const [name, setName] = useState(dataset.name);
  const [saved, setSaved] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);

  function save() {
    if (!name.trim()) return;

    onUpdate({
      ...dataset,
      name: name.trim(),
      updatedAt: new Date().toISOString(),
    });

    setSaved(true);
  }

  return (
    <div className="dataset-section-content">
      <section className="dataset-content-panel dataset-settings-panel">
        <div className="dataset-panel-heading">
          <div>
            <h2>Dataset details</h2>
            <p>
              Manage the name and metadata of this workspace resource.
            </p>
          </div>
        </div>

        <label>
          Dataset name
          <input
            value={name}
            onChange={(event) => {
              setName(event.target.value);
              setSaved(false);
            }}
            maxLength={100}
          />
        </label>

        <div className="dataset-information-list dataset-settings-information">
          <DatasetInfo
            label="Original filename"
            value={dataset.fileName}
          />
          <DatasetInfo label="File format" value={dataset.format} />
          <DatasetInfo
            label="Records"
            value={dataset.records.toLocaleString()}
          />
          <DatasetInfo
            label="Columns"
            value={dataset.columns.length.toLocaleString()}
          />
          <DatasetInfo
            label="File size"
            value={formatBytes(dataset.sizeBytes)}
          />
        </div>

        <div className="project-settings-footer">
          {saved && (
            <span className="project-saved">
              <Check size={14} /> Changes saved locally
            </span>
          )}
          <button
            className="project-primary-button"
            type="button"
            disabled={!name.trim()}
            onClick={save}
          >
            Save changes
          </button>
        </div>

        <p className="dataset-local-note">
          Metadata changes currently exist only in this browser session.
        </p>
      </section>

      <section className="dataset-content-panel dataset-danger-panel">
        <div>
          <h2>Delete dataset</h2>
          <p>
            Remove this dataset from the workspace and disconnect it from
            any projects that reference it.
          </p>
        </div>

        {!confirmDelete ? (
          <button
            type="button"
            className="dataset-delete-button"
            onClick={() => setConfirmDelete(true)}
          >
            <Trash2 size={15} /> Delete dataset
          </button>
        ) : (
          <div className="dataset-delete-confirm">
            <span>
              Are you sure? This action cannot be undone in the current
              session.
            </span>
            <button
              type="button"
              className="project-cancel-button"
              onClick={() => setConfirmDelete(false)}
            >
              Cancel
            </button>
            <button
              type="button"
              className="dataset-delete-button"
              onClick={onDelete}
            >
              Confirm delete
            </button>
          </div>
        )}
      </section>
    </div>
  );
}

function DatasetSectionPlaceholder({ title, description, icon: Icon, actionLabel, onAction }: {
  title: string;
  description: string;
  icon: LucideIcon;
  actionLabel?: string;
  onAction?: () => void;
}) {
  return (
    <div className="dataset-section-content">
      <section className="dataset-content-panel dataset-module-placeholder">
        <div className="dataset-placeholder-icon">
          <Icon size={23} />
        </div>
        <h2>{title}</h2>
        <p>{description}</p>
        {actionLabel && onAction && (
          <button
            type="button"
            className="project-secondary-button"
            onClick={onAction}
          >
            {actionLabel}<ArrowUpRight size={14} />
          </button>
        )}
        <span className="dataset-placeholder-note">
          This section will be developed as part of the Orvyn V2 workflow.
        </span>
      </section>
    </div>
  );
}

/* =========================================================
   GENERAL PLACEHOLDERS AND UTILITIES
========================================================= */

function ModulePlaceholder({ page }: { page: string }) {
  const descriptions: Record<string, string> = {
    "ML / AI Models": "Develop, train and evaluate machine learning models.",
    Visualisations: "Create meaningful visual representations of your data.",
    Insights: "Discover patterns and communicate analytical findings.",
    Teams: "Manage collaborative workspaces and team members.",
    Settings: "Configure your workspace and application preferences.",
  };

  return (
    <div className="module-placeholder">
      <span className="eyebrow">ORVYN WORKSPACE</span>
      <h1>{page}</h1>
      <p>
        {descriptions[page] ??
          `The ${page} module will be developed as part of the Orvyn V2 workflow.`}
      </p>
      <div className="placeholder-note">
        <Lightbulb size={20} />
        <div>
          <strong>Module development</strong>
          <span>
            The user workflow, interface requirements and functionality will
            be established before backend implementation.
          </span>
        </div>
      </div>
    </div>
  );
}

function parseCSV(content: string): {
  columns: string[];
  rows: Record<string, string>[];
} {
  const lines: string[][] = [];
  let row: string[] = [];
  let cell = "";
  let insideQuotes = false;

  for (let index = 0; index < content.length; index++) {
    const character = content[index];
    const next = content[index + 1];

    if (character === '"' && insideQuotes && next === '"') {
      cell += '"';
      index++;
    } else if (character === '"') {
      insideQuotes = !insideQuotes;
    } else if (character === "," && !insideQuotes) {
      row.push(cell);
      cell = "";
    } else if (
      (character === "\n" || character === "\r") &&
      !insideQuotes
    ) {
      if (character === "\r" && next === "\n") index++;
      row.push(cell);
      if (row.some((value) => value.trim() !== "")) {
        lines.push(row);
      }
      row = [];
      cell = "";
    } else {
      cell += character;
    }
  }

  row.push(cell);
  if (row.some((value) => value.trim() !== "")) {
    lines.push(row);
  }

  if (lines.length === 0) {
    return { columns: [], rows: [] };
  }

  const columns = lines[0].map(
    (value, index) => value.trim() || `Column ${index + 1}`,
  );

  const rows = lines.slice(1).map((values) => {
    const converted: Record<string, string> = {};

    columns.forEach((column, index) => {
      converted[column] = values[index]?.trim() ?? "";
    });

    return converted;
  });

  return { columns, rows };
}

function formatBytes(bytes: number): string {
  if (bytes === 0) return "0 B";
  if (bytes < 1024) return `${bytes} B`;

  const units = ["KB", "MB", "GB", "TB"];
  let value = bytes / 1024;
  let unitIndex = 0;

  while (value >= 1024 && unitIndex < units.length - 1) {
    value /= 1024;
    unitIndex++;
  }

  return `${value.toFixed(value >= 10 ? 1 : 2)} ${units[unitIndex]}`;
}

function formatDate(value: string) {
  return new Intl.DateTimeFormat("en", {
    day: "numeric",
    month: "short",
    year: "numeric",
  }).format(new Date(value));
}

export default App;