
import { useMemo, useState, type FormEvent } from "react";
import {
  Activity,
  ArrowLeft,
  ArrowRight,
  BarChart3,
  Check,
  Clock3,
  Database,
  FileSpreadsheet,
  LineChart,
  MoreHorizontal,
  Plus,
  Search,
  Settings2,
  Table2,
  Trash2,
  X,
} from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart as RechartsLineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";
import "./Visualisations.css";

/* =========================================================
   TYPES
========================================================= */

export type VisualisationStatus =
  | "Draft"
  | "In progress"
  | "Completed"
  | "Archived";

export type VisualisationAppearance = {
  palette: string;
  showLegend: boolean;
  showGrid: boolean;
  showLabels: boolean;
  smoothLine: boolean;
  decimals: number;
};

export type VisualisationRecord = {
  id: string;
  name: string;
  description: string;
  chartType: string;
  status: VisualisationStatus;
  datasetIds: string[];
  analysisIds: string[];
  projectId: string;
  sourceDatasetId?: string;
  xAxis: string;
  yAxis: string;
  zAxis?: string;
  aggregation: string;
  appearance?: VisualisationAppearance;
  createdAt: string;
  updatedAt: string;
};

export type VisualisationDataset = {
  id: string;
  name: string;
  format: string;
  records: number;
  columns: string[];
  previewRows: Record<string, string>[];
};

export type VisualisationProject = {
  id: string;
  name: string;
};

export type VisualisationAnalysis = {
  id: string;
  name: string;
};

type Props = {
  visualisations: VisualisationRecord[];
  datasets: VisualisationDataset[];
  projects: VisualisationProject[];
  analyses: VisualisationAnalysis[];
  onCreate: (visualisation: VisualisationRecord) => void;
  onUpdate: (visualisation: VisualisationRecord) => void;
  onDelete: (id: string) => void;
};

type Section =
  | "Overview"
  | "Editor"
  | "Data"
  | "Appearance"
  | "Results"
  | "Settings";

type NumericPoint = {
  x: number;
  y: number;
  z?: number;
  label: string;
};



const chartTypes = [
  "Bar chart",
  "Horizontal bar chart",
  "Grouped bar chart",
  "Stacked bar chart",
  "Line chart",
  "Area chart",
  "Scatter plot",
  "Bubble chart",
  "Pie chart",
  "Doughnut chart",
  "Histogram",
  "Box plot",
  "Stem-and-leaf plot",
  "Dot plot",
  "Frequency polygon",
  "Ogive",
  "Pareto chart",
  "Density plot",
  "Violin plot",
  "Q-Q plot",
  "Correlation heatmap",
  "Regression plot",
  "Residual plot",
  "ECDF",
  "3D scatter plot",
  "3D surface plot",
];

const sections: { label: Section; icon: typeof LineChart }[] = [
  { label: "Overview", icon: LineChart },
  { label: "Editor", icon: BarChart3 },
  { label: "Data", icon: Database },
  { label: "Appearance", icon: Settings2 },
  { label: "Results", icon: Activity },
  { label: "Settings", icon: Settings2 },
];

const palettes: Record<string, string[]> = {
  "Orvyn": [
    "#536F60",
    "#879B8B",
    "#B5C3B8",
    "#C7B99B",
    "#7D8998",
    "#A7B1BD",
  ],
  "Earth": [
    "#66785F",
    "#A1A77B",
    "#C5AE82",
    "#98765D",
    "#B5A69A",
    "#7B8B83",
  ],
  "Monochrome": [
    "#303D38",
    "#56645E",
    "#7B8982",
    "#A1ACA5",
    "#C0C8C2",
    "#D7DDD8",
  ],
  "Warm": [
    "#9B684E",
    "#C28C68",
    "#D8B68C",
    "#9D876D",
    "#786B61",
    "#C4B7A8",
  ],
};

const defaultAppearance: VisualisationAppearance = {
  palette: "Orvyn",
  showLegend: true,
  showGrid: true,
  showLabels: true,
  smoothLine: true,
  decimals: 2,
};

const distributionTypes = [
  "Histogram",
  "Box plot",
  "Stem-and-leaf plot",
  "Dot plot",
  "Frequency polygon",
  "Ogive",
  "Density plot",
  "Violin plot",
  "Q-Q plot",
  "ECDF",
];

const categoryTypes = [
  "Bar chart",
  "Horizontal bar chart",
  "Grouped bar chart",
  "Stacked bar chart",
  "Pie chart",
  "Doughnut chart",
  "Pareto chart",
];

const relationshipTypes = [
  "Scatter plot",
  "Bubble chart",
  "Correlation heatmap",
  "Regression plot",
  "Residual plot",
  "3D scatter plot",
  "3D surface plot",
];

/* =========================================================
   DATA AND STATISTICAL UTILITIES
========================================================= */

function toNumber(value: unknown): number | null {
  if (value === null || value === undefined || value === "") {
    return null;
  }

  if (typeof value === "number") {
    return Number.isFinite(value) ? value : null;
  }

  const cleaned = String(value)
    .trim()
    .replace(/,/g, "")
    .replace(/[$£€¥₹%]/g, "");

  if (!cleaned) return null;

  const result = Number(cleaned);

  return Number.isFinite(result) ? result : null;
}

function getNumericColumns(dataset: VisualisationDataset | null) {
  if (!dataset || dataset.previewRows.length === 0) return [];

  return dataset.columns.filter((column) => {
    const values = dataset.previewRows
      .map((row) => toNumber(row[column]))
      .filter((value): value is number => value !== null);

    return values.length > 0;
  });
}

function getNumericValues(
  rows: Record<string, string>[],
  column: string,
) {
  return rows
    .map((row) => toNumber(row[column]))
    .filter((value): value is number => value !== null);
}

function mean(values: number[]) {
  if (!values.length) return 0;
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

function variance(values: number[]) {
  if (values.length < 2) return 0;

  const average = mean(values);

  return (
    values.reduce((sum, value) => sum + (value - average) ** 2, 0) /
    (values.length - 1)
  );
}

function standardDeviation(values: number[]) {
  return Math.sqrt(variance(values));
}

function quantile(values: number[], probability: number) {
  if (!values.length) return 0;

  const sorted = [...values].sort((a, b) => a - b);
  const position = (sorted.length - 1) * probability;
  const lower = Math.floor(position);
  const upper = Math.ceil(position);

  if (lower === upper) return sorted[lower];

  const fraction = position - lower;

  return (
    sorted[lower] * (1 - fraction) +
    sorted[upper] * fraction
  );
}

function pearsonCorrelation(x: number[], y: number[]) {
  const length = Math.min(x.length, y.length);

  if (length < 2) return 0;

  const xs = x.slice(0, length);
  const ys = y.slice(0, length);

  const averageX = mean(xs);
  const averageY = mean(ys);

  const numerator = xs.reduce(
    (sum, value, index) =>
      sum + (value - averageX) * (ys[index] - averageY),
    0,
  );

  const denominator = Math.sqrt(
    xs.reduce((sum, value) => sum + (value - averageX) ** 2, 0) *
      ys.reduce((sum, value) => sum + (value - averageY) ** 2, 0),
  );

  return denominator === 0 ? 0 : numerator / denominator;
}

function linearRegression(points: NumericPoint[]) {
  if (points.length < 2) return null;

  const xs = points.map((point) => point.x);
  const ys = points.map((point) => point.y);

  const averageX = mean(xs);
  const averageY = mean(ys);

  const denominator = xs.reduce(
    (sum, value) => sum + (value - averageX) ** 2,
    0,
  );

  if (denominator === 0) return null;

  const slope =
    xs.reduce(
      (sum, value, index) =>
        sum + (value - averageX) * (ys[index] - averageY),
      0,
    ) / denominator;

  const intercept = averageY - slope * averageX;
  const predicted = xs.map((value) => slope * value + intercept);
  const residuals = ys.map((value, index) => value - predicted[index]);

  return {
    slope,
    intercept,
    predicted,
    residuals,
    rSquared:
      variance(ys) === 0
        ? 0
        : 1 -
          residuals.reduce((sum, value) => sum + value ** 2, 0) /
            ys.reduce((sum, value) => sum + (value - averageY) ** 2, 0),
  };
}

function inverseNormal(p: number) {
  const a = [
    -39.6968302866538,
    220.946098424521,
    -275.928510446969,
    138.357751867269,
    -30.6647980661472,
    2.50662827745924,
  ];

  const b = [
    -54.4760987982241,
    161.585836858041,
    -155.698979859887,
    66.8013118877197,
    -13.2806815528857,
  ];

  const c = [
    -0.00778489400243029,
    -0.322396458041136,
    -2.40075827716184,
    -2.54973253934373,
    4.37466414146497,
    2.93816398269878,
  ];

  const d = [
    0.00778469570904146,
    0.32246712907004,
    2.445134137143,
    3.75440866190742,
  ];

  const low = 0.02425;
  const high = 1 - low;

  if (p <= 0 || p >= 1) return 0;

  if (p < low) {
    const q = Math.sqrt(-2 * Math.log(p));

    return (
      (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q +
        c[4]) *
        q +
        c[5]) /
      ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    );
  }

  if (p > high) {
    const q = Math.sqrt(-2 * Math.log(1 - p));

    return -(
      (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q +
        c[4]) *
        q +
        c[5]) /
      ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    );
  }

  const q = p - 0.5;
  const r = q * q;

  return (
    (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r +
      a[4]) *
      r +
      a[5]) *
    q /
    (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r +
      b[4]) *
      r +
      1)
  );
}

function makeBins(values: number[], requestedBins?: number) {
  if (!values.length) return [];

  const minimum = Math.min(...values);
  const maximum = Math.max(...values);

  if (minimum === maximum) {
    return [{
      start: minimum - 0.5,
      end: maximum + 0.5,
      midpoint: minimum,
      count: values.length,
    }];
  }

  const binCount =
    requestedBins ??
    Math.max(1, Math.min(20, Math.ceil(Math.sqrt(values.length))));

  const width = (maximum - minimum) / binCount;

  return Array.from({ length: binCount }, (_, index) => {
    const start = minimum + index * width;
    const end = index === binCount - 1 ? maximum : start + width;

    return {
      start,
      end,
      midpoint: (start + end) / 2,
      count: values.filter(
        (value) =>
          value >= start &&
          (index === binCount - 1 ? value <= end : value < end),
      ).length,
    };
  });
}

function getPoints(
  rows: Record<string, string>[],
  xAxis: string,
  yAxis: string,
  zAxis?: string,
): NumericPoint[] {
  return rows.flatMap((row, index) => {
    const x = toNumber(row[xAxis]);
    const y = toNumber(row[yAxis]);
    const z = zAxis ? toNumber(row[zAxis]) : undefined;

    if (x === null || y === null) return [];

    return [{
      x,
      y,
      z: z ?? undefined,
      label: String(row[xAxis] ?? index + 1),
    }];
  });
}

function getCategoryData(
  rows: Record<string, string>[],
  xAxis: string,
  yAxis: string,
  aggregation: string,
) {
  const grouped = new Map<string, number[]>();

  rows.forEach((row) => {
    const key = String(row[xAxis] ?? "").trim();

    if (!key) return;

    const current = grouped.get(key) ?? [];
    const value = toNumber(row[yAxis]);

    if (value !== null) current.push(value);

    grouped.set(key, current);
  });

  return Array.from(grouped.entries()).map(([name, values]) => {
    let value = values.length;

    if (aggregation === "Sum") {
      value = values.reduce((sum, item) => sum + item, 0);
    } else if (aggregation === "Average") {
      value = mean(values);
    } else if (aggregation === "Minimum") {
      value = values.length ? Math.min(...values) : 0;
    } else if (aggregation === "Maximum") {
      value = values.length ? Math.max(...values) : 0;
    } else if (aggregation === "None") {
      value = values[0] ?? 0;
    }

    return {
      name,
      value,
      count: values.length,
    };
  });
}

function getMultiSeriesData(
  rows: Record<string, string>[],
  xAxis: string,
  columns: string[],
) {
  const groups = new Map<string, Record<string, number>>();

  rows.forEach((row) => {
    const name = String(row[xAxis] ?? "").trim();
    if (!name) return;

    const current = groups.get(name) ?? {};

    columns.forEach((column) => {
      const value = toNumber(row[column]);
      if (value !== null) {
        current[column] = (current[column] ?? 0) + value;
      }
    });

    groups.set(name, current);
  });

  return Array.from(groups.entries()).map(([name, values]) => ({
    name,
    ...values,
  }));
}

function getAppearance(visualisation: VisualisationRecord) {
  return {
    ...defaultAppearance,
    ...visualisation.appearance,
  };
}

/* =========================================================
   MAIN MODULE
========================================================= */

export default function Visualisations({
  visualisations,
  datasets,
  projects,
  analyses,
  onCreate,
  onUpdate,
  onDelete,
}: Props) {
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [createOpen, setCreateOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [typeFilter, setTypeFilter] = useState("All");
  const [statusFilter, setStatusFilter] = useState("All");
  const [sort, setSort] = useState("recent");
  const [view, setView] = useState<"grid" | "list">("grid");
  const [section, setSection] = useState<Section>("Overview");

  const selected =
    visualisations.find((item) => item.id === selectedId) ?? null;

  const filtered = useMemo(
    () =>
      visualisations
        .filter((item) =>
          statusFilter === "All" ? true : item.status === statusFilter,
        )
        .filter((item) =>
          typeFilter === "All" ? true : item.chartType === typeFilter,
        )
        .filter((item) =>
          `${item.name} ${item.description} ${item.chartType}`
            .toLowerCase()
            .includes(query.toLowerCase()),
        )
        .sort((a, b) =>
          sort === "name"
            ? a.name.localeCompare(b.name)
            : new Date(b.updatedAt).getTime() -
              new Date(a.updatedAt).getTime(),
        ),
    [visualisations, query, statusFilter, typeFilter, sort],
  );

  const completed = visualisations.filter(
    (item) => item.status === "Completed",
  ).length;

  const drafts = visualisations.filter(
    (item) => item.status === "Draft",
  ).length;

  const inProgress = visualisations.filter(
    (item) => item.status === "In progress",
  ).length;

  function openVisualisation(id: string) {
    setSelectedId(id);
    setSection("Overview");
  }

  function updateSelected(changes: Partial<VisualisationRecord>) {
    if (!selected) return;

    onUpdate({
      ...selected,
      ...changes,
      updatedAt: new Date().toISOString(),
    });
  }

  if (selected) {
    const linkedDatasets = datasets.filter((dataset) =>
      selected.datasetIds.includes(dataset.id),
    );

    const linkedAnalyses = analyses.filter((analysis) =>
      selected.analysisIds.includes(analysis.id),
    );

    const linkedProject = projects.find(
      (project) => project.id === selected.projectId,
    );

    return (
      <div className="visualisations-page">
        <button
          className="visualisations-back"
          type="button"
          onClick={() => setSelectedId(null)}
        >
          <ArrowLeft size={15} />
          Visualisations library
        </button>

        <section className="visualisations-workspace-heading">
          <div className="visualisations-workspace-title">
            <div className="visualisations-mark">
              <BarChart3 size={22} />
            </div>

            <div>
              <span className="eyebrow">VISUALISATION WORKSPACE</span>
              <h1>{selected.name}</h1>
            </div>

            <VisualisationStatusPill status={selected.status} />
          </div>

          <p>{selected.description || "No description added."}</p>

          <div className="visualisations-meta">
            <span>{selected.chartType}</span>
            <span>{linkedDatasets.length} linked datasets</span>
            <span>{linkedAnalyses.length} linked analyses</span>
            <span>{linkedProject?.name ?? "Independent visualisation"}</span>
          </div>
        </section>

        <nav className="visualisations-section-nav">
          {sections.map(({ label, icon: Icon }) => (
            <button
              key={label}
              type="button"
              className={section === label ? "active" : ""}
              onClick={() => setSection(label)}
            >
              <Icon size={16} />
              {label}
            </button>
          ))}
        </nav>

        <div className="visualisations-section-content">
          {section === "Overview" && (
            <VisualisationOverview
              visualisation={selected}
              datasets={linkedDatasets}
              analyses={linkedAnalyses}
              projectName={linkedProject?.name}
              onSectionChange={setSection}
            />
          )}

          {section === "Editor" && (
            <VisualisationEditor
              visualisation={selected}
              datasets={linkedDatasets}
              onUpdate={updateSelected}
            />
          )}

          {section === "Data" && (
            <VisualisationData
              visualisation={selected}
              datasets={datasets}
              onUpdate={updateSelected}
            />
          )}

          {section === "Appearance" && (
            <AppearancePanel
              visualisation={selected}
              onUpdate={updateSelected}
            />
          )}

          {section === "Results" && (
            <VisualisationResults
              visualisation={selected}
              datasets={linkedDatasets}
            />
          )}

          {section === "Settings" && (
            <VisualisationSettings
              visualisation={selected}
              projects={projects}
              analyses={analyses}
              onUpdate={onUpdate}
              onDelete={() => {
                onDelete(selected.id);
                setSelectedId(null);
              }}
            />
          )}
        </div>

        <footer className="page-footer">
          <span>NEXORA ORVYN</span>
          <span>VISUALISATION WORKSPACE · V2.0.0</span>
        </footer>
      </div>
    );
  }

  return (
    <div className="visualisations-page">
      <section className="visualisations-heading">
        <div>
          <span className="eyebrow">WORKSPACE / ANALYTICS</span>
          <h1>Visualisations</h1>
          <p>
            Create, configure and manage statistical charts and analytical
            visualisations across your workspace.
          </p>
        </div>

        <button
          className="visualisations-primary"
          type="button"
          onClick={() => setCreateOpen(true)}
        >
          <Plus size={16} />
          New visualisation
        </button>
      </section>

      <section className="visualisations-stats">
        <VisualisationStat
          label="Total visualisations"
          value={visualisations.length}
          icon={BarChart3}
        />
        <VisualisationStat
          label="In progress"
          value={inProgress}
          icon={Activity}
        />
        <VisualisationStat
          label="Completed"
          value={completed}
          icon={Check}
        />
        <VisualisationStat
          label="Drafts"
          value={drafts}
          icon={Clock3}
        />
      </section>

      <section className="visualisations-library">
        <div className="visualisations-library-heading">
          <div>
            <h2>Visualisation library</h2>
            <p>
              {visualisations.length}{" "}
              {visualisations.length === 1
                ? "visualisation"
                : "visualisations"}{" "}
              in this workspace
            </p>
          </div>
        </div>

        <div className="visualisations-toolbar">
          <label className="visualisations-search">
            <Search size={16} />
            <input
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Search visualisations..."
            />
          </label>

          <div className="visualisations-filters">
            <select
              value={statusFilter}
              onChange={(event) => setStatusFilter(event.target.value)}
            >
              <option value="All">All statuses</option>
              <option value="Draft">Draft</option>
              <option value="In progress">In progress</option>
              <option value="Completed">Completed</option>
              <option value="Archived">Archived</option>
            </select>

            <select
              value={typeFilter}
              onChange={(event) => setTypeFilter(event.target.value)}
            >
              <option value="All">All chart types</option>
              {chartTypes.map((type) => (
                <option key={type} value={type}>
                  {type}
                </option>
              ))}
            </select>

            <select
              value={sort}
              onChange={(event) => setSort(event.target.value)}
            >
              <option value="recent">Recently updated</option>
              <option value="name">Name</option>
            </select>

            <div className="visualisations-view-toggle">
              <button
                type="button"
                className={view === "grid" ? "selected" : ""}
                onClick={() => setView("grid")}
                aria-label="Grid view"
              >
                <Table2 size={16} />
              </button>

              <button
                type="button"
                className={view === "list" ? "selected" : ""}
                onClick={() => setView("list")}
                aria-label="List view"
              >
                <MoreHorizontal size={16} />
              </button>
            </div>
          </div>
        </div>

        {filtered.length === 0 ? (
          <div className="visualisations-empty">
            <div className="visualisations-empty-icon">
              <BarChart3 size={25} />
            </div>

            <h3>
              {visualisations.length === 0
                ? "Your visualisation library is empty"
                : "No matching visualisations"}
            </h3>

            <p>
              {visualisations.length === 0
                ? "Create your first visualisation to begin exploring your data graphically."
                : "Try changing your search or filters."}
            </p>

            {visualisations.length === 0 && (
              <button
                className="visualisations-primary"
                type="button"
                onClick={() => setCreateOpen(true)}
              >
                <Plus size={15} />
                Create your first visualisation
              </button>
            )}
          </div>
        ) : (
          <div
            className={
              view === "grid"
                ? "visualisations-card-grid"
                : "visualisations-list"
            }
          >
            {filtered.map((item) => (
              <article className="visualisation-card" key={item.id}>
                <div className="visualisation-card-top">
                  <div className="visualisation-card-icon">
                    <BarChart3 size={19} />
                  </div>

                  <VisualisationStatusPill status={item.status} />

                  <button
                    className="visualisation-more"
                    type="button"
                    title="Visualisation options"
                    aria-label={`Options for ${item.name}`}
                    onClick={() => openVisualisation(item.id)}
                  >
                    <MoreHorizontal size={18} />
                  </button>
                </div>

                <button
                  className="visualisation-card-title"
                  type="button"
                  onClick={() => openVisualisation(item.id)}
                >
                  {item.name}
                </button>

                <p className="visualisation-card-description">
                  {item.description || "No description added."}
                </p>

                <div className="visualisation-card-type">
                  {item.chartType}
                </div>

                <div className="visualisation-card-resources">
                  <span>
                    <Database size={14} />
                    {item.datasetIds.length} datasets
                  </span>
                  <span>
                    <LineChart size={14} />
                    {item.analysisIds.length} analyses
                  </span>
                  <span>
                    <Clock3 size={13} />
                    {formatDate(item.updatedAt)}
                  </span>
                </div>

                <div className="visualisation-card-footer">
                  <span>
                    {projects.find(
                      (project) => project.id === item.projectId,
                    )?.name ?? "Independent"}
                  </span>

                  <button
                    type="button"
                    onClick={() => openVisualisation(item.id)}
                  >
                    Open visualisation
                    <ArrowRight size={14} />
                  </button>
                </div>
              </article>
            ))}
          </div>
        )}
      </section>

      <footer className="page-footer">
        <span>NEXORA ORVYN</span>
        <span>VISUALISATION LIBRARY · V2.0.0</span>
      </footer>

      {createOpen && (
        <CreateVisualisationModal
          datasets={datasets}
          projects={projects}
          analyses={analyses}
          onClose={() => setCreateOpen(false)}
          onCreate={(visualisation) => {
            onCreate(visualisation);
            setCreateOpen(false);
            openVisualisation(visualisation.id);
          }}
        />
      )}
    </div>
  );
}

/* =========================================================
   SHARED UI
========================================================= */

function VisualisationStat({
  label,
  value,
  icon: Icon,
}: {
  label: string;
  value: number;
  icon: typeof BarChart3;
}) {
  return (
    <div className="visualisation-stat">
      <div className="visualisation-stat-icon">
        <Icon size={18} />
      </div>
      <div>
        <span>{label}</span>
        <strong>{value}</strong>
      </div>
    </div>
  );
}

function VisualisationStatusPill({
  status,
}: {
  status: VisualisationStatus;
}) {
  return (
    <span
      className={`visualisation-status status-${status
        .toLowerCase()
        .replace(" ", "-")}`}
    >
      {status}
    </span>
  );
}

function DetailRow({
  label,
  value,
}: {
  label: string;
  value: string;
}) {
  return (
    <div className="visualisations-detail-row">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

/* =========================================================
   OVERVIEW
========================================================= */

function VisualisationOverview({
  visualisation,
  datasets,
  analyses,
  projectName,
  onSectionChange,
}: {
  visualisation: VisualisationRecord;
  datasets: VisualisationDataset[];
  analyses: VisualisationAnalysis[];
  projectName?: string;
  onSectionChange: (section: Section) => void;
}) {
  const sourceDataset = datasets.find(
    (dataset) => dataset.id === visualisation.sourceDatasetId,
  );

  return (
    <div className="visualisations-content">
      <div className="visualisations-overview-stats">
        <VisualisationStat
          label="Linked datasets"
          value={datasets.length}
          icon={Database}
        />
        <VisualisationStat
          label="Linked analyses"
          value={analyses.length}
          icon={LineChart}
        />
        <VisualisationStat
          label="Chart type"
          value={1}
          icon={BarChart3}
        />
      </div>

      <div className="visualisations-overview-grid">
        <section className="visualisations-panel">
          <div className="visualisations-panel-heading">
            <div>
              <h2>Visualisation configuration</h2>
              <p>Current resource configuration and associations.</p>
            </div>
          </div>

          <DetailRow label="Chart type" value={visualisation.chartType} />
          <DetailRow label="Project" value={projectName ?? "Independent"} />
          <DetailRow label="Status" value={visualisation.status} />
          <DetailRow
            label="Source dataset"
            value={sourceDataset?.name ?? "Not selected"}
          />
          <DetailRow label="X variable" value={visualisation.xAxis || "Not set"} />
          <DetailRow label="Y variable" value={visualisation.yAxis || "Not set"} />
          <DetailRow label="Z variable" value={visualisation.zAxis || "Not set"} />
          <DetailRow
            label="Last updated"
            value={formatDate(visualisation.updatedAt)}
          />
        </section>

        <section className="visualisations-panel">
          <div className="visualisations-panel-heading">
            <div>
              <h2>Connected datasets</h2>
              <p>Data resources available to this visualisation.</p>
            </div>

            <button type="button" onClick={() => onSectionChange("Data")}>
              Manage data <ArrowRight size={14} />
            </button>
          </div>

          {datasets.length === 0 ? (
            <div className="visualisations-inline-empty">
              <Database size={19} />
              <span>No datasets connected.</span>
            </div>
          ) : (
            datasets.map((dataset) => (
              <div className="visualisations-dataset-row" key={dataset.id}>
                <div className="visualisations-dataset-icon">
                  <FileSpreadsheet size={18} />
                </div>

                <div>
                  <strong>{dataset.name}</strong>
                  <span>
                    {dataset.format} · {dataset.records.toLocaleString()} records
                  </span>
                </div>
              </div>
            ))
          )}
        </section>
      </div>

      <section className="visualisations-panel">
        <div className="visualisations-panel-heading">
          <div>
            <h2>Continue configuring</h2>
            <p>Configure the chart, its data mappings and presentation.</p>
          </div>
        </div>

        <div className="visualisations-next-actions">
          <button type="button" onClick={() => onSectionChange("Editor")}>
            <BarChart3 size={18} />
            <span>
              <strong>Open chart editor</strong>
              <small>Choose chart type and map variables.</small>
            </span>
            <ArrowRight size={15} />
          </button>

          <button type="button" onClick={() => onSectionChange("Appearance")}>
            <Settings2 size={18} />
            <span>
              <strong>Configure appearance</strong>
              <small>Adjust chart presentation and styling.</small>
            </span>
            <ArrowRight size={15} />
          </button>
        </div>
      </section>
    </div>
  );
}

/* =========================================================
   EDITOR
========================================================= */

function VisualisationEditor({
  visualisation,
  datasets,
  onUpdate,
}: {
  visualisation: VisualisationRecord;
  datasets: VisualisationDataset[];
  onUpdate: (changes: Partial<VisualisationRecord>) => void;
}) {
  const dataset =
    datasets.find(
      (item) => item.id === visualisation.sourceDatasetId,
    ) ??
    datasets[0] ??
    null;

  const numericColumns = getNumericColumns(dataset);
  const allColumns = dataset?.columns ?? [];

  const isDistribution = distributionTypes.includes(visualisation.chartType);
  const isCategory = categoryTypes.includes(visualisation.chartType);
  const isRelationship = relationshipTypes.includes(visualisation.chartType);

  const needsX = !isDistribution || visualisation.chartType === "Q-Q plot";
  const needsY = true;
  const needsZ = [
    "Bubble chart",
    "3D scatter plot",
    "3D surface plot",
  ].includes(visualisation.chartType);

  function changeDataset(id: string) {
    onUpdate({
      sourceDatasetId: id,
      xAxis: "",
      yAxis: "",
      zAxis: "",
    });
  }

  return (
    <div className="visualisations-content">
      <div className="visualisations-section-intro">
        <h2>Chart editor</h2>
        <p>
          Configure the chart type, data source and variable mappings.
        </p>
      </div>

      <section className="visualisations-panel visualisations-editor-panel">
        <label className="visualisations-field">
          <span>Chart type</span>
          <select
            value={visualisation.chartType}
            onChange={(event) =>
              onUpdate({ chartType: event.target.value })
            }
          >
            {chartTypes.map((type) => (
              <option key={type}>{type}</option>
            ))}
          </select>
        </label>

        <label className="visualisations-field">
          <span>Source dataset</span>
          <select
            value={dataset?.id ?? ""}
            onChange={(event) => changeDataset(event.target.value)}
          >
            <option value="">Select a dataset</option>
            {datasets.map((item) => (
              <option key={item.id} value={item.id}>
                {item.name}
              </option>
            ))}
          </select>
        </label>

        {needsX && (
          <label className="visualisations-field">
            <span>
              {isDistribution
                ? "X-axis / observation variable"
                : "X-axis / category variable"}
            </span>
            <select
              value={visualisation.xAxis}
              onChange={(event) => onUpdate({ xAxis: event.target.value })}
            >
              <option value="">Select a column</option>
              {allColumns.map((column) => (
                <option key={column}>{column}</option>
              ))}
            </select>
          </label>
        )}

        {needsY && (
          <label className="visualisations-field">
            <span>
              {isDistribution
                ? "Numerical variable"
                : "Y-axis / value variable"}
            </span>
            <select
              value={visualisation.yAxis}
              onChange={(event) => onUpdate({ yAxis: event.target.value })}
            >
              <option value="">Select a numerical column</option>
              {numericColumns.map((column) => (
                <option key={column}>{column}</option>
              ))}
            </select>
          </label>
        )}

        {needsZ && (
          <label className="visualisations-field">
            <span>
              {visualisation.chartType === "Bubble chart"
                ? "Bubble size variable"
                : "Z-axis variable"}
            </span>
            <select
              value={visualisation.zAxis ?? ""}
              onChange={(event) => onUpdate({ zAxis: event.target.value })}
            >
              <option value="">Select a numerical column</option>
              {numericColumns
                .filter((column) => column !== visualisation.yAxis)
                .map((column) => (
                  <option key={column}>{column}</option>
                ))}
            </select>
          </label>
        )}

        {isCategory && (
          <label className="visualisations-field">
            <span>Aggregation</span>
            <select
              value={visualisation.aggregation}
              onChange={(event) =>
                onUpdate({ aggregation: event.target.value })
              }
            >
              <option value="None">First value</option>
              <option value="Count">Count</option>
              <option value="Sum">Sum</option>
              <option value="Average">Average</option>
              <option value="Minimum">Minimum</option>
              <option value="Maximum">Maximum</option>
            </select>
          </label>
        )}

        {!dataset && (
          <div className="visualisations-inline-empty">
            <Database size={19} />
            <span>Connect a dataset in the Data section to configure variables.</span>
          </div>
        )}
      </section>

      {dataset && (
        <section className="visualisations-panel">
          <div className="visualisations-panel-heading">
            <div>
              <h2>Variable requirements</h2>
              <p>Required inputs for the selected chart type.</p>
            </div>
          </div>

          <DetailRow
            label="Chart family"
            value={
              isDistribution
                ? "Distribution"
                : isCategory
                  ? "Categorical / comparison"
                  : isRelationship
                    ? "Relationship / correlation"
                    : "General chart"
            }
          />
          <DetailRow
            label="Numeric columns detected"
            value={String(numericColumns.length)}
          />
          <DetailRow
            label="Available preview rows"
            value={dataset.previewRows.length.toLocaleString()}
          />
          <DetailRow
            label="Variable mapping"
            value={
              visualisation.yAxis
                ? "Y variable selected"
                : "Awaiting numerical variable"
            }
          />
        </section>
      )}

      <VisualisationResults
        visualisation={visualisation}
        datasets={datasets}
      />
    </div>
  );
}

/* =========================================================
   DATA ASSOCIATIONS
========================================================= */

function VisualisationData({
  visualisation,
  datasets,
  onUpdate,
}: {
  visualisation: VisualisationRecord;
  datasets: VisualisationDataset[];
  onUpdate: (changes: Partial<VisualisationRecord>) => void;
}) {
  const linked = datasets.filter((dataset) =>
    visualisation.datasetIds.includes(dataset.id),
  );

  const available = datasets.filter(
    (dataset) => !visualisation.datasetIds.includes(dataset.id),
  );

  function toggleDataset(id: string) {
    const next = visualisation.datasetIds.includes(id)
      ? visualisation.datasetIds.filter((item) => item !== id)
      : [...visualisation.datasetIds, id];

    onUpdate({
      datasetIds: next,
      sourceDatasetId:
        visualisation.sourceDatasetId === id &&
        !next.includes(id)
          ? next[0] ?? ""
          : visualisation.sourceDatasetId || id,
    });
  }

  return (
    <div className="visualisations-content">
      <div className="visualisations-section-intro">
        <h2>Data sources</h2>
        <p>Connect and manage reusable datasets for this visualisation.</p>
      </div>

      <section className="visualisations-panel">
        <div className="visualisations-panel-heading">
          <div>
            <h2>Connected datasets</h2>
            <p>{linked.length} dataset resources connected.</p>
          </div>
        </div>

        {linked.length === 0 ? (
          <div className="visualisations-inline-empty">
            <Database size={19} />
            <span>No datasets are currently connected.</span>
          </div>
        ) : (
          linked.map((dataset) => (
            <div className="visualisations-association-row" key={dataset.id}>
              <div>
                <strong>{dataset.name}</strong>
                <span>
                  {dataset.format} · {dataset.records.toLocaleString()} records
                </span>
              </div>
              <button
                type="button"
                onClick={() => toggleDataset(dataset.id)}
              >
                Disconnect
              </button>
            </div>
          ))
        )}
      </section>

      <section className="visualisations-panel">
        <div className="visualisations-panel-heading">
          <div>
            <h2>Available datasets</h2>
            <p>Connect additional datasets from your workspace.</p>
          </div>
        </div>

        {available.length === 0 ? (
          <div className="visualisations-inline-empty">
            All available datasets are connected.
          </div>
        ) : (
          available.map((dataset) => (
            <div className="visualisations-association-row" key={dataset.id}>
              <div>
                <strong>{dataset.name}</strong>
                <span>
                  {dataset.format} · {dataset.records.toLocaleString()} records
                </span>
              </div>
              <button
                type="button"
                onClick={() => toggleDataset(dataset.id)}
              >
                <Plus size={14} /> Connect
              </button>
            </div>
          ))
        )}
      </section>
    </div>
  );
}

/* =========================================================
   APPEARANCE
========================================================= */

function AppearancePanel({
  visualisation,
  onUpdate,
}: {
  visualisation: VisualisationRecord;
  onUpdate: (changes: Partial<VisualisationRecord>) => void;
}) {
  const appearance = getAppearance(visualisation);

  function updateAppearance(
    changes: Partial<VisualisationAppearance>,
  ) {
    onUpdate({
      appearance: {
        ...appearance,
        ...changes,
      },
    });
  }

  return (
    <div className="visualisations-content">
      <div className="visualisations-section-intro">
        <h2>Appearance</h2>
        <p>Configure the visual presentation of your chart.</p>
      </div>

      <section className="visualisations-panel visualisations-editor-panel">
        <label className="visualisations-field">
          <span>Colour palette</span>
          <select
            value={appearance.palette}
            onChange={(event) =>
              updateAppearance({ palette: event.target.value })
            }
          >
            {Object.keys(palettes).map((palette) => (
              <option key={palette}>{palette}</option>
            ))}
          </select>
        </label>

        <label className="visualisations-field">
          <span>Decimal precision</span>
          <select
            value={appearance.decimals}
            onChange={(event) =>
              updateAppearance({
                decimals: Number(event.target.value),
              })
            }
          >
            {[0, 1, 2, 3, 4, 5, 6].map((value) => (
              <option key={value} value={value}>
                {value} decimal places
              </option>
            ))}
          </select>
        </label>

        <label className="visualisations-checkbox-list">
          <label>
            <input
              type="checkbox"
              checked={appearance.showLegend}
              onChange={(event) =>
                updateAppearance({ showLegend: event.target.checked })
              }
            />
            Show legend
          </label>

          <label>
            <input
              type="checkbox"
              checked={appearance.showGrid}
              onChange={(event) =>
                updateAppearance({ showGrid: event.target.checked })
              }
            />
            Show grid lines
          </label>

          <label>
            <input
              type="checkbox"
              checked={appearance.showLabels}
              onChange={(event) =>
                updateAppearance({ showLabels: event.target.checked })
              }
            />
            Show data labels where supported
          </label>

          <label>
            <input
              type="checkbox"
              checked={appearance.smoothLine}
              onChange={(event) =>
                updateAppearance({ smoothLine: event.target.checked })
              }
            />
            Smooth line interpolation
          </label>
        </label>
      </section>

      <section className="visualisations-panel">
        <div className="visualisations-panel-heading">
          <div>
            <h2>Palette preview</h2>
            <p>Selected chart colour sequence.</p>
          </div>
        </div>

        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          {(palettes[appearance.palette] ?? palettes.Orvyn).map((colour) => (
            <div
              key={colour}
              title={colour}
              style={{
                width: 42,
                height: 42,
                borderRadius: 6,
                background: colour,
                border: "1px solid rgba(0,0,0,0.08)",
              }}
            />
          ))}
        </div>
      </section>

      <VisualisationResults
        visualisation={visualisation}
        datasets={[]}
        appearancePreview
      />
    </div>
  );
}

/* =========================================================
   RESULTS ROUTER
========================================================= */

function VisualisationResults({
  visualisation,
  datasets,
  appearancePreview = false,
}: {
  visualisation: VisualisationRecord;
  datasets: VisualisationDataset[];
  appearancePreview?: boolean;
}) {
  const dataset =
    datasets.find(
      (item) => item.id === visualisation.sourceDatasetId,
    ) ??
    datasets[0] ??
    null;

  const rows = dataset?.previewRows ?? [];
  const appearance = getAppearance(visualisation);
  const colours = palettes[appearance.palette] ?? palettes.Orvyn;

  const numericValues = useMemo(
    () => getNumericValues(rows, visualisation.yAxis),
    [rows, visualisation.yAxis],
  );

  const points = useMemo(
    () =>
      getPoints(
        rows,
        visualisation.xAxis,
        visualisation.yAxis,
        visualisation.zAxis,
      ),
    [rows, visualisation.xAxis, visualisation.yAxis, visualisation.zAxis],
  );

  const categoryData = useMemo(
    () =>
      getCategoryData(
        rows,
        visualisation.xAxis,
        visualisation.yAxis,
        visualisation.aggregation,
      ),
    [
      rows,
      visualisation.xAxis,
      visualisation.yAxis,
      visualisation.aggregation,
    ],
  );

  const numericColumns = getNumericColumns(dataset);

  const multiSeriesColumns = numericColumns.filter(
    (column) => column !== visualisation.yAxis,
  );

  const multiSeriesData = useMemo(
    () =>
      dataset
        ? getMultiSeriesData(
            rows,
            visualisation.xAxis,
            [visualisation.yAxis, ...multiSeriesColumns].filter(Boolean),
          )
        : [],
    [dataset, rows, visualisation.xAxis, visualisation.yAxis, multiSeriesColumns.join("|")],
  );

  if (appearancePreview && !dataset) {
    return null;
  }

  if (!dataset) {
    return (
      <section className="visualisations-panel">
        <div className="visualisations-inline-empty">
          <Database size={20} />
          <span>Connect a dataset to render a chart.</span>
        </div>
      </section>
    );
  }

  if (!visualisation.yAxis) {
    return (
      <section className="visualisations-panel">
        <div className="visualisations-inline-empty">
          <BarChart3 size={20} />
          <span>Select a numerical variable in the Editor.</span>
        </div>
      </section>
    );
  }

  if (!numericValues.length) {
    return (
      <section className="visualisations-panel">
        <div className="visualisations-inline-empty">
          No valid numerical observations were found in the selected column.
        </div>
      </section>
    );
  }

  const customTypes = [
    ...distributionTypes,
    "Pareto chart",
    "Correlation heatmap",
    "Regression plot",
    "Residual plot",
    "3D scatter plot",
    "3D surface plot",
  ];

  return (
    <section className="visualisations-panel">
      <div className="visualisations-panel-heading">
        <div>
          <h2>{visualisation.name}</h2>
          <p>
            {visualisation.chartType} · {dataset.name} · Preview data
          </p>
        </div>
      </div>

      {customTypes.includes(visualisation.chartType) ? (
        <StatisticalPlot
          chartType={visualisation.chartType}
          values={numericValues}
          points={points}
          rows={rows}
          xAxis={visualisation.xAxis}
          yAxis={visualisation.yAxis}
          zAxis={visualisation.zAxis ?? ""}
          numericColumns={numericColumns}
          colours={colours}
          appearance={appearance}
        />
      ) : (
        <div className="visualisations-chart">
          <ResponsiveContainer width="100%" height="100%">
            {visualisation.chartType === "Line chart" ? (
              <RechartsLineChart
                data={categoryData}
                margin={{ top: 12, right: 18, left: 0, bottom: 8 }}
              >
                {appearance.showGrid && (
                  <CartesianGrid strokeDasharray="3 3" vertical={false} />
                )}
                <XAxis dataKey="name" />
                <YAxis />
                <Tooltip />
                {appearance.showLegend && <Legend />}
                <Line
                  type={appearance.smoothLine ? "monotone" : "linear"}
                  dataKey="value"
                  name={visualisation.yAxis}
                  stroke={colours[0]}
                  strokeWidth={2.5}
                  dot={appearance.showLabels ? { r: 3 } : false}
                />
              </RechartsLineChart>
            ) : visualisation.chartType === "Area chart" ? (
              <AreaChart data={categoryData}>
                {appearance.showGrid && (
                  <CartesianGrid strokeDasharray="3 3" vertical={false} />
                )}
                <XAxis dataKey="name" />
                <YAxis />
                <Tooltip />
                {appearance.showLegend && <Legend />}
                <Area
                  type={appearance.smoothLine ? "monotone" : "linear"}
                  dataKey="value"
                  name={visualisation.yAxis}
                  stroke={colours[0]}
                  fill={colours[2]}
                  fillOpacity={0.55}
                />
              </AreaChart>
            ) : visualisation.chartType === "Pie chart" ||
              visualisation.chartType === "Doughnut chart" ? (
              <PieChart>
                <Tooltip />
                {appearance.showLegend && <Legend />}
                <Pie
                  data={categoryData}
                  dataKey="value"
                  nameKey="name"
                  outerRadius="78%"
                  innerRadius={
                    visualisation.chartType === "Doughnut chart" ? "48%" : 0
                  }
                  paddingAngle={2}
                  label={appearance.showLabels}
                >
                  {categoryData.map((entry, index) => (
                    <Cell
                      key={entry.name}
                      fill={colours[index % colours.length]}
                    />
                  ))}
                </Pie>
              </PieChart>
            ) : visualisation.chartType === "Scatter plot" ||
              visualisation.chartType === "Bubble chart" ? (
              <ScatterChart margin={{ top: 12, right: 18, left: 0, bottom: 8 }}>
                {appearance.showGrid && <CartesianGrid strokeDasharray="3 3" />}
                <XAxis
                  dataKey="x"
                  type="number"
                  name={visualisation.xAxis}
                />
                <YAxis
                  dataKey="y"
                  type="number"
                  name={visualisation.yAxis}
                />
                {visualisation.chartType === "Bubble chart" && (
                  <ZAxis dataKey="z" range={[50, 450]} />
                )}
                <Tooltip cursor={{ strokeDasharray: "3 3" }} />
                <Scatter
                  data={points}
                  fill={colours[0]}
                  name={visualisation.name}
                />
              </ScatterChart>
            ) : visualisation.chartType === "Horizontal bar chart" ? (
              <BarChart
                data={categoryData}
                layout="vertical"
                margin={{ top: 12, right: 18, left: 35, bottom: 8 }}
              >
                {appearance.showGrid && (
                  <CartesianGrid strokeDasharray="3 3" horizontal={false} />
                )}
                <XAxis type="number" />
                <YAxis type="category" dataKey="name" width={100} />
                <Tooltip />
                {appearance.showLegend && <Legend />}
                <Bar
                  dataKey="value"
                  fill={colours[0]}
                  radius={[0, 4, 4, 0]}
                />
              </BarChart>
            ) : visualisation.chartType === "Grouped bar chart" ||
              visualisation.chartType === "Stacked bar chart" ? (
              <BarChart data={multiSeriesData}>
                {appearance.showGrid && (
                  <CartesianGrid strokeDasharray="3 3" vertical={false} />
                )}
                <XAxis dataKey="name" />
                <YAxis />
                <Tooltip />
                {appearance.showLegend && <Legend />}
                {[visualisation.yAxis, ...multiSeriesColumns]
                  .filter(Boolean)
                  .map((column, index) => (
                    <Bar
                      key={column}
                      dataKey={column}
                      stackId={
                        visualisation.chartType === "Stacked bar chart"
                          ? "stack"
                          : undefined
                      }
                      fill={colours[index % colours.length]}
                    />
                  ))}
              </BarChart>
            ) : (
              <BarChart data={categoryData}>
                {appearance.showGrid && (
                  <CartesianGrid strokeDasharray="3 3" vertical={false} />
                )}
                <XAxis dataKey="name" />
                <YAxis />
                <Tooltip />
                {appearance.showLegend && <Legend />}
                <Bar
                  dataKey="value"
                  fill={colours[0]}
                  radius={[4, 4, 0, 0]}
                />
              </BarChart>
            )}
          </ResponsiveContainer>
        </div>
      )}

      <p className="visualisations-footnote">
        Rendered from {rows.length} available preview rows.{" "}
        {numericValues.length} valid numerical observations were used.
        Full-dataset computation will require the later data-processing
        implementation.
      </p>
    </section>
  );
}

/* =========================================================
   SPECIALISED STATISTICAL PLOTS
========================================================= */

function StatisticalPlot({
  chartType,
  values,
  points,
  rows,
  xAxis,
  yAxis,
  zAxis,
  numericColumns,
  colours,
  appearance,
}: {
  chartType: string;
  values: number[];
  points: NumericPoint[];
  rows: Record<string, string>[];
  xAxis: string;
  yAxis: string;
  zAxis: string;
  numericColumns: string[];
  colours: string[];
  appearance: VisualisationAppearance;
}) {
  const sorted = [...values].sort((a, b) => a - b);
  const minimum = sorted[0];
  const maximum = sorted[sorted.length - 1];
  
  const deviation = standardDeviation(sorted);

  const width = 820;
  const height = 390;
  const left = 65;
  const right = 28;
  const top = 25;
  const bottom = 55;
  const plotWidth = width - left - right;
  const plotHeight = height - top - bottom;

  const xScale = (value: number, min: number, max: number) =>
    left + ((value - min) / (max - min || 1)) * plotWidth;

  const yScale = (value: number, min: number, max: number) =>
    top + plotHeight - ((value - min) / (max - min || 1)) * plotHeight;

  const format = (value: number) =>
    value.toFixed(appearance.decimals);

  const axis = (
    xMin: number,
    xMax: number,
    yMin: number,
    yMax: number,
  ) => (
    <>
      <line
        x1={left}
        y1={top + plotHeight}
        x2={left + plotWidth}
        y2={top + plotHeight}
        stroke="#AEB8B1"
      />
      <line
        x1={left}
        y1={top}
        x2={left}
        y2={top + plotHeight}
        stroke="#AEB8B1"
      />
      {appearance.showGrid &&
        Array.from({ length: 5 }, (_, index) => {
          const value = yMin + ((yMax - yMin) * index) / 4;
          const y = yScale(value, yMin, yMax);

          return (
            <g key={index}>
              <line
                x1={left}
                x2={left + plotWidth}
                y1={y}
                y2={y}
                stroke="#E8ECE8"
                strokeDasharray="4 4"
              />
              <text
                x={left - 9}
                y={y + 4}
                textAnchor="end"
                fontSize="10"
                fill="#7B817D"
              >
                {format(value)}
              </text>
            </g>
          );
        })}
      <text
        x={left + plotWidth / 2}
        y={height - 12}
        textAnchor="middle"
        fontSize="11"
        fill="#7B817D"
      >
        {xAxis || "Value"}
      </text>
      <text
        x="16"
        y={top + plotHeight / 2}
        textAnchor="middle"
        fontSize="11"
        fill="#7B817D"
        transform={`rotate(-90 16 ${top + plotHeight / 2})`}
      >
        {yAxis || "Frequency"}
      </text>
      <text x={left} y={height - 32} fontSize="10" fill="#7B817D">
        {format(xMin)}
      </text>
      <text
        x={left + plotWidth}
        y={height - 32}
        textAnchor="end"
        fontSize="10"
        fill="#7B817D"
      >
        {format(xMax)}
      </text>
    </>
  );

  if (chartType === "Histogram") {
    const bins = makeBins(sorted);
    const maxCount = Math.max(...bins.map((bin) => bin.count), 1);

    return (
      <div className="visualisations-chart">
        <svg viewBox={`0 0 ${width} ${height}`} width="100%" height="100%">
          {axis(minimum, maximum, 0, maxCount)}
          {bins.map((bin, index) => {
            const x1 = xScale(bin.start, minimum, maximum);
            const x2 = xScale(bin.end, minimum, maximum);
            const barHeight = (bin.count / maxCount) * plotHeight;

            return (
              <rect
                key={index}
                x={x1 + 1}
                y={top + plotHeight - barHeight}
                width={Math.max(1, x2 - x1 - 2)}
                height={barHeight}
                fill={colours[0]}
                opacity="0.85"
              />
            );
          })}
        </svg>
      </div>
    );
  }

  if (chartType === "Box plot") {
    const q1 = quantile(sorted, 0.25);
    const median = quantile(sorted, 0.5);
    const q3 = quantile(sorted, 0.75);
    const iqr = q3 - q1;
    const lowerFence = q1 - 1.5 * iqr;
    const upperFence = q3 + 1.5 * iqr;
    const whiskerLow = sorted.find((value) => value >= lowerFence) ?? minimum;
    const whiskerHigh =
      [...sorted].reverse().find((value) => value <= upperFence) ?? maximum;
    const outliers = sorted.filter(
      (value) => value < lowerFence || value > upperFence,
    );

    return (
      <div className="visualisations-chart">
        <svg viewBox={`0 0 ${width} ${height}`} width="100%" height="100%">
          {axis(minimum, maximum, 0, 1)}
          <line
            x1={xScale(whiskerLow, minimum, maximum)}
            x2={xScale(whiskerHigh, minimum, maximum)}
            y1={top + plotHeight / 2}
            y2={top + plotHeight / 2}
            stroke={colours[0]}
            strokeWidth="2"
          />
          <line
            x1={xScale(whiskerLow, minimum, maximum)}
            x2={xScale(whiskerLow, minimum, maximum)}
            y1={top + 80}
            y2={top + plotHeight - 80}
            stroke={colours[0]}
            strokeWidth="2"
          />
          <line
            x1={xScale(whiskerHigh, minimum, maximum)}
            x2={xScale(whiskerHigh, minimum, maximum)}
            y1={top + 80}
            y2={top + plotHeight - 80}
            stroke={colours[0]}
            strokeWidth="2"
          />
          <rect
            x={xScale(q1, minimum, maximum)}
            y={top + 80}
            width={Math.max(
              1,
              xScale(q3, minimum, maximum) - xScale(q1, minimum, maximum),
            )}
            height={plotHeight - 160}
            fill={colours[2]}
            stroke={colours[0]}
            strokeWidth="2"
          />
          <line
            x1={xScale(median, minimum, maximum)}
            x2={xScale(median, minimum, maximum)}
            y1={top + 80}
            y2={top + plotHeight - 80}
            stroke={colours[0]}
            strokeWidth="3"
          />
          {outliers.map((value, index) => (
            <circle
              key={index}
              cx={xScale(value, minimum, maximum)}
              cy={top + plotHeight / 2}
              r="4"
              fill="#A35E50"
            />
          ))}
        </svg>
        <div className="visualisations-footnote">
          Minimum whisker: {format(whiskerLow)} · Q1: {format(q1)} · Median:{" "}
          {format(median)} · Q3: {format(q3)} · Maximum whisker:{" "}
          {format(whiskerHigh)} · Outliers: {outliers.length}
        </div>
      </div>
    );
  }

  if (chartType === "Stem-and-leaf plot") {
    const stems = new Map<number, number[]>();

    sorted.forEach((value) => {
      const stem = Math.floor(value / 10);
      const leaf = Math.abs(Math.floor(value) % 10);
      const current = stems.get(stem) ?? [];
      current.push(leaf);
      stems.set(stem, current);
    });

    return (
      <div className="visualisations-chart" style={{ overflowY: "auto" }}>
        <div
          style={{
            maxWidth: 550,
            margin: "20px auto",
            fontFamily: "monospace",
            fontSize: 13,
          }}
        >
          {Array.from(stems.entries())
            .sort((a, b) => a[0] - b[0])
            .map(([stem, leaves]) => (
              <div
                key={stem}
                style={{
                  display: "grid",
                  gridTemplateColumns: "80px 1fr",
                  padding: "7px 0",
                  borderBottom: "1px solid #E8ECE8",
                }}
              >
                <strong style={{ textAlign: "right", paddingRight: 18 }}>
                  {stem}
                </strong>
                <span>{leaves.sort((a, b) => a - b).join("  ")}</span>
              </div>
            ))}
          <p className="visualisations-footnote">
            Stem | Leaf · Values are separated into tens and units.
          </p>
        </div>
      </div>
    );
  }

  if (chartType === "Dot plot") {
    const counts = new Map<number, number>();

    sorted.forEach((value) => {
      counts.set(value, (counts.get(value) ?? 0) + 1);
    });

    const maxCount = Math.max(...counts.values(), 1);

    return (
      <div className="visualisations-chart">
        <svg viewBox={`0 0 ${width} ${height}`} width="100%" height="100%">
          {axis(minimum, maximum, 0, maxCount)}
          {Array.from(counts.entries()).map(([value, count]) =>
            Array.from({ length: count }, (_, index) => (
              <circle
                key={`${value}-${index}`}
                cx={xScale(value, minimum, maximum)}
                cy={top + plotHeight - (index + 0.5) * (plotHeight / (maxCount + 1))}
                r="5"
                fill={colours[0]}
              />
            )),
          )}
        </svg>
      </div>
    );
  }

  if (
    chartType === "Frequency polygon" ||
    chartType === "Ogive" ||
    chartType === "Pareto chart"
  ) {
    const bins = makeBins(sorted);

    const chartValues =
      chartType === "Ogive"
        ? bins.map((bin, index) => ({
            x: bin.end,
            y: bins
              .slice(0, index + 1)
              .reduce((sum, item) => sum + item.count, 0),
          }))
        : bins.map((bin) => ({
            x: bin.midpoint,
            y: bin.count,
          }));

    const xMin = Math.min(...chartValues.map((item) => item.x));
    const xMax = Math.max(...chartValues.map((item) => item.x));
    const yMax = Math.max(...chartValues.map((item) => item.y), 1);

    const path = chartValues
      .map(
        (point, index) =>
          `${index === 0 ? "M" : "L"} ${xScale(point.x, xMin, xMax)} ${yScale(point.y, 0, yMax)}`,
      )
      .join(" ");

    if (chartType === "Pareto chart") {
      return (
        <div className="visualisations-chart">
          <svg viewBox={`0 0 ${width} ${height}`} width="100%" height="100%">
            {axis(0, categoryDataMax(rows, xAxis, yAxis), 0, 1)}
            {categoryDataForPareto(rows, xAxis, yAxis).map(
              (item, index, all) => {
                const barWidth = plotWidth / Math.max(all.length, 1);
                const x = left + index * barWidth;
                const barHeight =
                  (item.value / Math.max(...all.map((entry) => entry.value), 1)) *
                  plotHeight;

                return (
                  <rect
                    key={item.name}
                    x={x + 2}
                    y={top + plotHeight - barHeight}
                    width={Math.max(1, barWidth - 4)}
                    height={barHeight}
                    fill={colours[index % colours.length]}
                  />
                );
              },
            )}
          </svg>
        </div>
      );
    }

    return (
      <div className="visualisations-chart">
        <svg viewBox={`0 0 ${width} ${height}`} width="100%" height="100%">
          {axis(xMin, xMax, 0, yMax)}
          <path
            d={path}
            fill="none"
            stroke={colours[0]}
            strokeWidth="2.5"
          />
          {chartValues.map((point, index) => (
            <circle
              key={index}
              cx={xScale(point.x, xMin, xMax)}
              cy={yScale(point.y, 0, yMax)}
              r="4"
              fill={colours[0]}
            />
          ))}
        </svg>
      </div>
    );
  }

  if (chartType === "Density plot" || chartType === "Violin plot") {
    const bandwidth = Math.max(deviation * 0.35, 0.0001);
    const density = Array.from({ length: 70 }, (_, index) => {
      const value = minimum + ((maximum - minimum) * index) / 69;

      const estimate =
        sorted.reduce((sum, observation) => {
          const u = (value - observation) / bandwidth;
          return sum + Math.exp(-0.5 * u * u);
        }, 0) /
        (sorted.length * bandwidth * Math.sqrt(2 * Math.PI));

      return { x: value, y: estimate };
    });

    const maxDensity = Math.max(...density.map((item) => item.y), 0.0001);

    const path = density
      .map(
        (point, index) =>
          `${index === 0 ? "M" : "L"} ${xScale(point.x, minimum, maximum)} ${yScale(point.y, 0, maxDensity)}`,
      )
      .join(" ");

    if (chartType === "Density plot") {
      return (
        <div className="visualisations-chart">
          <svg viewBox={`0 0 ${width} ${height}`} width="100%" height="100%">
            {axis(minimum, maximum, 0, maxDensity)}
            <path
              d={`${path} L ${xScale(maximum, minimum, maximum)} ${top + plotHeight} L ${xScale(minimum, minimum, maximum)} ${top + plotHeight} Z`}
              fill={colours[2]}
              fillOpacity="0.65"
              stroke={colours[0]}
              strokeWidth="2"
            />
          </svg>
        </div>
      );
    }

    const center = left + plotWidth / 2;
    const halfWidth = plotWidth * 0.32;

    const leftPath = density.map((point) => ({
      x: center - (point.y / maxDensity) * halfWidth,
      y: yScale(point.x, minimum, maximum),
    }));

    const rightPath = [...density].reverse().map((point) => ({
      x: center + (point.y / maxDensity) * halfWidth,
      y: yScale(point.x, minimum, maximum),
    }));

    const violinPath = [
      ...leftPath,
      ...rightPath,
    ]
      .map(
        (point, index) =>
          `${index === 0 ? "M" : "L"} ${point.x} ${point.y}`,
      )
      .join(" ") + " Z";

    return (
      <div className="visualisations-chart">
        <svg viewBox={`0 0 ${width} ${height}`} width="100%" height="100%">
          <line
            x1={center}
            x2={center}
            y1={top}
            y2={top + plotHeight}
            stroke="#AEB8B1"
          />
          <path
            d={violinPath}
            fill={colours[2]}
            fillOpacity="0.75"
            stroke={colours[0]}
            strokeWidth="2"
          />
          <line
            x1={center - 22}
            x2={center + 22}
            y1={yScale(quantile(sorted, 0.5), minimum, maximum)}
            y2={yScale(quantile(sorted, 0.5), minimum, maximum)}
            stroke={colours[0]}
            strokeWidth="3"
          />
        </svg>
      </div>
    );
  }

  if (chartType === "Q-Q plot") {
    const theoretical = sorted.map((_, index) =>
      inverseNormal((index + 0.5) / sorted.length),
    );

    const theoreticalMin = Math.min(...theoretical);
    const theoreticalMax = Math.max(...theoretical);
    const observedMin = minimum;
    const observedMax = maximum;

    const qqPoints = sorted.map((value, index) => ({
      x: theoretical[index],
      y: value,
    }));

    const xMin = theoreticalMin;
    const xMax = theoreticalMax;
    const yMin = observedMin;
    const yMax = observedMax;

    return (
      <div className="visualisations-chart">
        <svg viewBox={`0 0 ${width} ${height}`} width="100%" height="100%">
          {axis(xMin, xMax, yMin, yMax)}
          <line
            x1={xScale(xMin, xMin, xMax)}
            y1={yScale(yMin, yMin, yMax)}
            x2={xScale(xMax, xMin, xMax)}
            y2={yScale(yMax, yMin, yMax)}
            stroke="#A7B1BD"
            strokeDasharray="6 5"
          />
          {qqPoints.map((point, index) => (
            <circle
              key={index}
              cx={xScale(point.x, xMin, xMax)}
              cy={yScale(point.y, yMin, yMax)}
              r="3.5"
              fill={colours[0]}
            />
          ))}
        </svg>
      </div>
    );
  }

  if (chartType === "ECDF") {
    const ecdf = sorted.map((value, index) => ({
      x: value,
      y: (index + 1) / sorted.length,
    }));

    return (
      <div className="visualisations-chart">
        <svg viewBox={`0 0 ${width} ${height}`} width="100%" height="100%">
          {axis(minimum, maximum, 0, 1)}
          <path
            d={ecdf
              .map(
                (point, index) =>
                  `${index === 0 ? "M" : "L"} ${xScale(point.x, minimum, maximum)} ${yScale(point.y, 0, 1)}`,
              )
              .join(" ")}
            fill="none"
            stroke={colours[0]}
            strokeWidth="2.5"
          />
          {ecdf.map((point, index) => (
            <circle
              key={index}
              cx={xScale(point.x, minimum, maximum)}
              cy={yScale(point.y, 0, 1)}
              r="2.5"
              fill={colours[0]}
            />
          ))}
        </svg>
      </div>
    );
  }

  if (chartType === "Correlation heatmap") {
    const matrix = numericColumns.map((columnA) =>
      numericColumns.map((columnB) => {
        const pairs = rows.flatMap((row) => {
          const a = toNumber(row[columnA]);
          const b = toNumber(row[columnB]);

          return a === null || b === null ? [] : [{ a, b }];
        });

        return pearsonCorrelation(
          pairs.map((pair) => pair.a),
          pairs.map((pair) => pair.b),
        );
      }),
    );

    const cellSize = Math.min(
      90,
      500 / Math.max(numericColumns.length, 1),
    );

    return (
      <div className="visualisations-chart" style={{ overflow: "auto" }}>
        <svg
          width={Math.max(600, 170 + numericColumns.length * cellSize)}
          height={Math.max(300, 110 + numericColumns.length * cellSize)}
        >
          {numericColumns.map((column, rowIndex) => (
            <g key={column}>
              <text
                x="155"
                y={80 + rowIndex * cellSize + cellSize / 2}
                textAnchor="end"
                fontSize="10"
                fill="#68716B"
              >
                {column.slice(0, 20)}
              </text>

              {numericColumns.map((otherColumn, columnIndex) => {
                const correlation = matrix[rowIndex][columnIndex];
                const intensity = Math.abs(correlation);

                return (
                  <g key={otherColumn}>
                    <rect
                      x={165 + columnIndex * cellSize}
                      y={60 + rowIndex * cellSize}
                      width={cellSize - 2}
                      height={cellSize - 2}
                      rx="3"
                      fill={
                        correlation >= 0
                          ? `rgba(83,111,96,${0.12 + intensity * 0.78})`
                          : `rgba(160,105,92,${0.12 + intensity * 0.78})`
                      }
                    />
                    <text
                      x={165 + columnIndex * cellSize + cellSize / 2}
                      y={60 + rowIndex * cellSize + cellSize / 2 + 4}
                      textAnchor="middle"
                      fontSize="10"
                      fill={intensity > 0.55 ? "#FFFFFF" : "#303D38"}
                    >
                      {correlation.toFixed(2)}
                    </text>
                  </g>
                );
              })}
            </g>
          ))}

          {numericColumns.map((column, index) => (
            <text
              key={column}
              x={165 + index * cellSize + cellSize / 2}
              y="48"
              textAnchor="middle"
              fontSize="10"
              fill="#68716B"
            >
              {column.slice(0, 12)}
            </text>
          ))}
        </svg>
      </div>
    );
  }

  if (
    chartType === "Regression plot" ||
    chartType === "Residual plot"
  ) {
    if (!xAxis || !points.length) {
      return (
        <div className="visualisations-inline-empty">
          Select a numerical X variable to calculate the relationship.
        </div>
      );
    }

    const regression = linearRegression(points);

    if (!regression) {
      return (
        <div className="visualisations-inline-empty">
          Insufficient variation in X values to calculate a regression.
        </div>
      );
    }

    const residualPoints = points.map((point, index) => ({
      x: point.x,
      y: regression.residuals[index],
    }));

    const chartPoints =
      chartType === "Residual plot"
        ? residualPoints
        : points.map((point) => ({
            x: point.x,
            y: point.y,
          }));

    const xMin = Math.min(...chartPoints.map((point) => point.x));
    const xMax = Math.max(...chartPoints.map((point) => point.x));
    const yMin = Math.min(...chartPoints.map((point) => point.y), 0);
    const yMax = Math.max(...chartPoints.map((point) => point.y), 0);

    return (
      <div className="visualisations-chart">
        <svg viewBox={`0 0 ${width} ${height}`} width="100%" height="100%">
          {axis(xMin, xMax, yMin, yMax)}
          <line
            x1={left}
            x2={left + plotWidth}
            y1={yScale(0, yMin, yMax)}
            y2={yScale(0, yMin, yMax)}
            stroke="#A7B1BD"
            strokeDasharray="5 5"
          />

          {chartPoints.map((point, index) => (
            <circle
              key={index}
              cx={xScale(point.x, xMin, xMax)}
              cy={yScale(point.y, yMin, yMax)}
              r="4"
              fill={colours[0]}
              opacity="0.8"
            />
          ))}

          {chartType === "Regression plot" && (
            <line
              x1={xScale(xMin, xMin, xMax)}
              y1={yScale(
                regression.slope * xMin + regression.intercept,
                yMin,
                yMax,
              )}
              x2={xScale(xMax, xMin, xMax)}
              y2={yScale(
                regression.slope * xMax + regression.intercept,
                yMin,
                yMax,
              )}
              stroke="#B68C5C"
              strokeWidth="2.5"
            />
          )}
        </svg>

        <div className="visualisations-footnote">
          Slope: {format(regression.slope)} · Intercept:{" "}
          {format(regression.intercept)} · R²: {format(regression.rSquared)}
        </div>
      </div>
    );
  }

  if (chartType === "3D scatter plot" || chartType === "3D surface plot") {
    if (!zAxis) {
      return (
        <div className="visualisations-inline-empty">
          Select a Z variable in the Editor to render this three-dimensional
          visualisation.
        </div>
      );
    }

    const threeDPoints = getPoints(rows, xAxis, yAxis, zAxis)
      .filter((point) => point.z !== undefined);

    if (threeDPoints.length < 3) {
      return (
        <div className="visualisations-inline-empty">
          At least three valid observations are required.
        </div>
      );
    }

    const xMin = Math.min(...threeDPoints.map((point) => point.x));
    const xMax = Math.max(...threeDPoints.map((point) => point.x));
    const yMin = Math.min(...threeDPoints.map((point) => point.y));
    const yMax = Math.max(...threeDPoints.map((point) => point.y));
    const zMin = Math.min(...threeDPoints.map((point) => point.z ?? 0));
    const zMax = Math.max(...threeDPoints.map((point) => point.z ?? 0));

    function project(x: number, y: number, z: number) {
      const nx = (x - xMin) / (xMax - xMin || 1);
      const ny = (y - yMin) / (yMax - yMin || 1);
      const nz = (z - zMin) / (zMax - zMin || 1);

      return {
        x: 140 + nx * 390 + ny * 180,
        y: 300 - nz * 210 + ny * 80 - nx * 40,
      };
    }

    if (chartType === "3D scatter plot") {
      return (
        <div className="visualisations-chart">
          <svg viewBox="0 0 820 390" width="100%" height="100%">
            {threeDPoints.map((point, index) => {
              const projected = project(point.x, point.y, point.z ?? 0);

              return (
                <circle
                  key={index}
                  cx={projected.x}
                  cy={projected.y}
                  r="5"
                  fill={colours[0]}
                  opacity="0.8"
                />
              );
            })}
          </svg>
        </div>
      );
    }

    const surfaceRows = [...new Set(threeDPoints.map((point) => point.y))]
      .sort((a, b) => a - b);

    const surfaceColumns = [...new Set(threeDPoints.map((point) => point.x))]
      .sort((a, b) => a - b);

    return (
      <div className="visualisations-chart">
        <svg viewBox="0 0 820 390" width="100%" height="100%">
          {surfaceRows.map((rowValue, rowIndex) =>
            surfaceColumns.slice(0, -1).map((columnValue, columnIndex) => {
              const current = threeDPoints.find(
                (point) =>
                  point.x === columnValue && point.y === rowValue,
              );

              const next = threeDPoints.find(
                (point) =>
                  point.x === surfaceColumns[columnIndex + 1] &&
                  point.y === rowValue,
              );

              if (!current || !next) return null;

              const a = project(
                current.x,
                current.y,
                current.z ?? 0,
              );
              const b = project(
                next.x,
                next.y,
                next.z ?? 0,
              );

              return (
                <line
                  key={`${rowIndex}-${columnIndex}`}
                  x1={a.x}
                  y1={a.y}
                  x2={b.x}
                  y2={b.y}
                  stroke={colours[rowIndex % colours.length]}
                  strokeWidth="2"
                />
              );
            }),
          )}

          {surfaceColumns.map((columnValue, columnIndex) =>
            surfaceRows.slice(0, -1).map((rowValue, rowIndex) => {
              const current = threeDPoints.find(
                (point) =>
                  point.x === columnValue && point.y === rowValue,
              );

              const next = threeDPoints.find(
                (point) =>
                  point.x === columnValue &&
                  point.y === surfaceRows[rowIndex + 1],
              );

              if (!current || !next) return null;

              const a = project(
                current.x,
                current.y,
                current.z ?? 0,
              );
              const b = project(
                next.x,
                next.y,
                next.z ?? 0,
              );

              return (
                <line
                  key={`${columnIndex}-${rowIndex}`}
                  x1={a.x}
                  y1={a.y}
                  x2={b.x}
                  y2={b.y}
                  stroke={colours[columnIndex % colours.length]}
                  strokeWidth="2"
                />
              );
            }),
          )}
        </svg>
      </div>
    );
  }

  return (
    <div className="visualisations-inline-empty">
      This chart type is not available in the current renderer.
    </div>
  );
}

/* =========================================================
   PARETO HELPERS
========================================================= */

function categoryDataForPareto(
  rows: Record<string, string>[],
  xAxis: string,
  yAxis: string,
) {
  const groups = new Map<string, number>();

  rows.forEach((row) => {
    const name = String(row[xAxis] ?? "").trim();
    const value = toNumber(row[yAxis]);

    if (!name || value === null) return;

    groups.set(name, (groups.get(name) ?? 0) + value);
  });

  return Array.from(groups.entries())
    .map(([name, value]) => ({ name, value }))
    .sort((a, b) => b.value - a.value);
}

function categoryDataMax(
  rows: Record<string, string>[],
  xAxis: string,
  yAxis: string,
) {
  return Math.max(
    ...categoryDataForPareto(rows, xAxis, yAxis).map((item) => item.value),
    1,
  );
}

/* =========================================================
   SETTINGS
========================================================= */

function VisualisationSettings({
  visualisation,
  projects,
  analyses,
  onUpdate,
  onDelete,
}: {
  visualisation: VisualisationRecord;
  projects: VisualisationProject[];
  analyses: VisualisationAnalysis[];
  onUpdate: (visualisation: VisualisationRecord) => void;
  onDelete: () => void;
}) {
  const [name, setName] = useState(visualisation.name);
  const [description, setDescription] = useState(visualisation.description);
  const [projectId, setProjectId] = useState(visualisation.projectId);
  const [status, setStatus] = useState(visualisation.status);
  const [analysisIds, setAnalysisIds] = useState(visualisation.analysisIds);

  function save() {
    onUpdate({
      ...visualisation,
      name: name.trim() || visualisation.name,
      description: description.trim(),
      projectId,
      status,
      analysisIds,
      updatedAt: new Date().toISOString(),
    });
  }

  return (
    <div className="visualisations-content">
      <section className="visualisations-panel visualisations-settings-panel">
        <div className="visualisations-panel-heading">
          <div>
            <h2>General settings</h2>
            <p>Manage this visualisation's metadata and associations.</p>
          </div>
        </div>

        <label className="visualisations-field">
          <span>Name</span>
          <input
            value={name}
            onChange={(event) => setName(event.target.value)}
          />
        </label>

        <label className="visualisations-field">
          <span>Description</span>
          <textarea
            value={description}
            onChange={(event) => setDescription(event.target.value)}
            rows={3}
          />
        </label>

        <label className="visualisations-field">
          <span>Status</span>
          <select
            value={status}
            onChange={(event) =>
              setStatus(event.target.value as VisualisationStatus)
            }
          >
            <option>Draft</option>
            <option>In progress</option>
            <option>Completed</option>
            <option>Archived</option>
          </select>
        </label>

        <label className="visualisations-field">
          <span>Project association</span>
          <select
            value={projectId}
            onChange={(event) => setProjectId(event.target.value)}
          >
            <option value="">Independent visualisation</option>
            {projects.map((project) => (
              <option key={project.id} value={project.id}>
                {project.name}
              </option>
            ))}
          </select>
        </label>

        <div className="visualisations-field">
          <span>Analysis associations</span>
          <div className="visualisations-checkbox-list">
            {analyses.map((analysis) => (
              <label key={analysis.id}>
                <input
                  type="checkbox"
                  checked={analysisIds.includes(analysis.id)}
                  onChange={(event) =>
                    setAnalysisIds((current) =>
                      event.target.checked
                        ? [...current, analysis.id]
                        : current.filter((id) => id !== analysis.id),
                    )
                  }
                />
                {analysis.name}
              </label>
            ))}
            {analyses.length === 0 && (
              <small>No analyses are currently available.</small>
            )}
          </div>
        </div>

        <div className="visualisations-settings-actions">
          <button
            className="visualisations-primary"
            type="button"
            onClick={save}
          >
            <Check size={15} /> Save changes
          </button>
        </div>

        <div className="visualisations-settings-information">
          <DetailRow
            label="Connected datasets"
            value={String(visualisation.datasetIds.length)}
          />
          <DetailRow
            label="Created"
            value={formatDate(visualisation.createdAt)}
          />
          <DetailRow
            label="Updated"
            value={formatDate(visualisation.updatedAt)}
          />
        </div>
      </section>

      <section className="visualisations-panel visualisations-danger-panel">
        <div>
          <h2>Delete visualisation</h2>
          <p>
            This removes the visualisation resource. Its associated datasets
            and analyses will remain unchanged.
          </p>
        </div>
        <button type="button" onClick={onDelete}>
          <Trash2 size={14} /> Delete
        </button>
      </section>
    </div>
  );
}

/* =========================================================
   CREATE MODAL
========================================================= */

function CreateVisualisationModal({
  datasets,
  projects,
  analyses,
  onClose,
  onCreate,
}: {
  datasets: VisualisationDataset[];
  projects: VisualisationProject[];
  analyses: VisualisationAnalysis[];
  onClose: () => void;
  onCreate: (visualisation: VisualisationRecord) => void;
}) {
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [chartType, setChartType] = useState("Bar chart");
  const [datasetIds, setDatasetIds] = useState<string[]>([]);
  const [analysisIds, setAnalysisIds] = useState<string[]>([]);
  const [projectId, setProjectId] = useState("");

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    if (!name.trim()) return;

    const now = new Date().toISOString();

    onCreate({
      id: `visualisation-${Date.now()}`,
      name: name.trim(),
      description: description.trim(),
      chartType,
      status: "Draft",
      datasetIds,
      analysisIds,
      projectId,
      sourceDatasetId: datasetIds[0] ?? "",
      xAxis: "",
      yAxis: "",
      zAxis: "",
      aggregation: "None",
      appearance: { ...defaultAppearance },
      createdAt: now,
      updatedAt: now,
    });
  }

  return (
    <div
      className="visualisations-modal-backdrop"
      onMouseDown={onClose}
    >
      <form
        className="visualisations-modal"
        onSubmit={submit}
        onMouseDown={(event) => event.stopPropagation()}
      >
        <div className="visualisations-modal-heading">
          <div>
            <span className="eyebrow">NEW RESOURCE</span>
            <h2>Create visualisation</h2>
            <p>Define the visualisation and its initial associations.</p>
          </div>
          <button type="button" onClick={onClose} aria-label="Close">
            <X size={19} />
          </button>
        </div>

        <label className="visualisations-field">
          <span>Name</span>
          <input
            autoFocus
            required
            value={name}
            onChange={(event) => setName(event.target.value)}
            placeholder="e.g. Monthly sales distribution"
          />
        </label>

        <label className="visualisations-field">
          <span>Description</span>
          <textarea
            rows={3}
            value={description}
            onChange={(event) => setDescription(event.target.value)}
            placeholder="Describe the purpose of this visualisation..."
          />
        </label>

        <label className="visualisations-field">
          <span>Chart type</span>
          <select
            value={chartType}
            onChange={(event) => setChartType(event.target.value)}
          >
            {chartTypes.map((type) => (
              <option key={type}>{type}</option>
            ))}
          </select>
        </label>

        <label className="visualisations-field">
          <span>Project association</span>
          <select
            value={projectId}
            onChange={(event) => setProjectId(event.target.value)}
          >
            <option value="">Independent visualisation</option>
            {projects.map((project) => (
              <option key={project.id} value={project.id}>
                {project.name}
              </option>
            ))}
          </select>
        </label>

        <div className="visualisations-field">
          <span>Connect datasets</span>
          <div className="visualisations-checkbox-list">
            {datasets.map((dataset) => (
              <label key={dataset.id}>
                <input
                  type="checkbox"
                  checked={datasetIds.includes(dataset.id)}
                  onChange={(event) =>
                    setDatasetIds((current) =>
                      event.target.checked
                        ? [...current, dataset.id]
                        : current.filter((id) => id !== dataset.id),
                    )
                  }
                />
                {dataset.name}
              </label>
            ))}
            {datasets.length === 0 && (
              <small>You can connect datasets later.</small>
            )}
          </div>
        </div>

        <div className="visualisations-field">
          <span>Connect analyses</span>
          <div className="visualisations-checkbox-list">
            {analyses.map((analysis) => (
              <label key={analysis.id}>
                <input
                  type="checkbox"
                  checked={analysisIds.includes(analysis.id)}
                  onChange={(event) =>
                    setAnalysisIds((current) =>
                      event.target.checked
                        ? [...current, analysis.id]
                        : current.filter((id) => id !== analysis.id),
                    )
                  }
                />
                {analysis.name}
              </label>
            ))}
            {analyses.length === 0 && (
              <small>You can associate analyses later.</small>
            )}
          </div>
        </div>

        <div className="visualisations-modal-actions">
          <button type="button" onClick={onClose}>
            Cancel
          </button>
          <button
            className="visualisations-primary"
            type="submit"
            disabled={!name.trim()}
          >
            <Plus size={15} /> Create visualisation
          </button>
        </div>
      </form>
    </div>
  );
}

/* =========================================================
   DATE FORMATTING
========================================================= */

function formatDate(value: string) {
  if (!value) return "—";

  const date = new Date(value);

  if (Number.isNaN(date.getTime())) return "—";

  return date.toLocaleDateString(undefined, {
    day: "numeric",
    month: "short",
    year: "numeric",
  });
}
