
import { useMemo, useState } from "react";
import {
  Activity, ArrowLeft, ArrowRight, BarChart3, Check,
  Clock3, Database, FileSpreadsheet, Filter, FlaskConical, LineChart,
  MoreHorizontal, Plus, Search, Settings2, Sigma, Table2, Trash2, X,
} from "lucide-react";
import "./Analysis.css";

export type AnalysisStatus = "Draft" | "In progress" | "Completed" | "Archived";

export type AnalysisRecord = {
  id: string;
  name: string;
  description: string;
  type: string;
  status: AnalysisStatus;
  datasetIds: string[];
  projectId: string;
  createdAt: string;
  updatedAt: string;
};

export type AnalysisDataset = {
  id: string;
  name: string;
  format: string;
  records: number;
  columns: number;
  previewRows?: Record<string, unknown>[];
};

export type AnalysisProject = {
  id: string;
  name: string;
};

type Props = {
  analyses: AnalysisRecord[];
  datasets: AnalysisDataset[];
  projects: AnalysisProject[];
  onCreate: (analysis: AnalysisRecord) => void;
  onUpdate: (analysis: AnalysisRecord) => void;
  onDelete: (id: string) => void;
};

const analysisTypes = [
  "Exploratory data analysis",
  "Descriptive statistics",
  "Statistical testing",
  "Correlation analysis",
  "Regression analysis",
  "Time series analysis",
  "Other",
];

const sections = [
  { label: "Overview", icon: LineChart },
  { label: "Data profile", icon: Database },
  { label: "Statistics", icon: Sigma },
  { label: "Distributions", icon: BarChart3 },
  { label: "Relationships", icon: Activity },
  { label: "Results", icon: FlaskConical },
  { label: "Settings", icon: Settings2 },
] as const;

type Section = (typeof sections)[number]["label"];

export default function Analysis({
  analyses,
  datasets,
  projects,
  onCreate,
  onUpdate,
  onDelete,
}: Props) {
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [createOpen, setCreateOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [statusFilter, setStatusFilter] = useState("All");
  const [typeFilter, setTypeFilter] = useState("All");
  const [sort, setSort] = useState("recent");
  const [view, setView] = useState<"grid" | "list">("grid");
  const [section, setSection] = useState<Section>("Overview");

  const selected = analyses.find((item) => item.id === selectedId) ?? null;

  const filtered = useMemo(() => analyses
    .filter((item) => statusFilter === "All" || item.status === statusFilter)
    .filter((item) => typeFilter === "All" || item.type === typeFilter)
    .filter((item) => `${item.name} ${item.description} ${item.type}`
      .toLowerCase().includes(query.toLowerCase()))
    .sort((a, b) => sort === "name"
      ? a.name.localeCompare(b.name)
      : b.updatedAt.localeCompare(a.updatedAt)),
  [analyses, query, statusFilter, typeFilter, sort]);

  const completed = analyses.filter((item) => item.status === "Completed").length;
  const drafts = analyses.filter((item) => item.status === "Draft").length;
  const inProgress = analyses.filter((item) => item.status === "In progress").length;

  function openAnalysis(id: string) {
    setSelectedId(id);
    setSection("Overview");
  }

  if (selected) {
    const linkedDatasets = datasets.filter((dataset) =>
      selected.datasetIds.includes(dataset.id));
    const linkedProject = projects.find((project) =>
      project.id === selected.projectId);

    return (
      <div className="analysis-page">
        <button className="analysis-back" onClick={() => setSelectedId(null)}>
          <ArrowLeft size={15} /> Analysis library
        </button>

        <section className="analysis-workspace-heading">
          <div className="analysis-workspace-title">
            <div className="analysis-mark"><LineChart size={22} /></div>
            <div>
              <span className="eyebrow">ANALYSIS WORKSPACE</span>
              <h1>{selected.name}</h1>
            </div>
            <AnalysisStatusPill status={selected.status} />
          </div>
          <p>{selected.description || "No description added."}</p>
          <div className="analysis-meta">
            <span>{selected.type}</span>
            <span>{linkedDatasets.length} linked datasets</span>
            <span>{linkedProject?.name ?? "Independent analysis"}</span>
            <span>Updated {formatDate(selected.updatedAt)}</span>
          </div>
        </section>

        <nav className="analysis-section-nav">
          {sections.map(({ label, icon: Icon }) => (
            <button
              key={label}
              className={section === label ? "active" : ""}
              onClick={() => setSection(label)}
            >
              <Icon size={16} /> {label}
            </button>
          ))}
        </nav>

        {section === "Overview" && (
          <AnalysisOverview
            analysis={selected}
            datasets={linkedDatasets}
            projectName={linkedProject?.name}
            onSectionChange={setSection}
          />
        )}

        {section === "Data profile" && (
          <DataProfile datasets={linkedDatasets} />
        )}

        {section === "Statistics" && (
          <Statistics datasets={linkedDatasets} />
        )}

        {section === "Distributions" && (
          <Distributions datasets={linkedDatasets} />
        )}

        {section === "Relationships" && (
          <Relationships datasets={linkedDatasets} />
        )}

        {section === "Results" && (
          <Results analysis={selected} datasets={linkedDatasets} />
        )}

        {section === "Settings" && (
          <AnalysisSettings
            analysis={selected}
            datasets={datasets}
            projects={projects}
            onUpdate={onUpdate}
            onDelete={() => {
              onDelete(selected.id);
              setSelectedId(null);
            }}
          />
        )}

        <footer className="page-footer">
          <span>NEXORA ORVYN</span>
          <span>ANALYSIS WORKSPACE · V2.0.0</span>
        </footer>
      </div>
    );
  }

  return (
    <div className="analysis-page">
      <section className="analysis-heading">
        <div>
          <span className="eyebrow">WORKSPACE / ANALYTICS</span>
          <h1>Analysis</h1>
          <p>
            Explore datasets, investigate patterns and perform statistical
            analysis in dedicated analytical workspaces.
          </p>
        </div>
        <button className="analysis-primary" onClick={() => setCreateOpen(true)}>
          <Plus size={16} /> New analysis
        </button>
      </section>

      <section className="analysis-stats">
        <AnalysisStat label="Total analyses" value={analyses.length} icon={LineChart} />
        <AnalysisStat label="In progress" value={inProgress} icon={Activity} />
        <AnalysisStat label="Completed" value={completed} icon={Check} />
        <AnalysisStat label="Drafts" value={drafts} icon={Clock3} />
      </section>

      <section className="analysis-library">
        <div className="analysis-library-heading">
          <div>
            <h2>Analysis library</h2>
            <p>
              {analyses.length} {analyses.length === 1 ? "analysis" : "analyses"} in this workspace
            </p>
          </div>
        </div>

        <div className="analysis-toolbar">
          <label className="analysis-search">
            <Search size={16} />
            <input
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Search analyses..."
            />
          </label>

          <div className="analysis-filters">
            <select value={statusFilter} onChange={(event) => setStatusFilter(event.target.value)}>
              <option value="All">All statuses</option>
              <option value="Draft">Draft</option>
              <option value="In progress">In progress</option>
              <option value="Completed">Completed</option>
              <option value="Archived">Archived</option>
            </select>

            <select value={typeFilter} onChange={(event) => setTypeFilter(event.target.value)}>
              <option value="All">All analysis types</option>
              {analysisTypes.map((type) => <option key={type}>{type}</option>)}
            </select>

            <select value={sort} onChange={(event) => setSort(event.target.value)}>
              <option value="recent">Recently updated</option>
              <option value="name">Name</option>
            </select>

            <div className="analysis-view-toggle">
              <button
                className={view === "grid" ? "selected" : ""}
                onClick={() => setView("grid")}
                aria-label="Grid view"
              ><Table2 size={16} /></button>
              <button
                className={view === "list" ? "selected" : ""}
                onClick={() => setView("list")}
                aria-label="List view"
              ><Filter size={16} /></button>
            </div>
          </div>
        </div>

        {filtered.length === 0 ? (
          <div className="analysis-empty">
            <div className="analysis-empty-icon"><LineChart size={25} /></div>
            <h3>{analyses.length === 0 ? "Your analysis library is empty" : "No matching analyses"}</h3>
            <p>
              {analyses.length === 0
                ? "Create an analysis to begin exploring datasets and investigating statistical relationships."
                : "Try changing your search or filters."}
            </p>
            {analyses.length === 0 && (
              <button className="analysis-primary" onClick={() => setCreateOpen(true)}>
                <Plus size={15} /> Create your first analysis
              </button>
            )}
          </div>
        ) : (
          <div className={view === "grid" ? "analysis-card-grid" : "analysis-list"}>
            {filtered.map((item) => (
              <article className="analysis-card" key={item.id}>
                <div className="analysis-card-top">
                  <div className="analysis-card-icon"><LineChart size={19} /></div>
                  <AnalysisStatusPill status={item.status} />
                  <button className="analysis-more" title="Analysis options" aria-label="Analysis options">
                    <MoreHorizontal size={18} />
                  </button>
                </div>
                <button className="analysis-card-title" onClick={() => openAnalysis(item.id)}>
                  {item.name}
                </button>
                <p className="analysis-card-description">
                  {item.description || "No description added."}
                </p>
                <div className="analysis-card-type">{item.type}</div>
                <div className="analysis-card-resources">
                  <span><Database size={14} /> {item.datasetIds.length} datasets</span>
                  <span><Clock3 size={13} /> {formatDate(item.updatedAt)}</span>
                </div>
                <div className="analysis-card-footer">
                  <span>{projects.find((project) => project.id === item.projectId)?.name ?? "Independent"}</span>
                  <button onClick={() => openAnalysis(item.id)}>
                    Open analysis <ArrowRight size={14} />
                  </button>
                </div>
              </article>
            ))}
          </div>
        )}
      </section>

      <footer className="page-footer">
        <span>NEXORA ORVYN</span>
        <span>ANALYSIS LIBRARY · V2.0.0</span>
      </footer>

      {createOpen && (
        <CreateAnalysisModal
          datasets={datasets}
          projects={projects}
          onClose={() => setCreateOpen(false)}
          onCreate={(analysis) => {
            onCreate(analysis);
            setCreateOpen(false);
            openAnalysis(analysis.id);
          }}
        />
      )}
    </div>
  );
}

function AnalysisOverview({
  analysis, datasets, projectName, onSectionChange,
}: {
  analysis: AnalysisRecord;
  datasets: AnalysisDataset[];
  projectName?: string;
  onSectionChange: (section: Section) => void;
}) {
  const rows = datasets.reduce((sum, dataset) => sum + dataset.records, 0);
  const columns = datasets.reduce((sum, dataset) => sum + dataset.columns, 0);

  return (
    <div className="analysis-content">
      <div className="analysis-overview-stats">
        <AnalysisStat label="Linked datasets" value={datasets.length} icon={Database} />
        <AnalysisStat label="Combined records" value={rows.toLocaleString()} icon={Table2} />
        <AnalysisStat label="Available columns" value={columns} icon={BarChart3} />
      </div>

      <div className="analysis-content-grid">
        <section className="analysis-panel">
          <div className="analysis-panel-heading">
            <div><h2>Analysis configuration</h2><p>Scope and resource associations.</p></div>
          </div>
          <div className="analysis-detail-row"><span>Analysis type</span><strong>{analysis.type}</strong></div>
          <div className="analysis-detail-row"><span>Project</span><strong>{projectName ?? "Independent"}</strong></div>
          <div className="analysis-detail-row"><span>Status</span><AnalysisStatusPill status={analysis.status} /></div>
          <div className="analysis-detail-row"><span>Created</span><strong>{formatDate(analysis.createdAt)}</strong></div>
          <div className="analysis-detail-row"><span>Last updated</span><strong>{formatDate(analysis.updatedAt)}</strong></div>
        </section>

        <section className="analysis-panel">
          <div className="analysis-panel-heading">
            <div><h2>Connected datasets</h2><p>Data resources available to this analysis.</p></div>
            <button onClick={() => onSectionChange("Data profile")}>View profile <ArrowRight size={14} /></button>
          </div>
          {datasets.length === 0 ? (
            <div className="analysis-inline-empty"><Database size={19} /><span>No datasets connected. Add datasets in Analysis Settings.</span></div>
          ) : datasets.map((dataset) => (
            <div className="analysis-dataset-row" key={dataset.id}>
              <div className="analysis-dataset-icon"><FileSpreadsheet size={18} /></div>
              <div><strong>{dataset.name}</strong><span>{dataset.format} · {dataset.records.toLocaleString()} records · {dataset.columns} columns</span></div>
            </div>
          ))}
        </section>
      </div>

      <section className="analysis-panel analysis-next-panel">
        <div className="analysis-next-icon"><FlaskConical size={20} /></div>
        <div>
          <h3>Explore your data</h3>
          <p>Start with a data profile, review descriptive statistics and investigate relationships between variables.</p>
        </div>
        <button onClick={() => onSectionChange("Data profile")}>Explore data <ArrowRight size={14} /></button>
      </section>
    </div>
  );
}

function DataProfile({ datasets }: { datasets: AnalysisDataset[] }) {
  if (!datasets.length) return <AnalysisEmpty title="No datasets to profile" description="Connect at least one dataset in Analysis Settings to inspect its structure." />;

  return (
    <div className="analysis-content">
      <div className="analysis-section-intro"><h2>Data profile</h2><p>Structural information about the datasets connected to this analysis.</p></div>
      {datasets.map((dataset) => {
        const rows = dataset.previewRows ?? [];
        const fields = rows.length ? Object.keys(rows[0]) : [];
        const missing = fields.map((field) => ({
          field,
          count: rows.filter((row) => row[field] === null || row[field] === undefined || row[field] === "").length,
        }));

        return (
          <section className="analysis-panel" key={dataset.id}>
            <div className="analysis-panel-heading">
              <div><h2>{dataset.name}</h2><p>{dataset.format} dataset profile</p></div>
              <span className="analysis-neutral-tag">Dataset</span>
            </div>
            <div className="analysis-overview-stats">
              <AnalysisStat label="Records" value={dataset.records.toLocaleString()} icon={Table2} />
              <AnalysisStat label="Columns" value={dataset.columns} icon={Database} />
              <AnalysisStat label="Preview rows" value={rows.length} icon={FileSpreadsheet} />
            </div>
            <div className="analysis-table-wrap">
              <table className="analysis-table">
                <thead><tr><th>Column</th><th>Detected type</th><th>Missing values in preview</th></tr></thead>
                <tbody>
                  {fields.map((field) => {
                    const value = rows.find((row) => row[field] !== null && row[field] !== undefined)?.[field];
                    const type = typeof value === "number" ? "Numeric" : value instanceof Date ? "Date" : "Text / categorical";
                    return <tr key={field}><td>{field}</td><td>{type}</td><td>{missing.find((item) => item.field === field)?.count ?? 0}</td></tr>;
                  })}
                  {!fields.length && <tr><td colSpan={3}>Column-level preview information is unavailable.</td></tr>}
                </tbody>
              </table>
            </div>
            <p className="analysis-footnote">Missing-value counts are calculated from the available preview rows, not the full dataset.</p>
          </section>
        );
      })}
    </div>
  );
}

function Statistics({ datasets }: { datasets: AnalysisDataset[] }) {
  const numericColumns = datasets.flatMap((dataset) => {
    const rows = dataset.previewRows ?? [];
    if (!rows.length) return [];
    return Object.keys(rows[0]).flatMap((field) => {
      const values = rows.map((row) => Number(row[field])).filter((value) => Number.isFinite(value));
      if (!values.length || values.length !== rows.filter((row) => row[field] !== "" && row[field] !== null && row[field] !== undefined).length) return [];
      const sorted = [...values].sort((a, b) => a - b);
      const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
      const variance = values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / values.length;
      return [{
        dataset: dataset.name, field, count: values.length, mean,
        median: sorted[Math.floor(sorted.length / 2)],
        min: sorted[0], max: sorted[sorted.length - 1],
        std: Math.sqrt(variance),
      }];
    });
  });

  return (
    <div className="analysis-content">
      <div className="analysis-section-intro"><h2>Descriptive statistics</h2><p>Numeric summaries calculated from the available dataset previews.</p></div>
      {!datasets.length ? <AnalysisEmpty title="No datasets connected" description="Connect datasets to calculate descriptive statistics." /> :
        <section className="analysis-panel">
          <div className="analysis-table-wrap">
            <table className="analysis-table">
              <thead><tr><th>Dataset / variable</th><th>Count</th><th>Mean</th><th>Median</th><th>Std. dev.</th><th>Minimum</th><th>Maximum</th></tr></thead>
              <tbody>
                {numericColumns.map((item) => (
                  <tr key={`${item.dataset}-${item.field}`}>
                    <td><strong>{item.field}</strong><span className="analysis-cell-sub">{item.dataset}</span></td>
                    <td>{item.count}</td><td>{fmt(item.mean)}</td><td>{fmt(item.median)}</td>
                    <td>{fmt(item.std)}</td><td>{fmt(item.min)}</td><td>{fmt(item.max)}</td>
                  </tr>
                ))}
                {!numericColumns.length && <tr><td colSpan={7}>No numeric columns detected in the available preview rows.</td></tr>}
              </tbody>
            </table>
          </div>
          <p className="analysis-footnote">Calculations use population standard deviation and the available preview rows only.</p>
        </section>
      }
    </div>
  );
}

function Distributions({ datasets }: { datasets: AnalysisDataset[] }) {
  const [datasetId, setDatasetId] = useState(datasets[0]?.id ?? "");
  const dataset = datasets.find((item) => item.id === datasetId) ?? datasets[0];
  const rows = dataset?.previewRows ?? [];
  const fields = rows.length ? Object.keys(rows[0]) : [];
  const [field, setField] = useState("");

  const selectedField = field || fields[0] || "";
  const values = rows.map((row) => row[selectedField]).filter((value) => value !== null && value !== undefined && value !== "");
  const numeric = values.length > 0 && values.every((value) => Number.isFinite(Number(value)));
  const buckets = numeric
    ? (() => {
        const numbers = values.map(Number);
        const min = Math.min(...numbers);
        const max = Math.max(...numbers);
        const count = Math.min(8, Math.max(1, Math.ceil(Math.sqrt(numbers.length))));
        const width = max === min ? 1 : (max - min) / count;
        return Array.from({ length: count }, (_, index) => ({
          label: max === min ? fmt(min) : `${fmt(min + index * width)}–${fmt(index === count - 1 ? max : min + (index + 1) * width)}`,
          count: numbers.filter((value) => index === count - 1
            ? value >= min + index * width && value <= max
            : value >= min + index * width && value < min + (index + 1) * width).length,
        }));
      })()
    : Object.entries(values.reduce<Record<string, number>>((acc, value) => {
        const key = String(value);
        acc[key] = (acc[key] ?? 0) + 1;
        return acc;
      }, {})).sort((a, b) => b[1] - a[1]).slice(0, 12).map(([label, count]) => ({ label, count }));

  const maxCount = Math.max(1, ...buckets.map((bucket) => bucket.count));

  return (
    <div className="analysis-content">
      <div className="analysis-section-intro"><h2>Variable distributions</h2><p>Inspect numeric distributions and categorical frequencies from dataset previews.</p></div>
      {!dataset ? <AnalysisEmpty title="No datasets connected" description="Connect a dataset to inspect variable distributions." /> :
        <section className="analysis-panel">
          <div className="analysis-chart-controls">
            <label>Dataset<select value={dataset.id} onChange={(event) => { setDatasetId(event.target.value); setField(""); }}>{datasets.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}</select></label>
            <label>Variable<select value={selectedField} onChange={(event) => setField(event.target.value)}>{fields.map((item) => <option key={item}>{item}</option>)}</select></label>
          </div>
          {!buckets.length ? <p className="analysis-footnote">No preview values are available for this variable.</p> :
            <div className="analysis-bars">
              {buckets.map((bucket) => (
                <div className="analysis-bar-row" key={bucket.label}>
                  <span title={bucket.label}>{bucket.label}</span>
                  <div className="analysis-bar-track"><div className="analysis-bar-fill" style={{ width: `${bucket.count / maxCount * 100}%` }} /></div>
                  <strong>{bucket.count}</strong>
                </div>
              ))}
            </div>
          }
          <p className="analysis-footnote">{numeric ? "Numeric histogram approximation" : "Categorical frequency distribution"} · Based on {values.length} preview values.</p>
        </section>
      }
    </div>
  );
}

function Relationships({ datasets }: { datasets: AnalysisDataset[] }) {
  const [datasetId, setDatasetId] = useState(datasets[0]?.id ?? "");
  const dataset = datasets.find((item) => item.id === datasetId) ?? datasets[0];
  const rows = dataset?.previewRows ?? [];
  const fields = rows.length ? Object.keys(rows[0]) : [];
  const numericFields = fields.filter((field) => rows.length && rows.every((row) =>
    row[field] !== "" && row[field] !== null && row[field] !== undefined && Number.isFinite(Number(row[field]))));
  const correlations = numericFields.flatMap((x, index) => numericFields.slice(index + 1).map((y) => {
    const a = rows.map((row) => Number(row[x]));
    const b = rows.map((row) => Number(row[y]));
    const meanA = a.reduce((sum, value) => sum + value, 0) / a.length;
    const meanB = b.reduce((sum, value) => sum + value, 0) / b.length;
    const numerator = a.reduce((sum, value, i) => sum + (value - meanA) * (b[i] - meanB), 0);
    const denominator = Math.sqrt(a.reduce((sum, value) => sum + (value - meanA) ** 2, 0) * b.reduce((sum, value) => sum + (value - meanB) ** 2, 0));
    return { x, y, r: denominator ? numerator / denominator : 0 };
  }));

  return (
    <div className="analysis-content">
      <div className="analysis-section-intro"><h2>Variable relationships</h2><p>Explore pairwise Pearson correlations between numeric variables.</p></div>
      {!dataset ? <AnalysisEmpty title="No datasets connected" description="Connect a dataset to examine relationships between variables." /> :
        <section className="analysis-panel">
          <div className="analysis-chart-controls">
            <label>Dataset<select value={dataset.id} onChange={(event) => setDatasetId(event.target.value)}>{datasets.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}</select></label>
          </div>
          <div className="analysis-table-wrap">
            <table className="analysis-table">
              <thead><tr><th>Variable A</th><th>Variable B</th><th>Pearson correlation</th><th>Direction</th></tr></thead>
              <tbody>
                {correlations.map((item) => <tr key={`${item.x}-${item.y}`}><td>{item.x}</td><td>{item.y}</td><td>{item.r.toFixed(4)}</td><td>{item.r > 0 ? "Positive" : item.r < 0 ? "Negative" : "None"}</td></tr>)}
                {!correlations.length && <tr><td colSpan={4}>At least two numeric columns with preview data are required.</td></tr>}
              </tbody>
            </table>
          </div>
          <p className="analysis-footnote">Correlation does not establish causation. Calculations use preview rows only.</p>
        </section>
      }
    </div>
  );
}

function Results({ analysis, datasets }: { analysis: AnalysisRecord; datasets: AnalysisDataset[] }) {
  return (
    <div className="analysis-content">
      <div className="analysis-section-intro"><h2>Analysis results</h2><p>Findings and outputs associated with this analytical workspace.</p></div>
      <section className="analysis-panel">
        <div className="analysis-results-header"><div className="analysis-results-icon"><FlaskConical size={20} /></div><div><h2>{analysis.name}</h2><p>{analysis.type}</p></div></div>
        <div className="analysis-result-grid">
          <div><span>Datasets referenced</span><strong>{datasets.length}</strong></div>
          <div><span>Preview records available</span><strong>{datasets.reduce((sum, item) => sum + (item.previewRows?.length ?? 0), 0)}</strong></div>
          <div><span>Analysis status</span><strong>{analysis.status}</strong></div>
        </div>
        <p className="analysis-footnote">This workspace currently computes descriptive outputs locally from imported dataset previews. Persistent analysis runs, exports and full-dataset execution will be connected in a later backend phase.</p>
      </section>
    </div>
  );
}

function AnalysisSettings({
  analysis, datasets, projects, onUpdate, onDelete,
}: {
  analysis: AnalysisRecord;
  datasets: AnalysisDataset[];
  projects: AnalysisProject[];
  onUpdate: (analysis: AnalysisRecord) => void;
  onDelete: () => void;
}) {
  const [name, setName] = useState(analysis.name);
  const [description, setDescription] = useState(analysis.description);
  const [type, setType] = useState(analysis.type);
  const [status, setStatus] = useState<AnalysisStatus>(analysis.status);
  const [projectId, setProjectId] = useState(analysis.projectId);
  const [datasetIds, setDatasetIds] = useState(analysis.datasetIds);
  const [saved, setSaved] = useState(false);

  function toggleDataset(id: string) {
    setDatasetIds((current) => current.includes(id)
      ? current.filter((item) => item !== id)
      : [...current, id]);
    setSaved(false);
  }

  function save() {
    if (!name.trim() || !datasetIds.length) return;
    onUpdate({
      ...analysis, name: name.trim(), description: description.trim(),
      type, status, projectId, datasetIds, updatedAt: new Date().toISOString(),
    });
    setSaved(true);
  }

  return (
    <div className="analysis-content">
      <section className="analysis-panel analysis-settings-panel">
        <div className="analysis-panel-heading"><div><h2>Analysis configuration</h2><p>Manage the identity, status and resources of this analysis.</p></div></div>
        <label>Analysis name<input value={name} onChange={(event) => { setName(event.target.value); setSaved(false); }} maxLength={100} /></label>
        <label>Description<textarea value={description} onChange={(event) => { setDescription(event.target.value); setSaved(false); }} rows={4} maxLength={600} /></label>
        <label>Analysis type<select value={type} onChange={(event) => { setType(event.target.value); setSaved(false); }}>{analysisTypes.map((item) => <option key={item}>{item}</option>)}</select></label>
        <label>Status<select value={status} onChange={(event) => { setStatus(event.target.value as AnalysisStatus); setSaved(false); }}><option>Draft</option><option>In progress</option><option>Completed</option><option>Archived</option></select></label>
        <label>Associated project<select value={projectId} onChange={(event) => { setProjectId(event.target.value); setSaved(false); }}><option value="">Independent analysis</option>{projects.map((project) => <option key={project.id} value={project.id}>{project.name}</option>)}</select></label>

        <div className="analysis-dataset-picker">
          <div><h3>Connected datasets</h3><p>Select one or more workspace datasets. Datasets can be reused in other analyses.</p></div>
          {!datasets.length ? <p className="analysis-footnote">No workspace datasets are available.</p> :
            datasets.map((dataset) => (
              <label className="analysis-dataset-option" key={dataset.id}>
                <input type="checkbox" checked={datasetIds.includes(dataset.id)} onChange={() => toggleDataset(dataset.id)} />
                <span className="analysis-dataset-icon"><FileSpreadsheet size={17} /></span>
                <span><strong>{dataset.name}</strong><small>{dataset.format} · {dataset.records.toLocaleString()} records · {dataset.columns} columns</small></span>
              </label>
            ))
          }
        </div>

        <div className="analysis-settings-footer">
          {saved && <span className="analysis-saved"><Check size={14} /> Changes saved locally</span>}
          <button className="analysis-primary" disabled={!name.trim() || !datasetIds.length} onClick={save}>Save changes</button>
        </div>
        <p className="analysis-footnote">Changes currently exist in this browser session only.</p>
      </section>

      <section className="analysis-danger-zone">
        <div><h3>Delete analysis</h3><p>Delete this analysis workspace. Its linked datasets and project will not be deleted.</p></div>
        <button onClick={onDelete}><Trash2 size={15} /> Delete analysis</button>
      </section>
    </div>
  );
}

function CreateAnalysisModal({
  datasets, projects, onClose, onCreate,
}: {
  datasets: AnalysisDataset[];
  projects: AnalysisProject[];
  onClose: () => void;
  onCreate: (analysis: AnalysisRecord) => void;
}) {
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [type, setType] = useState(analysisTypes[0]);
  const [projectId, setProjectId] = useState("");
  const [datasetIds, setDatasetIds] = useState<string[]>([]);

  function submit(event: React.FormEvent) {
    event.preventDefault();
    if (!name.trim() || !datasetIds.length) return;
    const now = new Date().toISOString();
    onCreate({
      id: `analysis-${Date.now()}`,
      name: name.trim(),
      description: description.trim(),
      type,
      status: "Draft",
      datasetIds,
      projectId,
      createdAt: now,
      updatedAt: now,
    });
  }

  return (
    <div className="analysis-modal-backdrop" onMouseDown={(event) => { if (event.target === event.currentTarget) onClose(); }}>
      <section className="analysis-modal" role="dialog" aria-modal="true" aria-labelledby="analysis-create-title">
        <div className="analysis-modal-header">
          <div><span className="eyebrow">NEW WORKSPACE RESOURCE</span><h2 id="analysis-create-title">Create an analysis</h2><p>Configure a new analytical workspace.</p></div>
          <button onClick={onClose} aria-label="Close"><X size={19} /></button>
        </div>
        <form onSubmit={submit}>
          <label>Analysis name <span>*</span><input autoFocus required maxLength={100} value={name} onChange={(event) => setName(event.target.value)} placeholder="e.g. Customer behaviour analysis" /></label>
          <label>Description<textarea rows={3} maxLength={600} value={description} onChange={(event) => setDescription(event.target.value)} placeholder="Describe the purpose of this analysis..." /></label>
          <label>Analysis type<select value={type} onChange={(event) => setType(event.target.value)}>{analysisTypes.map((item) => <option key={item}>{item}</option>)}</select></label>
          <label>Associated project<select value={projectId} onChange={(event) => setProjectId(event.target.value)}><option value="">Independent analysis</option>{projects.map((project) => <option key={project.id} value={project.id}>{project.name}</option>)}</select></label>
          <div className="analysis-modal-datasets">
            <div><strong>Datasets <span>*</span></strong><p>Select at least one dataset. You can reuse datasets across analyses.</p></div>
            {!datasets.length ? <div className="analysis-no-datasets"><Database size={18} /><span>Import a dataset before creating an analysis.</span></div> :
              datasets.map((dataset) => (
                <label className="analysis-dataset-option" key={dataset.id}>
                  <input type="checkbox" checked={datasetIds.includes(dataset.id)} onChange={() => setDatasetIds((current) => current.includes(dataset.id) ? current.filter((id) => id !== dataset.id) : [...current, dataset.id])} />
                  <span className="analysis-dataset-icon"><FileSpreadsheet size={17} /></span>
                  <span><strong>{dataset.name}</strong><small>{dataset.format} · {dataset.records.toLocaleString()} records · {dataset.columns} columns</small></span>
                </label>
              ))
            }
          </div>
          <div className="analysis-modal-actions">
            <button type="button" className="analysis-cancel" onClick={onClose}>Cancel</button>
            <button className="analysis-primary" type="submit" disabled={!name.trim() || !datasetIds.length}><Plus size={15} /> Create analysis</button>
          </div>
        </form>
      </section>
    </div>
  );
}

function AnalysisStat({ label, value, icon: Icon }: { label: string; value: string | number; icon: typeof LineChart }) {
  return <div className="analysis-stat">
    <div className="analysis-stat-icon"><Icon size={18} /></div>
    <div><span>{label}</span><strong>{value}</strong></div>
  </div>;
}

function AnalysisStatusPill({ status }: { status: AnalysisStatus }) {
  return <span className={`analysis-status analysis-status-${status.toLowerCase().replace(" ", "-")}`}>{status}</span>;
}

function AnalysisEmpty({ title, description }: { title: string; description: string }) {
  return <section className="analysis-panel analysis-empty-inline">
    <div className="analysis-empty-icon"><Database size={22} /></div><h3>{title}</h3><p>{description}</p>
  </section>;
}

function formatDate(value: string) {
  return new Intl.DateTimeFormat("en", { day: "numeric", month: "short", year: "numeric" }).format(new Date(value));
}

function fmt(value: number) {
  return Number.isFinite(value) ? Number(value.toFixed(3)).toLocaleString() : "—";
}
