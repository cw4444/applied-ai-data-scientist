import React, { useMemo, useState } from 'react';
import { createRoot } from 'react-dom/client';
import {
  Activity,
  AlertTriangle,
  BarChart3,
  BrainCircuit,
  CheckCircle2,
  ChevronRight,
  Database,
  FileText,
  FlaskConical,
  Gauge,
  GitBranch,
  HeartPulse,
  PackageCheck,
  RefreshCw,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Users,
  Workflow,
  Zap,
} from 'lucide-react';
import './styles.css';

const scenarios = {
  baseline: {
    label: 'Baseline dispensing cohort',
    size: 1284200,
    risk: 31,
    auc: 0.842,
    f1: 0.71,
    calibration: 0.036,
    drift: 0.11,
    fairnessGap: 0.07,
    uplift: '18.4k fewer missed refills / quarter',
    story: 'A balanced production-like cohort with moderate adherence risk, stable feature distributions, and intervention capacity tuned to the highest-risk 22% of patients.',
  },
  seasonal: {
    label: 'Winter pressure simulation',
    size: 1439800,
    risk: 42,
    auc: 0.826,
    f1: 0.68,
    calibration: 0.051,
    drift: 0.24,
    fairnessGap: 0.11,
    uplift: '26.1k proactive sync opportunities',
    story: 'Ordering gaps increase around holiday closures and delayed deliveries; monitoring flags pharmacy-region drift before the model is retrained.',
  },
  polypharmacy: {
    label: 'Polypharmacy sync focus',
    size: 682500,
    risk: 48,
    auc: 0.868,
    f1: 0.74,
    calibration: 0.029,
    drift: 0.08,
    fairnessGap: 0.05,
    uplift: '12.7k consolidated order cycles',
    story: 'Patients with complex medication schedules benefit from synchronisation features and explainable cycle-variance signals.',
  },
};

const cohortRows = [
  { id: 'P-1048', segment: 'Working age, repeat statin', daysLate: 9, cycleVar: 0.31, risk: 72, driver: 'late repeat pattern' },
  { id: 'P-2281', segment: 'Older adult, 5+ medicines', daysLate: 3, cycleVar: 0.47, risk: 64, driver: 'cycle instability' },
  { id: 'P-8820', segment: 'Rural pharmacy region', daysLate: 12, cycleVar: 0.22, risk: 81, driver: 'delivery gap' },
  { id: 'P-3407', segment: 'New long-term therapy', daysLate: 5, cycleVar: 0.18, risk: 53, driver: 'first 90 days' },
];

const pipeline = [
  ['Feature engine', '28 temporal signals', Database],
  ['Cross-validate', '5 folds, grouped by patient', GitBranch],
  ['Calibrate', 'isotonic risk curve', Gauge],
  ['Explain', 'SHAP-ready drivers', Sparkles],
  ['Package', 'Azure ML endpoint bundle', PackageCheck],
  ['Monitor', 'drift + fairness gates', Activity],
];

const featureWeights = [
  { name: 'Days since expected refill', value: 88 },
  { name: 'Cycle variance over 6 orders', value: 74 },
  { name: 'Medication count', value: 61 },
  { name: 'Prior missed refill streak', value: 54 },
  { name: 'Pharmacy region delay index', value: 46 },
];

const fairness = [
  { group: 'Age 65+', recall: 0.78, precision: 0.69 },
  { group: 'Working age', recall: 0.75, precision: 0.72 },
  { group: 'High deprivation', recall: 0.73, precision: 0.66 },
  { group: 'Rural access', recall: 0.71, precision: 0.65 },
];

function formatNumber(value) {
  return new Intl.NumberFormat('en-GB').format(value);
}

function MetricCard({ icon: Icon, label, value, detail, tone = 'green' }) {
  return (
    <article className={`metric-card ${tone}`}>
      <div className="metric-icon"><Icon size={19} /></div>
      <div>
        <p>{label}</p>
        <strong>{value}</strong>
        <span>{detail}</span>
      </div>
    </article>
  );
}

function MiniBars({ threshold }) {
  return (
    <div className="mini-bars" aria-label="calibration distribution chart">
      {[22, 37, 48, 61, 74, 67, 54, 43, 29, 18].map((height, index) => (
        <span key={index} style={{ height: `${height + (threshold - 50) / 5}px` }} />
      ))}
    </div>
  );
}

function Timeline({ selected, setSelected }) {
  return (
    <section className="panel timeline-panel">
      <div className="panel-heading">
        <div>
          <span className="eyebrow">Synthetic cohort</span>
          <h2>Prescription ordering behaviour</h2>
        </div>
        <button className="ghost-button"><SlidersHorizontal size={16} /> Feature view</button>
      </div>
      <div className="timeline-grid">
        {cohortRows.map((row) => (
          <button key={row.id} className={`patient-row ${selected.id === row.id ? 'active' : ''}`} onClick={() => setSelected(row)}>
            <div className="patient-copy">
              <strong>{row.id}</strong>
              <span>{row.segment}</span>
            </div>
            <div className="cycle-line">
              {[0, 1, 2, 3, 4, 5].map((i) => (
                <i key={i} className={i > 3 && row.risk > 65 ? 'late' : i === 2 ? 'warn' : ''} />
              ))}
            </div>
            <div className="risk-pill">{row.risk}% risk</div>
          </button>
        ))}
      </div>
      <div className="patient-detail">
        <HeartPulse size={20} />
        <div>
          <b>{selected.id} intervention rationale</b>
          <p>{selected.daysLate} days late, {selected.cycleVar.toFixed(2)} cycle variance, primary driver: {selected.driver}. Suggested action: pharmacy sync call before next expected refill.</p>
        </div>
      </div>
    </section>
  );
}

function App() {
  const [scenarioKey, setScenarioKey] = useState('baseline');
  const [threshold, setThreshold] = useState(62);
  const [selected, setSelected] = useState(cohortRows[0]);
  const [runCount, setRunCount] = useState(14);
  const scenario = scenarios[scenarioKey];

  const modelSummary = useMemo(() => {
    const flagged = Math.round(scenario.size * ((100 - threshold) / 100) * (scenario.risk / 100));
    return {
      flagged,
      precision: Math.max(0.57, scenario.f1 + (threshold - 60) / 220).toFixed(2),
      recall: Math.min(0.91, scenario.f1 + (68 - threshold) / 180).toFixed(2),
    };
  }, [scenario, threshold]);

  function rerunAutomation() {
    setRunCount((value) => value + 1);
    setSelected(cohortRows[(runCount + 1) % cohortRows.length]);
  }

  return (
    <main className="app-shell">
      <aside className="side-rail" aria-label="AI lab workflow">
        <div className="brand-mark"><BrainCircuit size={26} /><span>MedLab</span></div>
        {['Cohort', 'Features', 'Model', 'Fairness', 'Monitor'].map((item, index) => (
          <a className={index === 2 ? 'active' : ''} href={`#${item.toLowerCase()}`} key={item}>{String(index + 1).padStart(2, '0')}<span>{item}</span></a>
        ))}
        <div className="rail-note"><ShieldCheck size={17} /> Safety rules stay outside the predictive score.</div>
      </aside>

      <section className="workspace">
        <header className="topbar">
          <div>
            <span className="eyebrow">Applied AI data scientist demo</span>
            <h1>Medication Behaviour AI Lab</h1>
          </div>
          <div className="toolbar">
            <select value={scenarioKey} onChange={(event) => setScenarioKey(event.target.value)} aria-label="Scenario selector">
              {Object.entries(scenarios).map(([key, value]) => <option value={key} key={key}>{value.label}</option>)}
            </select>
            <button className="primary-button" onClick={rerunAutomation}><RefreshCw size={16} /> Generate cohort</button>
          </div>
        </header>

        <section className="hero-band">
          <div className="hero-copy">
            <span className="eyebrow">Automatable MVP</span>
            <h2>From prescription orders to validated, monitored adherence risk.</h2>
            <p>{scenario.story}</p>
          </div>
          <MetricCard icon={Users} label="Cohort size" value={formatNumber(scenario.size)} detail="synthetic medication-order rows" />
          <MetricCard icon={AlertTriangle} label="Adherence risk" value={`${scenario.risk}%`} detail={`${formatNumber(modelSummary.flagged)} patients above threshold`} tone="amber" />
          <MetricCard icon={BarChart3} label="Validation" value={`AUC ${scenario.auc}`} detail={`F1 ${scenario.f1} / ECE ${scenario.calibration}`} />
        </section>

        <section className="dashboard-grid">
          <Timeline selected={selected} setSelected={setSelected} />

          <section className="panel model-panel">
            <div className="panel-heading">
              <div><span className="eyebrow">Evaluation</span><h2>Model validation cockpit</h2></div>
              <span className="run-badge">run #{runCount}</span>
            </div>
            <MiniBars threshold={threshold} />
            <label className="threshold-control">Intervention threshold <b>{threshold}%</b>
              <input type="range" min="45" max="82" value={threshold} onChange={(event) => setThreshold(Number(event.target.value))} />
            </label>
            <div className="eval-stack">
              <div><span>Precision</span><strong>{modelSummary.precision}</strong></div>
              <div><span>Recall</span><strong>{modelSummary.recall}</strong></div>
              <div><span>Drift index</span><strong>{scenario.drift}</strong></div>
            </div>
          </section>

          <section className="panel model-card-panel">
            <div className="panel-heading"><div><span className="eyebrow">Stakeholder output</span><h2>Model card draft</h2></div><FileText size={20} /></div>
            <p className="narrative">This candidate model predicts missed-refill risk over the next ordering cycle using temporal refill behaviour, cycle variance, medication count, and access-delay features.</p>
            <div className="safety-list">
              <span><CheckCircle2 size={16} /> Human review before patient-facing messaging</span>
              <span><CheckCircle2 size={16} /> No protected characteristics used as direct features</span>
              <span><CheckCircle2 size={16} /> Retrain gate when drift &gt; 0.20 for two weeks</span>
            </div>
            <div className="business-case"><Zap size={18} /><b>{scenario.uplift}</b><small>Estimated value surfaced for prioritisation workshop.</small></div>
          </section>
        </section>

        <section className="lower-grid">
          <section className="panel fairness-panel" id="fairness">
            <div className="panel-heading"><div><span className="eyebrow">Fairness</span><h2>Cohort performance checks</h2></div><span className={scenario.fairnessGap > 0.1 ? 'status warn' : 'status ok'}>{scenario.fairnessGap > 0.1 ? 'review' : 'pass'}</span></div>
            {fairness.map((row) => (
              <div className="fair-row" key={row.group}>
                <span>{row.group}</span>
                <div><i style={{ width: `${row.recall * 100}%` }} /></div>
                <b>{row.recall.toFixed(2)} recall</b>
              </div>
            ))}
          </section>

          <section className="panel explain-panel">
            <div className="panel-heading"><div><span className="eyebrow">Explainability</span><h2>Top feature drivers</h2></div><FlaskConical size={20} /></div>
            {featureWeights.map((feature) => (
              <div className="feature-row" key={feature.name}>
                <span>{feature.name}</span>
                <div><i style={{ width: `${feature.value}%` }} /></div>
              </div>
            ))}
          </section>
        </section>

        <section className="pipeline-panel" id="monitor">
          <div className="panel-heading"><div><span className="eyebrow">Agentic automation sketch</span><h2>Repeatable ML delivery pipeline</h2></div><Workflow size={21} /></div>
          <div className="pipeline-flow">
            {pipeline.map(([title, text, Icon], index) => (
              <React.Fragment key={title}>
                <article><Icon size={19} /><b>{title}</b><span>{text}</span></article>
                {index < pipeline.length - 1 && <ChevronRight className="pipe-arrow" size={18} />}
              </React.Fragment>
            ))}
          </div>
        </section>
      </section>
    </main>
  );
}

createRoot(document.getElementById('root')).render(<App />);