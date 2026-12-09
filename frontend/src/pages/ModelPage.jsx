import { Fragment, useEffect, useRef, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { api, fmt, pct } from '../api'
import { useAsync } from '../hooks'
import { useWorkspace } from '../components/Workspace'
import Plot from '../components/Plot'
import { FIT, METRIC_HELP, METRIC_NAME } from '../lib/guide'
import { Badge, Button, Card, Disclose, DownloadButton, Empty, ErrorNote, Field, Icon, Loading, Notice, Page, ResultView, Seg, Table } from '../components/ui'
import { fitBadge } from './ResultsPage'
import DataTable from '../components/DataTable'

const KEY = { classification: ['accuracy', 'f1', 'roc_auc'], regression: ['r2', 'mae', 'rmse'], clustering: ['silhouette', 'n_clusters', 'noise_pct'] }
const TABS = [['summary', 'Summary'], ['charts', 'Charts'], ['explain', 'Explain'], ['checks', 'Deeper checks'], ['predict', 'Try it'], ['score', 'Score new data'], ['export', 'Download']]
const MAIN = { classification: ['confusion', 'roc', 'importance'], regression: ['actual_vs_predicted', 'residuals', 'importance'], clustering: ['cluster_scatter', 'cluster_sizes', 'cluster_sweep'] }

function Summary({ model }) {
  const m = model.metrics, keys = KEY[model.task].filter((k) => m.test[k] !== undefined)
  const f = FIT[m.diagnosis?.status]
  return (
    <>
      <div className="tiles">{keys.map((k) => <div key={k} className="tile"><div className="v">{fmt(m.test[k], 3)}</div><div className="l">{METRIC_NAME[k] || k}</div><div className="small muted" style={{ marginTop: 4 }}>{METRIC_HELP[k]}</div></div>)}</div>
      {f && <div className="section"><Notice kind={f.kind} title={`${f.label}.`}>{f.text}</Notice>
        {m.diagnosis.notes?.length > 0 && <ul className="plain small mt-s">{m.diagnosis.notes.map((n, i) => <li key={i}>{n}</li>)}</ul>}
        {m.diagnosis.suggestions?.length > 0 && <><h4 className="mt-s">What you could try</h4><ul className="plain small">{m.diagnosis.suggestions.map((n, i) => <li key={i}>{n}</li>)}</ul></>}</div>}
      <div className="section col">
        <Disclose title="All scores" sub={`${Object.keys(m.test).length} metrics`}><Table dense rows={Object.keys(m.test).map((k) => ({ k, test: m.test[k], train: m.train?.[k] }))} columns={[
          { key: 'k', label: 'Metric', render: (r) => <span title={METRIC_HELP[r.k]}>{METRIC_NAME[r.k] || r.k}</span> }, { key: 'train', label: 'Training data', num: true, render: (r) => fmt(r.train, 4) }, { key: 'test', label: 'Unseen data', num: true, render: (r) => <strong>{fmt(r.test, 4)}</strong> }]} />
          {m.cv && <p className="small muted mt-s">{m.cv.folds}-fold cross-validation: {fmt(m.cv.mean, 4)} ± {fmt(m.cv.std, 4)}. Baseline (always guess the most common answer): {fmt(m.baseline, 3)}.</p>}</Disclose>
        <Disclose title="How it was trained"><dl className="kv mt-s">
          <dt>Algorithm</dt><dd>{model.algorithm.replace(/_/g, ' ')}</dd>
          <dt>Settings</dt><dd className="mono">{Object.entries(m.params || {}).map(([k, v]) => `${k}=${v}`).join(', ') || 'defaults'}</dd>
          {m.n_train && <><dt>Rows</dt><dd>{m.n_train.toLocaleString()} train{m.n_test ? ` · ${m.n_test.toLocaleString()} test` : ''} · {m.n_features} columns used</dd></>}
          {m.fit_seconds !== undefined && <><dt>Training time</dt><dd>{m.fit_seconds}s</dd></>}</dl>
          {m.dropped_features?.length > 0 && <p className="small muted">Skipped: {m.dropped_features.map((d) => `${d.column} (${d.reason})`).join('; ')}</p>}
          {m.tuning && <p className="small">Fine-tuning found a CV score of {fmt(m.tuning.best_value, 4)} after {m.tuning.trials.length} trials.</p>}</Disclose>
      </div>
    </>
  )
}

function Charts({ id, model }) {
  const { data, error } = useAsync(() => api.get(`/api/models/${id}/plots`), [id])
  const [lc, setLc] = useState(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState(null)
  if (error) return <ErrorNote error={error} />
  if (!data) return <Loading />
  const main = MAIN[model.task].filter((k) => data[k])
  const more = Object.keys(data).filter((k) => !main.includes(k) && k !== 'learning_curve')
  const lcFig = lc || data.learning_curve
  async function computeLc() { setBusy(true); setErr(null); try { setLc((await api.post(`/api/models/${id}/learning-curve`)).figure) } catch (e) { setErr(e) } finally { setBusy(false) } }
  const prof = model.metrics?.cluster?.profile
  return (
    <>
      <div className="col">{main.map((k) => <Card key={k}><Plot figure={data[k]} /></Card>)}</div>
      {(more.length > 0 || model.task !== 'clustering') && <div className="section"><Disclose title="More charts" sub={`${more.length + (model.task !== 'clustering' ? 1 : 0)} more`}>
        <div className="col mt-s">{more.map((k) => <Plot key={k} figure={data[k]} />)}
          {model.task !== 'clustering' && (lcFig ? <Plot figure={lcFig} /> : <div><p className="small muted">The learning curve shows whether more data would help.</p><Button size="sm" disabled={busy} onClick={computeLc}>{busy ? 'Computing…' : 'Compute learning curve'}</Button></div>)}
          <ErrorNote error={err} /></div></Disclose></div>}
      {prof?.length > 0 && <div className="section"><Disclose title="Group profiles" sub="average of each column per group"><Table dense rows={prof} columns={Object.keys(prof[0]).map((k) => ({ key: k, label: k === '__cluster__' ? 'Group' : k, num: k !== '__cluster__', render: (r) => fmt(r[k], 3) }))} /></Disclose></div>}
    </>
  )
}

function Explain({ id, model }) {
  const plots = useAsync(() => api.get(`/api/models/${id}/plots`), [id])
  const [state, setState] = useState({ loading: false, data: null })
  const run = async () => { setState({ loading: true, data: null }); try { setState({ loading: false, data: await api.get(`/api/models/${id}/shap`) }) } catch (e) { setState({ loading: false, data: { available: false, error: e.message } }) } }
  if (model.task === 'clustering') return <Notice kind="info">Explanations apply to prediction models. For groups, see the group profiles under Charts.</Notice>
  const d = state.data
  return (
    <>
      <h2>What matters most</h2>
      <p className="muted small">Each bar shows how much the score drops if that column is scrambled, so longer means the model relies on it more.</p>
      {!plots.data ? <Loading /> : plots.data.importance ? <Card><Plot figure={plots.data.importance} /></Card> : <Empty>No importance data for this model.</Empty>}
      <div className="section"><h2>Which way does each column push?</h2>
        <p className="muted small">This breaks each prediction into the contribution of every column. It takes a few seconds.</p>
        {!d && <Button variant="primary" disabled={state.loading} onClick={run}>{state.loading ? 'Working it out…' : 'Show detailed explanation'}</Button>}
        {d && !d.available && <Notice kind="warn">{d.error}</Notice>}
        {d?.available && <div className="col"><Card><Plot figure={d.bar} /></Card><Card><Plot figure={d.beeswarm} /><p className="small muted">Red dots are high values of that column, blue are low. Dots to the right pushed the prediction up.</p></Card></div>}
      </div>
    </>
  )
}

function Playground({ id }) {
  const sch = useAsync(() => api.get(`/api/models/${id}/schema`), [id])
  const [vals, setVals] = useState({})
  const [out, setOut] = useState(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState(null)
  const reset = () => sch.data && setVals(Object.fromEntries(sch.data.schema.map((s) => [s.name, s.default ?? ''])))
  useEffect(() => { reset(); setOut(null) }, [sch.data])
  if (!sch.data) return <Loading />
  async function go() { setBusy(true); setErr(null); try { setOut(await api.post(`/api/models/${id}/predict`, { values: vals })) } catch (e) { setErr(e) } finally { setBusy(false) } }
  const set = (k, v) => setVals((x) => ({ ...x, [k]: v }))
  const first = sch.data.schema.slice(0, 6), rest = sch.data.schema.slice(6)
  const field = (s) => <Field key={s.name} label={s.name} hint={s.kind === 'numeric' ? `${fmt(s.min, 3)} to ${fmt(s.max, 3)}` : ''}>
    {s.kind === 'categorical' ? <select value={vals[s.name] ?? ''} onChange={(e) => set(s.name, e.target.value)}><option value="">(unknown)</option>{s.choices.map((c) => <option key={c}>{c}</option>)}</select>
      : s.kind === 'date' ? <input type="date" value={vals[s.name] ?? ''} onChange={(e) => set(s.name, e.target.value)} />
        : <input type="number" step={s.integer ? 1 : 'any'} value={vals[s.name] ?? ''} onChange={(e) => set(s.name, e.target.value)} />}</Field>
  return (
    <>
      <p className="muted">Fields start at typical values. Change the ones you care about and press Predict.</p>
      <div className="grid g2">{first.map(field)}</div>
      {rest.length > 0 && <div className="mt-s"><Disclose title={`${rest.length} more inputs`}><div className="grid g2 mt-s">{rest.map(field)}</div></Disclose></div>}
      <div className="row mt"><Button variant="primary" className="lg" disabled={busy} onClick={go}>{busy ? 'Predicting…' : 'Predict'}</Button><Button onClick={() => { reset(); setOut(null) }}>Reset</Button></div>
      <ErrorNote error={err} />
      {out && <div className="section"><div className="hero accent">
        <div className="small muted">{out.task === 'classification' ? `Predicted ${sch.data.target}` : out.task === 'regression' ? `Predicted ${sch.data.target}` : 'Assigned to'}</div>
        <div className="big-num">{typeof out.prediction === 'number' ? fmt(out.prediction, 4) : out.prediction}</div>
        {out.confidence !== undefined && <div className="small muted">Confidence {pct(out.confidence)}</div>}
        {out.probabilities && out.probabilities.length > 1 && <div className="mt">{out.probabilities.map((p) => <div key={p.class} className="row small" style={{ margin: '4px 0' }}><span style={{ width: 110 }} className="nowrap">{p.class}</span><div className="grow bar"><i style={{ width: `${p.probability * 100}%` }} /></div><span style={{ width: 50 }} className="right">{pct(p.probability)}</span></div>)}</div>}
      </div>
        {out.effects && <div className="mt"><Disclose title="What moved this prediction" open><p className="small muted mt-s">{out.effects_note}</p>
          <Table dense rows={out.effects} columns={[{ key: 'feature', label: 'Input' }, { key: 'effect', label: 'Effect', num: true, render: (r) => <span style={{ color: r.effect >= 0 ? 'var(--ok)' : 'var(--bad)' }}>{r.effect >= 0 ? '+' : ''}{fmt(r.effect, 4)}</span> }]} /></Disclose></div>}</div>}
    </>
  )
}

const CHECKS = { threshold: ['Decision cut-off', 'Where should the line between “yes” and “no” sit?'], calibration: ['Probabilities', 'Can you trust the percentages it gives?'], lift: ['Lift and gains', 'How much better than guessing?'], pdp: ['Column effects', 'What happens when one column changes?'] }

function Checks({ id, model }) {
  const classes = model.metrics?.classes || []
  const binary = model.task === 'classification' && classes.length === 2
  const kinds = model.task === 'classification' ? (binary ? ['threshold', 'calibration', 'lift', 'pdp'] : ['calibration', 'pdp']) : ['pdp']
  const [kind, setKind] = useState(kinds[0])
  const [state, setState] = useState({})
  async function load(k) {
    setKind(k)
    if (state[k]) return
    setState((s) => ({ ...s, [k]: { loading: true } }))
    try {
      const data = await api.get(`/api/models/${id}/checks/${k}`)
      setState((s) => ({ ...s, [k]: { data } }))
    } catch (e) { setState((s) => ({ ...s, [k]: { error: e } })) }
  }
  useEffect(() => { load(kinds[0]) }, [id])
  const cur = state[kind]
  return (
    <>
      <p className="muted">Checks that go beyond the headline score. They use the same held-back rows the model was scored on.</p>
      <div className="grid g4 mb">{kinds.map((k) => <button key={k} className={`choice ${kind === k ? 'on' : ''}`} onClick={() => load(k)}><span className="t">{CHECKS[k][0]}</span><span className="d">{CHECKS[k][1]}</span></button>)}</div>
      {!cur || cur.loading ? <Loading label="Working it out" /> : cur.error ? <Notice kind="warn">{cur.error.message}</Notice> : <ResultView r={{ ...cur.data, conclusion: cur.data.summary, summary: undefined, significant: undefined, details: [], figures: cur.data.figures, tables: cur.data.tables?.slice(0, 1) }} />}
    </>
  )
}

function ScoreNew({ id, model }) {
  const sch = useAsync(() => api.get(`/api/models/${id}/schema`), [id])
  const input = useRef(null)
  const [file, setFile] = useState(null)
  const [prev, setPrev] = useState(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState(null)
  const [over, setOver] = useState(false)
  async function pick(f) {
    if (!f) return
    setFile(f); setErr(null); setPrev(null); setBusy(true)
    try { const fd = new FormData(); fd.append('file', f); setPrev(await api.postForm(`/api/models/${id}/predict-batch`, fd, { preview: 'true' })) } catch (e) { setErr(e) } finally { setBusy(false) }
  }
  async function save() {
    setBusy(true)
    try {
      const fd = new FormData(); fd.append('file', file)
      const res = await api.postForm(`/api/models/${id}/predict-batch`, fd)
      const url = URL.createObjectURL(await res.blob()); const a = document.createElement('a'); a.href = url; a.download = `scored_${file.name.replace(/\.[^.]+$/, '')}.csv`; document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(url), 2000)
    } catch (e) { setErr(e) } finally { setBusy(false) }
  }
  return (
    <>
      <p className="muted">Have a new file with the same kind of columns? Upload it and the model adds a prediction to every row. The file you get back is a CSV you can open in Excel.</p>
      <div className={`dropzone ${over ? 'over' : ''}`} style={{ padding: '30px 16px' }} onClick={() => input.current?.click()} onDragOver={(e) => { e.preventDefault(); setOver(true) }} onDragLeave={() => setOver(false)} onDrop={(e) => { e.preventDefault(); setOver(false); pick(e.dataTransfer.files?.[0]) }}>
        <div className="up"><Icon name="upload" size={22} /></div>
        <strong>{file ? file.name : 'Drop the new file here, or click to choose'}</strong><div className="small muted mt-s">CSV or Excel</div>
        <input ref={input} type="file" accept=".csv,.tsv,.txt,.xlsx" hidden onChange={(e) => { pick(e.target.files?.[0]); e.target.value = '' }} />
      </div>
      {sch.data && <div className="mt-s"><Disclose title="Columns the file needs" sub={`${sch.data.schema.length} columns`}><p className="small mt-s">{sch.data.schema.map((s) => s.name).join(', ')}</p><p className="small muted">Missing columns are treated as empty, which can lower accuracy.</p></Disclose></div>}
      <div className="mt"><ErrorNote error={err} /></div>
      {busy && !prev && <Loading label="Scoring" />}
      {prev && <div className="section">
        {prev.warnings.map((w, i) => <div key={i} className="mb"><Notice kind="warn">{w}</Notice></div>)}
        <div className="row between mb"><h3>First rows of {prev.total.toLocaleString()} scored</h3><Button variant="primary" disabled={busy} onClick={save}><Icon name="download" size={14} /> Download all scored rows</Button></div>
        <div className="card"><DataTable columns={prev.columns} rows={prev.rows} dtypes={{}} /></div></div>}
    </>
  )
}

function Export({ id, model, onDeleted }) {
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState(null)
  async function rerun() { setBusy(true); try { const j = await api.post(`/api/models/${id}/rerun`); setMsg(`Started a reproduction run. When it finishes, its scores appear in Experiment history and should match.`) } catch (e) { setMsg(e.message) } finally { setBusy(false) } }
  async function remove() { if (window.confirm(`Delete ${model.name}? This cannot be undone.`)) { await api.del(`/api/models/${id}`); onDeleted() } }
  return (
    <div className="col">
      <Card title="Download the trained pipeline"><p className="small muted">Includes preprocessing, the model and its input schema, so it works on raw data.</p>
        <div className="row"><DownloadButton variant="primary" size="" path={`/api/models/${id}/download?format=joblib`}>Download .joblib</DownloadButton><DownloadButton size="" path={`/api/models/${id}/download?format=pkl`}>Download .pkl</DownloadButton></div>
        <p className="small muted mt-s">A usage example is included in the PDF report.</p></Card>
      <Card title="Check that it reproduces"><p className="small muted">Retrains with exactly the same data and settings. The scores should match.</p>
        <Button disabled={busy} onClick={rerun}>{busy ? 'Starting…' : 'Re-run with the same settings'}</Button>{msg && <p className="small mt-s">{msg}</p>}</Card>
      <Disclose title="Remove this model"><p className="small muted mt-s">Deletes the saved model from this dataset. Your data is not affected.</p><Button variant="danger" size="sm" onClick={remove}>Delete model</Button></Disclose>
    </div>
  )
}

export default function ModelPage() {
  const { id, revision } = useWorkspace()
  const { modelId, tab = 'summary' } = useParams()
  const nav = useNavigate()
  const model = useAsync(() => api.get(`/api/models/${modelId}`), [modelId, revision])
  if (model.error) return <ErrorNote error={model.error} />
  if (!model.data) return <Loading />
  const m = model.data
  return (
    <Page title={m.name} lead={`${m.task === 'clustering' ? 'Groups found in the data' : `${m.task} model for ${m.config.target}`}`}>
      <p className="mb"><Link to={`/d/${id}/results`} className="small"><Icon name="back" size={12} /> All results</Link> {m.is_best && <Badge kind="ok">best model</Badge>} {fitBadge(m.metrics.diagnosis?.status)}</p>
      <div className="tabs">{TABS.filter(([k]) => !(['explain', 'checks'].includes(k) && m.task === 'clustering')).map(([k, l]) => <button key={k} className={tab === k ? 'on' : ''} onClick={() => nav(`/d/${id}/results/${modelId}/${k}`)}>{l}</button>)}</div>
      {tab === 'summary' && <Summary model={m} />}
      {tab === 'charts' && <Charts id={modelId} model={m} />}
      {tab === 'explain' && <Explain id={modelId} model={m} />}
      {tab === 'checks' && <Checks id={modelId} model={m} />}
      {tab === 'predict' && <Playground id={modelId} />}
      {tab === 'score' && <ScoreNew id={modelId} model={m} />}
      {tab === 'export' && <Export id={modelId} model={m} onDeleted={() => { nav(`/d/${id}/results`) }} />}
    </Page>
  )
}
