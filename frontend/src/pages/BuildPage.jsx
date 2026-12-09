import { useEffect, useMemo, useRef, useState } from 'react'
import { Link, useNavigate, useSearchParams } from 'react-router-dom'
import { api, stream, fmt, ago } from '../api'
import { useAsync } from '../hooks'
import { useWorkspace } from '../components/Workspace'
import Plot from '../components/Plot'
import { Badge, Button, Disclose, ErrorNote, Field, Icon, Loading, Notice, Page, Spinner, Table } from '../components/ui'

const BAD_KIND = new Set(['identifier', 'constant', 'text'])
const TASKS = [
  { key: 'classification', t: 'Predict a category', d: 'For example: will this customer churn? Which species is this?' },
  { key: 'regression', t: 'Predict a number', d: 'For example: what will the price be? How many units will sell?' },
  { key: 'clustering', t: 'Find natural groups', d: 'No target needed. Discover which rows are similar to each other.' },
]
const STEP_NAMES = ['Goal', 'Inputs', 'Model', 'Review']

// ------------------------------------------------------------------------------------------------ live run view
function liveFigure(m) {
  if (!m || !m.epoch.length) return null
  const traces = [{ x: m.epoch, y: m.train, name: 'Training loss', mode: 'lines', line: { color: '#F0541E' } }]
  if (m.val.some((v) => v !== null)) traces.push({ x: m.epoch, y: m.val, name: 'Validation loss', mode: 'lines', line: { color: '#3F8FB5' } })
  const layout = { height: 260, margin: { l: 50, r: 50, t: 10, b: 40 }, legend: { orientation: 'h', y: -0.25 }, xaxis: { title: m.isSweep ? 'Number of groups' : 'Training step', gridcolor: '#E6E8EC' }, yaxis: { title: 'Loss', gridcolor: '#E6E8EC' }, font: { size: 12 } }
  if (m.score.some((v) => v !== null)) { traces.push({ x: m.epoch, y: m.score, name: `Validation ${m.scoreName}`, mode: 'lines', line: { color: '#8A5CC2', dash: 'dot' }, yaxis: 'y2' }); layout.yaxis2 = { overlaying: 'y', side: 'right', title: m.scoreName, showgrid: false } }
  return { data: traces, layout }
}

function RunView({ jobId, onBack }) {
  const { id } = useWorkspace()
  const [job, setJob] = useState(null)
  const [events, setEvents] = useState([])
  const [model, setModel] = useState(null)

  useEffect(() => {
    setEvents([]); setJob(null)
    let alive = true, close = () => {}, timer
    const refresh = () => api.get(`/api/jobs/${jobId}`).then((j) => { if (alive) setJob(j); return j }).catch(() => null)
    refresh().then(async (j) => {
      if (!alive || !j) return
      if (['completed', 'failed', 'cancelled'].includes(j.status)) {       // finished earlier: load its history over REST
        const h = await api.get(`/api/jobs/${jobId}/events`); if (alive) setEvents(h.events)
        return
      }
      timer = setInterval(refresh, 1500)
      close = stream(`/api/jobs/${jobId}/stream`, {}, (ev) => alive && setEvents((l) => [...l.slice(-1999), ev]), refresh)
    })
    return () => { alive = false; clearInterval(timer); close() }
  }, [jobId])

  const { metrics, trials, log, latest, done } = useMemo(() => {
    const metrics = {}, trials = [], log = [], done = []; let latest = null
    events.forEach((e) => {
      if (e.kind === 'metric') { const d = e.data; const m = (metrics[d.model] ||= { epoch: [], train: [], val: [], score: [], scoreName: d.score_name, isSweep: d.score_name === 'silhouette' }); m.epoch.push(d.epoch); m.train.push(d.train_loss); m.val.push(d.val_loss); m.score.push(d.val_score); latest = d.model }
      else if (e.kind === 'trial') trials.push(e.data)
      else if (e.kind === 'result' && e.data.model_id) done.push(e)
      else if (['log', 'result', 'decision', 'error'].includes(e.kind)) log.push(e)
    })
    return { metrics, trials, log, latest, done }
  }, [events])

  const shown = model && metrics[model] ? model : latest
  const fig = shown ? liveFigure(metrics[shown]) : null
  const running = job && ['queued', 'running'].includes(job.status)
  const cfg = job?.config
  return (
    <Page title={running ? 'Training your models' : job?.status === 'completed' ? 'Training finished' : job?.status === 'failed' ? 'Training failed' : job?.status === 'cancelled' ? 'Training cancelled' : 'Training'}
      lead={cfg ? `${cfg.task === 'clustering' ? 'Finding groups' : `Predicting ${cfg.target}`} with ${cfg.algorithm === 'auto' ? 'several algorithms compared automatically' : cfg.algorithm.replace(/_/g, ' ')}. You can leave this page; training continues in the background.` : ''}>
      {!job ? <Loading /> : <>
        <div className="hero">
          <div className="row between small"><span>{running && <Spinner />} <span style={{ marginLeft: running ? 8 : 0 }}>{job.message}</span></span><strong>{Math.round(job.progress || 0)}%</strong></div>
          <div className="progress mt-s"><i style={{ width: `${job.progress || 0}%` }} /></div>
          {running && <div className="row mt"><Button variant="danger" size="sm" onClick={() => api.post(`/api/jobs/${jobId}/cancel`)}>Cancel training</Button></div>}
        </div>
        {job.status === 'failed' && <div className="mt"><ErrorNote error={job.error} /></div>}
        {done.length > 0 && <div className="section"><h2 style={{ marginBottom: 8 }}>Finished so far</h2>
          <div className="card">{done.map((e) => <div key={e.id} className="row between small" style={{ padding: '8px 16px', borderBottom: '1px solid #f0f2f5' }}><span><Icon name="check" size={13} /> {e.message.split(':')[0]}</span><span className="muted">{e.message.split(':').slice(1).join(':').trim()}</span></div>)}</div></div>}
        {fig && <div className="section"><div className="row between"><h2>What the model is learning</h2>
          {Object.keys(metrics).length > 1 && <select style={{ width: 'auto' }} value={shown || ''} onChange={(e) => setModel(e.target.value)}>{Object.keys(metrics).map((m) => <option key={m}>{m}</option>)}</select>}</div>
          <p className="small muted">Falling lines mean it is improving. If the orange line starts rising while the blue one falls, the model is starting to memorise.</p>
          <div className="card"><Plot figure={fig} /></div></div>}
        {trials.length > 0 && <div className="section"><Disclose title="Fine-tuning progress" sub={`${trials.length} settings tried so far`}><Table dense rows={trials.slice(-8).reverse()} rowKey={(r) => `${r.model}${r.number}`} columns={[
          { key: 'n', label: 'Trial', render: (r) => `${r.number}/${r.of}` }, { key: 'v', label: 'Score', num: true, render: (r) => fmt(r.value, 4) }, { key: 'b', label: 'Best so far', num: true, render: (r) => fmt(r.best, 4) }]} /></Disclose></div>}
      </>}
      <div className="foot">
        <Button onClick={onBack}><Icon name="back" size={14} /> {job?.status === 'completed' ? 'Train another' : 'Back to setup'}</Button>
        {job?.status === 'completed' && <Link className="btn primary lg" to={`/d/${id}/results`}>See the results <Icon name="arrow" size={14} /></Link>}
      </div>
    </Page>
  )
}

// ------------------------------------------------------------------------------------------------ wizard pieces
function Select2({ value, onChange }) {
  return (
    <Field label="Reduce dimensions first" hint="PCA inside the model, fitted on training rows only">
      <select value={value} onChange={(e) => onChange(e.target.value)}><option value="">No, use the columns as they are</option><option value="0.99">Yes, keep 99% of the information</option><option value="0.95">Yes, keep 95% of the information</option><option value="0.9">Yes, keep 90% of the information</option></select></Field>
  )
}

function ParamField({ spec, value, onChange }) {
  const v = value ?? spec.default
  return (
    <Field label={spec.label} hint={spec.help || (spec.min !== null && spec.max !== null && spec.type !== 'choice' ? `${spec.min} to ${spec.max}` : '')}>
      {spec.type === 'choice' ? <select value={v} onChange={(e) => onChange(e.target.value)}>{spec.choices.map((c) => <option key={c}>{c}</option>)}</select>
        : spec.type === 'text' ? <input type="text" value={v} onChange={(e) => onChange(e.target.value)} />
          : <input type="number" value={v} min={spec.min ?? undefined} max={spec.max ?? undefined} step={spec.type === 'int' ? 1 : 'any'} onChange={(e) => onChange(e.target.value === '' ? '' : Number(e.target.value))} />}
    </Field>
  )
}

export default function BuildPage() {
  const { id, version, revision, agents } = useWorkspace()
  const nav = useNavigate()
  const [qs] = useSearchParams()
  const profile = useAsync(() => api.get(`/api/datasets/${id}/profile`, { version }), [id, version])
  const jobs = useAsync(() => api.get(`/api/datasets/${id}/training/jobs`), [id, revision])
  const [step, setStep] = useState(1)
  const [task, setTask] = useState('classification')
  const [target, setTarget] = useState('')
  const [features, setFeatures] = useState(new Set())
  const [filter, setFilter] = useState('')
  const [mode, setMode] = useState('auto')
  const [algorithm, setAlgorithm] = useState('auto')
  const [params, setParams] = useState({})
  const [cfg, setCfg] = useState({ test_size: 0.2, cv_folds: 5, scaling: 'auto', imbalance: 'none', seed: 42, live_curves: true })
  const [tuning, setTuning] = useState({ enabled: false, n_trials: 20, timeout: 120 })
  const [imbTouched, setImbTouched] = useState(false)
  const [reduce, setReduce] = useState('')
  const [activeJob, setActiveJob] = useState(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState(null)
  const init = useRef(null)
  const attached = useRef(false)

  const cols = profile.data?.profile.column_profiles || []
  const cands = profile.data?.profile.target_candidates || []
  const algos = useAsync(() => api.get('/api/training/algorithms', { task }), [task])
  const algo = algos.data?.find((a) => a.key === algorithm)
  const taskFor = (name) => { const c = cols.find((x) => x.name === name); return c && (['categorical', 'boolean'].includes(c.kind) || c.unique <= 10) ? 'classification' : 'regression' }
  const usable = (t) => cols.filter((c) => c.name !== t && !BAD_KIND.has(c.kind)).map((c) => c.name)

  useEffect(() => {                                    // defaults: only a target the person already chose elsewhere (URL); otherwise they pick the column themselves
    const p = profile.data?.profile
    if (!p || init.current === version) return
    init.current = version
    const t = p.column_profiles.some((c) => c.name === qs.get('target')) ? qs.get('target') : ''
    setTarget(t)
    setTask(qs.get('task') || (t ? taskFor(t) : 'classification'))
    const urlFeats = (qs.get('features') || '').split(',').filter((f) => p.column_profiles.some((c) => c.name === f) && f !== t)
    setFeatures(new Set(urlFeats.length ? urlFeats : usable(t)))
    if (qs.get('reduce')) setReduce(qs.get('reduce'))
  }, [profile.data, version])
  useEffect(() => { setAlgorithm('auto'); setParams({}); setMode('auto') }, [task])
  useEffect(() => {                                    // come back to a run that is still going
    if (attached.current || !jobs.data) return
    const running = jobs.data.find((j) => ['queued', 'running'].includes(j.status))
    if (running) { setActiveJob(running.id); attached.current = true }
  }, [jobs.data])

  const sup = task !== 'clustering'
  const featList = [...features].filter((f) => f !== target)
  const advice = useAsync(() => (sup && !target) ? Promise.resolve(null) : api.get(`/api/datasets/${id}/training/advice`, { task, target: sup ? target : '', features: featList.join(','), version }), [id, version, task, target, featList.length])
  useEffect(() => { if (advice.data?.imbalanced && !imbTouched && task === 'classification') setCfg((c) => ({ ...c, imbalance: 'class_weight' })) }, [advice.data?.imbalanced])
  const leaks = advice.data?.leakage || []

  function pickTarget(t) { setTarget(t); setFeatures(new Set(usable(t))); if (t) setTask(cands.find((x) => x.column === t)?.task || taskFor(t)) }
  async function start(body) {
    setBusy(true); setErr(null)
    try { const j = await api.post(`/api/datasets/${id}/training/jobs`, body); setActiveJob(j.id); jobs.reload() } catch (e) { setErr(e) } finally { setBusy(false) }
  }
  const fullBody = () => ({ version, task, target: sup ? target : null, features: featList, algorithm, params: algorithm === 'auto' ? {} : params, ...cfg, tuning, ...(reduce && sup ? { reduction: { method: 'pca', variance: Number(reduce) } } : {}) })
  function quickStart() {
    if (sup && !target) return
    start({ version, task, target: sup ? target : null, features: usable(sup ? target : ''), algorithm: 'auto', test_size: 0.2, cv_folds: 5, scaling: 'auto', seed: 42, live_curves: true,
      imbalance: task === 'classification' && advice.data?.imbalanced ? 'class_weight' : 'none', tuning: { enabled: false } })
  }

  if (activeJob) return <RunView jobId={activeJob} onBack={() => { setActiveJob(null); setStep(1); jobs.reload() }} />
  if (!profile.data) return <Loading />

  const canNext = step === 1 ? (!sup || !!target) : step === 2 ? featList.length > 0 : true
  const taskName = TASKS.find((t) => t.key === task).t.toLowerCase()
  const shownCols = cols.filter((c) => c.name.toLowerCase().includes(filter.toLowerCase()))
  const Wiz = <div className="wiz">{STEP_NAMES.map((n, i) => <i key={n} className={i < step ? 'on' : ''} />)}<span style={{ marginLeft: 6 }}>Step {step} of 4 · {STEP_NAMES[step - 1]}</span></div>

  return (
    <Page title="Build a model" lead={step === 1 ? 'Tell the agents what you want. Everything else has a good default, so you can also start in one click.' : undefined}>
      {Wiz}
      {step === 1 && <>
        <h2 style={{ marginBottom: 10 }}>What do you want to do?</h2>
        <div className="grid g3">{TASKS.map((t) => <button key={t.key} className={`choice ${task === t.key ? 'on' : ''}`} onClick={() => setTask(t.key)}><span className="t">{t.t}</span><span className="d">{t.d}</span></button>)}</div>
        {sup && <div className="section"><h2 style={{ marginBottom: 6 }}>{task === 'classification' ? 'Which category?' : 'Which number?'}</h2>
          <p className="muted small">The column you want the model to predict.</p>
          <select aria-label="Column to predict" style={{ maxWidth: 360 }} value={target} onChange={(e) => pickTarget(e.target.value)}><option value="">Choose a column</option>
            {cols.filter((c) => !BAD_KIND.has(c.kind)).map((c) => <option key={c.name} value={c.name}>{c.name}</option>)}</select></div>}
        <ErrorNote error={err} />
        {!jobs.loading && jobs.data?.length > 0 && <div className="section"><Disclose title="Previous runs" sub={`${jobs.data.length}`}><Table dense rows={jobs.data} rowKey={(r) => r.id} onRow={(r) => setActiveJob(r.id)} columns={[
          { key: 'a', label: 'Run', render: (r) => <span>{r.config.task} · {r.config.target || 'groups'} · {r.config.algorithm}</span> },
          { key: 's', label: 'Status', render: (r) => <Badge kind={{ completed: 'ok', failed: 'bad', running: 'info', cancelled: 'warn' }[r.status]}>{r.status}</Badge> }, { key: 'w', label: 'When', render: (r) => <span className="muted">{ago(r.created_at)}</span> }]} />
          <p className="small muted mt-s">Click a run to see its progress and curves.</p></Disclose></div>}
        <div className="foot">
          <Button disabled={busy || (!target && sup)} onClick={quickStart} title={sup && !target ? 'Choose the column to predict first' : 'Uses your choice with the recommended settings'}>{busy ? 'Starting…' : 'Quick start: recommended settings'}</Button>
          <Button variant="primary" className="lg" disabled={!canNext} onClick={() => setStep(2)}>Continue <Icon name="arrow" size={14} /></Button>
        </div>
      </>}

      {step === 2 && <>
        <h2>Which columns should it learn from?</h2>
        <p className="muted">{featList.length} columns selected{sup ? ` to predict ${target}` : ''}. Columns that cannot help, like IDs, are left out for you.</p>
        {leaks.length > 0 && <div className="mb"><Notice kind={leaks.some((l) => l.severity === 'high') ? 'bad' : 'warn'} title="Possible data leakage.">
          These columns may secretly contain the answer, which would make results look better than they really are:
          <ul className="plain">{leaks.map((l) => <li key={l.column}><strong>{l.column}</strong>: {l.reason}</li>)}</ul>
          <Button size="sm" variant="primary" onClick={() => setFeatures((f) => { const n = new Set(f); leaks.forEach((l) => n.delete(l.column)); return n })}>Remove these columns</Button></Notice></div>}
        {advice.data?.excluded?.length > 0 && <p className="small muted">Skipped automatically: {advice.data.excluded.map((e) => `${e.column} (${e.reason})`).join('; ')}.</p>}
        {advice.data?.imbalanced && <div className="mb"><Notice kind="info" title="Uneven classes.">One class is much rarer than the others. On the next step we turn on class weights so the model does not ignore it.</Notice></div>}
        <Disclose title="Choose columns manually" sub="optional">
          <div className="row between mt-s"><input type="search" aria-label="Filter columns" style={{ maxWidth: 220 }} placeholder="Filter columns" value={filter} onChange={(e) => setFilter(e.target.value)} />
            <span className="row small"><button className="btn link" onClick={() => setFeatures(new Set(usable(target)))}>Recommended</button><button className="btn link" onClick={() => setFeatures(new Set(cols.filter((c) => c.name !== target).map((c) => c.name)))}>All</button><button className="btn link" onClick={() => setFeatures(new Set())}>None</button></span></div>
          <div className="scroll-list mt-s">{shownCols.map((c) => <label key={c.name} style={c.name === target ? { opacity: .4 } : null}><input type="checkbox" disabled={c.name === target} checked={features.has(c.name) && c.name !== target} onChange={() => setFeatures((f) => { const n = new Set(f); n.has(c.name) ? n.delete(c.name) : n.add(c.name); return n })} />
            <span className="grow">{c.name}</span><span className="muted small">{c.kind.replace(/_/g, ' ')}</span></label>)}</div>
        </Disclose>
        <div className="foot"><Button onClick={() => setStep(1)}><Icon name="back" size={14} /> Back</Button><Button variant="primary" className="lg" disabled={!canNext} onClick={() => setStep(3)}>Continue <Icon name="arrow" size={14} /></Button></div>
      </>}

      {step === 3 && <>
        <h2 style={{ marginBottom: 10 }}>How should it be built?</h2>
        <div className="grid g2">
          <button className={`choice ${mode === 'auto' ? 'on' : ''}`} onClick={() => { setMode('auto'); setAlgorithm('auto'); setParams({}) }}><span className="t">Let the agents decide <Badge kind="ok">recommended</Badge></span><span className="d">Tries several algorithms, scores them the same fair way and ranks them. Best for most people.</span></button>
          <button className={`choice ${mode === 'manual' ? 'on' : ''}`} onClick={() => { setMode('manual'); if (algorithm === 'auto') setAlgorithm(advice.data?.recommendations?.[0]?.algorithm || algos.data?.[0]?.key || 'auto') }}><span className="t">I will choose the algorithm</span><span className="d">Pick one algorithm and, if you like, adjust its settings.</span></button>
        </div>
        {mode === 'manual' && <div className="section">
          {advice.data?.note && <p className="small muted">{advice.data.note}</p>}
          <Field label="Algorithm"><select value={algorithm} onChange={(e) => { setAlgorithm(e.target.value); setParams({}) }}>{algos.data?.map((a) => <option key={a.key} value={a.key}>{a.label}{advice.data?.recommendations?.some((r) => r.algorithm === a.key) ? '  (recommended)' : ''}</option>)}</select></Field>
          {algo && <p className="small muted mt-s">{algo.desc}</p>}
          {advice.data?.recommendations?.length > 0 && <div className="row wrap mt-s">{advice.data.recommendations.map((r) => <button key={r.algorithm} className="chip" title={r.reason} onClick={() => { setAlgorithm(r.algorithm); setParams({}) }}>{algos.data?.find((a) => a.key === r.algorithm)?.label || r.algorithm}</button>)}</div>}
          {algo?.params.length > 0 && <div className="mt"><Disclose title="Algorithm settings" sub="optional"><div className="grid g2 mt-s">{algo.params.map((s) => <ParamField key={s.name} spec={s} value={params[s.name]} onChange={(v) => setParams({ ...params, [s.name]: v })} />)}</div></Disclose></div>}
        </div>}
        <div className="section"><Disclose title="Advanced settings" sub="data split, validation, scaling, tuning">
          <div className="grid g2 mt-s">
            {sup && <Field label={`Hold back ${Math.round(cfg.test_size * 100)}% of rows for testing`}><input type="range" min="0.1" max="0.4" step="0.05" value={cfg.test_size} onChange={(e) => setCfg({ ...cfg, test_size: Number(e.target.value) })} /></Field>}
            {sup && <Field label="Cross-validation" hint="repeat the test on different splits"><select value={cfg.cv_folds} onChange={(e) => setCfg({ ...cfg, cv_folds: Number(e.target.value) })}>{[[0, 'Off'], [3, '3 folds'], [5, '5 folds'], [10, '10 folds']].map(([v, l]) => <option key={v} value={v}>{l}</option>)}</select></Field>}
            <Field label="Scale numbers"><select value={cfg.scaling} onChange={(e) => setCfg({ ...cfg, scaling: e.target.value })}>{[['auto', 'Automatic'], ['standard', 'Standardise'], ['minmax', 'Min–max'], ['robust', 'Robust'], ['none', 'None']].map(([v, l]) => <option key={v} value={v}>{l}</option>)}</select></Field>
            {task === 'classification' && <Field label="Uneven classes"><select value={cfg.imbalance} onChange={(e) => { setImbTouched(true); setCfg({ ...cfg, imbalance: e.target.value }) }}>{[['none', 'Ignore'], ['class_weight', 'Class weights'], ['oversample', 'Repeat rare examples'], ['smote', 'Create synthetic rare examples']].map(([v, l]) => <option key={v} value={v}>{l}</option>)}</select></Field>}
            <Field label="Random seed" hint="same seed, same result"><input type="number" value={cfg.seed} onChange={(e) => setCfg({ ...cfg, seed: Number(e.target.value) })} /></Field>
          </div>
          <label className="check mt"><input type="checkbox" checked={cfg.live_curves} onChange={(e) => setCfg({ ...cfg, live_curves: e.target.checked })} /><span>Show live learning curves (sets aside 15% of training rows to validate)</span></label>
          {sup && <div className="mt"><Select2 value={reduce} onChange={setReduce} /></div>}
          {sup && <><label className="check mt"><input type="checkbox" checked={tuning.enabled} onChange={(e) => setTuning({ ...tuning, enabled: e.target.checked })} /><span>Fine-tune the settings automatically. Slower, often a little better.</span></label>
            {tuning.enabled && <div className="grid g2 mt"><Field label="Number of trials"><input type="number" min="3" max="200" value={tuning.n_trials} onChange={(e) => setTuning({ ...tuning, n_trials: Number(e.target.value) })} /></Field>
              <Field label="Time limit (seconds)"><input type="number" min="10" max="1800" value={tuning.timeout} onChange={(e) => setTuning({ ...tuning, timeout: Number(e.target.value) })} /></Field></div>}</>}
        </Disclose></div>
        <div className="foot"><Button onClick={() => setStep(2)}><Icon name="back" size={14} /> Back</Button><Button variant="primary" className="lg" onClick={() => setStep(4)}>Review <Icon name="arrow" size={14} /></Button></div>
      </>}

      {step === 4 && <>
        <div className="hero accent">
          <h2>Ready to train</h2>
          <p style={{ fontSize: 15 }}>{sup ? <>Predict <strong>{target}</strong> ({taskName.replace('predict ', '')}) from <strong>{featList.length}</strong> columns</> : <>Find natural groups using <strong>{featList.length}</strong> columns</>},
            {' '}using <strong>{algorithm === 'auto' ? 'several algorithms compared automatically' : algo?.label}</strong>
            {sup && cfg.cv_folds > 0 ? `, checked with ${cfg.cv_folds}-fold cross-validation` : ''}{reduce && sup ? `, reducing the columns with PCA (keeping ${Math.round(Number(reduce) * 100)}% of the information)` : ''}{tuning.enabled ? ', with automatic fine-tuning' : ''}.</p>
          <p className="small muted">Training runs in the background. You will see live progress, and the agents will compare the models when it finishes.</p>
          <ErrorNote error={err} />
          <Button variant="primary" className="lg mt-s" disabled={busy} onClick={() => start(fullBody())}>{busy ? 'Starting…' : 'Start training'}</Button>
        </div>
        <div className="foot"><Button onClick={() => setStep(3)}><Icon name="back" size={14} /> Back</Button><span /></div>
      </>}
    </Page>
  )
}
