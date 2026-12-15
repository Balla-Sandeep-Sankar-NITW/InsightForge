import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react'
import { Link, Outlet, useLocation, useNavigate, useParams } from 'react-router-dom'
import { api, download, invalidate, stream } from '../api'
import { STEPS, nextAction, stepStatuses } from '../lib/guide'
import AgentPanel from './AgentPanel'
import AskPanel from './AskPanel'
import { AppBar, useCommands } from './Chrome'
import { Drawer, ErrorNote, Icon, Loading } from './ui'

const Ctx = createContext(null)
export const useWorkspace = () => useContext(Ctx)

const ASK_HINTS = {
  data: ['How many rows are there?', 'Show a histogram of the target'], understand: ['Which columns need the most attention?', 'How many rows are there?'],
  clean: ['Why are you dropping the ID column?', 'How many rows have missing values?'], explore: ['Show a correlation heatmap', 'Average of each numeric column by category'],
  analyze: ['Which test should I use to compare two groups?', 'What does PCA tell me?'], build: ['Which algorithm should I start with?', 'What does cross-validation do?'],
  results: ['Why might my best model be over-fitting?', 'Which features matter most and why?'], share: ['What should I do to improve the model?', 'Summarise the findings'],
}
const TOASTS = [
  (e) => e.agent === 'cleaning' && e.data.status === 'awaiting_approval' && { text: 'The cleaning plan is ready and needs your approval.', go: 'clean', label: 'Review', kind: '' },
  (e) => e.agent === 'ml_training' && e.data.status === 'completed' && { text: 'Training finished. Comparing the models now.', go: 'results', label: 'See results', kind: 'ok' },
  (e) => e.agent === 'ml_training' && e.data.status === 'failed' && { text: `Training failed: ${e.message}`, go: 'build', label: 'Open', kind: 'bad' },
  (e) => e.agent === 'report' && e.data.status === 'completed' && { text: 'Your report is ready.', go: 'share', label: 'Download', kind: 'ok' },
  (e) => e.data.status === 'failed' && e.agent !== 'ml_training' && { text: `${e.agent} stopped: ${e.message}`, go: 'agents', label: 'Details', kind: 'bad' },
]

export default function Workspace() {
  const { id } = useParams()
  const nav = useNavigate()
  const loc = useLocation()
  const [dataset, setDataset] = useState(null)
  const [error, setError] = useState(null)
  const [version, setVersion] = useState(null)
  const [versions, setVersions] = useState([])
  const [agents, setAgents] = useState([])
  const [events, setEvents] = useState([])
  const [revision, setRevision] = useState(0)
  const [state, setState] = useState({})
  const [counts, setCounts] = useState({ models: 0, reports: 0 })
  const [visited, setVisited] = useState({})
  const [drawer, setDrawer] = useState(null)
  const [toasts, setToasts] = useState([])
  const lastCurrent = useRef(null)
  const pathRef = useRef('')
  pathRef.current = loc.pathname

  const loadDataset = useCallback(async () => {
    try {
      const d = await api.get(`/api/datasets/${id}`)
      setDataset(d)
      api.get(`/api/datasets/${id}/versions`).then((list) => { setVersions(list); setVersion((v) => (v && !list.some((x) => x.id === v) ? null : v)) }).catch(() => {})  // a deleted version can no longer be the one being viewed
      if (lastCurrent.current && lastCurrent.current !== d.current_version) setVersion((v) => (v === null || v === lastCurrent.current ? null : v))
      lastCurrent.current = d.current_version
    } catch (e) { setError(e) }
  }, [id])
  const loadCounts = useCallback(() => {
    Promise.all([api.get(`/api/datasets/${id}/models`), api.get(`/api/datasets/${id}/reports`)])
      .then(([m, r]) => setCounts({ models: m.models.length, reports: r.length, best: m.models.find((x) => x.is_best) || m.models[0] })).catch(() => {})
  }, [id])
  const loadMonitor = useCallback(async () => {
    const m = await api.get(`/api/datasets/${id}/monitor`)
    setAgents(m.agents); setEvents(m.events); setState(m.state || {})
    return m
  }, [id])

  useEffect(() => {
    setDataset(null); setError(null); setVersion(null); setEvents([]); setAgents([]); setToasts([]); lastCurrent.current = null
    try { setVisited(JSON.parse(localStorage.getItem(`if_visited_${id}`) || '{}')) } catch { setVisited({}) }
    loadDataset(); loadCounts()
    let close = () => {}, dead = false, paused = false, last = 0
    const url = `/api/datasets/${id}/monitor/stream`
    const open = (after) => { close = stream(url, { after }, handler) }
    const handler = (ev) => {
        setEvents((l) => [...l.slice(-799), ev])
        if (ev.kind !== 'status') return
        setAgents((l) => l.map((a) => a.agent === ev.agent ? { ...a, status: ev.data.status, message: ev.message, updated_at: ev.ts } : a))
        const t = TOASTS.map((f) => f(ev)).find(Boolean)
        if (t && pathRef.current.split('/')[3] !== t.go) { const tid = Date.now() + Math.random(); setToasts((l) => [...l.slice(-2), { ...t, tid }]); setTimeout(() => setToasts((l) => l.filter((x) => x.tid !== tid)), 9000) }
        if (['completed', 'awaiting_approval', 'failed'].includes(ev.data.status)) {
          invalidate()  // an agent just changed what the server holds: drop cached reads before the pages ask again
          setRevision((r) => r + 1); loadDataset(); loadCounts()
          api.get(`/api/datasets/${id}/monitor`).then((mm) => setState(mm.state || {})).catch(() => {})
        }
    }
    loadMonitor().then((m) => { if (!dead) { last = m.last_event_id; open(last) } }).catch((e) => setError(e))
    // A hidden tab does not need live updates: close the stream (and the server's polling for it) and pick up where it left off on return.
    const onVis = () => {
      if (dead) return
      if (document.hidden && !paused) { paused = true; last = close.last ? close.last() : last; close() }
      else if (!document.hidden && paused) { paused = false; invalidate(); open(last); loadCounts(); loadDataset() }
    }
    document.addEventListener('visibilitychange', onVis)
    return () => { dead = true; close(); document.removeEventListener('visibilitychange', onVis) }
  }, [id, loadDataset, loadMonitor, loadCounts])

  const markVisited = useCallback((k) => setVisited((v) => {
    if (v[k]) return v
    const n = { ...v, [k]: true }
    try { localStorage.setItem(`if_visited_${id}`, JSON.stringify(n)) } catch { /* ignore */ }
    return n
  }), [id])

  const statuses = useMemo(() => stepStatuses({ agents, models: counts.models, reports: counts.reports, visited }), [agents, counts, visited])
  const next = useMemo(() => nextAction({ id, agents, models: counts.models, reports: counts.reports, visited }), [id, agents, counts, visited])
  const currentStep = loc.pathname.split('/')[3] || 'overview'
  useEffect(() => { if (dataset) document.title = `${dataset.name} · InsightForge` }, [dataset?.name])

  const value = useMemo(() => ({
    id, dataset, version: version || dataset?.current_version, versionKey: version, setVersion, versions, agents, events, revision, state,
    counts, visited, markVisited, statuses, next, reloadDataset: loadDataset, reloadCounts: loadCounts, bump: () => setRevision((r) => r + 1),
    openAsk: () => setDrawer('ask'), openAgents: () => setDrawer('agents'),
  }), [id, dataset, version, versions, agents, events, revision, state, counts, visited, markVisited, statuses, next, loadDataset, loadCounts])

  const KIND = { upload: 'upload', cleaning: 'cleaned', feature: 'new columns', edit: 'edited', combine: 'combined', reduce: 'reduced' }
  const running = agents.filter((a) => a.agent !== 'supervisor' && a.status === 'running').length
  const needs = agents.some((a) => a.status === 'awaiting_approval')
  const wide = /\/(analyze\/|explore|results\/)/.test(loc.pathname)
  useEffect(() => {  // each page gets its own tab title and starts at the top
    const step = STEPS.find((x) => x.key === currentStep)
    document.title = `${step ? step.label : 'Overview'} · ${dataset ? dataset.name : 'Dataset'} · InsightForge`
    window.scrollTo(0, 0)
  }, [currentStep, dataset?.name]) // eslint-disable-line react-hooks/exhaustive-deps
  const doneCount = STEPS.filter((s) => statuses[s.key] === 'done').length

  const tools = [['clean/features', 'Create new columns', 'features', 'Ideas for new columns that can help models, saved as a new data version.'], ['clean/wrangle', 'Edit, combine and reshape columns', 'merge join rename', 'Filter, sort, sample, group and summarise, or join another dataset.'], ['analyze/stats', 'Statistical tests', 'p value t-test anova chi', 'Is a difference real? Are two columns related?'],
    ['analyze/dimensions', 'PCA, t-SNE and UMAP', 'dimensionality reduction', 'Squeeze many columns into a picture you can look at.'], ['analyze/features', 'Feature selection', 'importance', 'Which columns are worth keeping? Several methods vote.'], ['analyze/timeseries', 'Time series', 'forecast trend seasonality', 'Trend, seasonality and a backtested forecast.'],
    ['analyze/anomalies', 'Anomaly detection', 'outliers', 'Find the rows that do not look like the rest, and see why.'], ['experiments', 'Experiment history', 'runs models compare', 'Every model you trained, side by side.'], ['agents', 'Agent activity log', 'monitor events', 'The full log of what the agents did.']]
  useCommands('workspace', dataset ? [
    { id: 'ov', group: 'This dataset', icon: 'menu', label: `Overview of ${dataset.name}`, desc: 'Where you are, what is next, and every tool in one place.', meta: [['Size', `${dataset.current.rows.toLocaleString()} rows, ${dataset.current.cols} columns`], ['Versions', String(versions.length || 1)]], run: () => nav(`/d/${id}`) },
    ...STEPS.map((s, i) => ({ id: `s-${s.key}`, group: 'Steps', tag: String(i + 1).padStart(2, '0'), label: s.label, desc: s.blurb, keywords: s.blurb, meta: [['Status', { done: 'Done', action: 'Needs you', busy: 'Working', todo: 'Not started', ready: 'Ready' }[statuses[s.key]] || 'Not started'], ['Step', `${i + 1} of ${STEPS.length}`]], run: () => nav(`/d/${id}/${s.key}`) })),
    ...tools.map(([to, label, kw, desc]) => ({ id: `t-${to}`, group: 'Tools', label, keywords: kw, desc, run: () => nav(`/d/${id}/${to}`) })),
    { id: 'ask', group: 'Actions', icon: 'command', label: 'Ask the agents a question', desc: 'Plain-English questions about the data, or a chart on request.', verb: 'Ask', run: () => setDrawer('ask') },
    { id: 'agents', group: 'Actions', icon: 'list', label: 'Show what the agents are doing', desc: 'Who is working right now, and every decision made so far.', verb: 'Show', run: () => setDrawer('agents') },
    { id: 'csv', group: 'Actions', icon: 'download', label: 'Download the current data as CSV', desc: 'The current version of the table, as a CSV file.', verb: 'Download', run: () => download(`/api/datasets/${id}/download`).catch(() => {}) },
    { id: 'rerun', group: 'Actions', icon: 'up', label: 'Re-run the analysis on the current data', desc: 'Profile the data and propose cleaning again.', verb: 'Run', run: () => api.post(`/api/datasets/${id}/pipeline/run`, { goal: 'analyze' }).catch(() => {}) },
    ...versions.map((v) => ({ id: `v-${v.id}`, group: 'Versions', label: `Look at ${v.label} (${KIND[v.kind] || v.kind})${v.id === dataset.current_version ? ', current' : ''}`, desc: `${v.rows.toLocaleString()} rows, ${v.cols} columns. Every page will show this version.`, verb: 'Switch', run: () => setVersion(v.id === dataset.current_version ? null : v.id) })),
  ] : [], [id, dataset?.name, dataset?.current_version, versions, statuses])

  useEffect(() => {  // [ and ] move between steps
    const h = (e) => {
      if (e.metaKey || e.ctrlKey || e.altKey || /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName) || e.target.isContentEditable) return
      const i = STEPS.findIndex((s) => s.key === currentStep)
      if (e.key === ']') nav(`/d/${id}/${STEPS[Math.min(i + 1, STEPS.length - 1)].key}`)
      else if (e.key === '[') nav(i <= 0 ? `/d/${id}` : `/d/${id}/${STEPS[i - 1].key}`)
    }
    window.addEventListener('keydown', h)
    return () => window.removeEventListener('keydown', h)
  }, [currentStep, id, nav])

  const crumb = dataset && <>
    <Link className="name" to={`/d/${id}`} title="Overview and guide">{dataset.name}</Link>
    <span className="muted mono small nowrap vsel">{dataset.current.rows.toLocaleString()} × {dataset.current.cols}</span>
    {versions.length > 1 && <select className="vsel" value={version || dataset.current_version} onChange={(e) => setVersion(e.target.value === dataset.current_version ? null : e.target.value)} aria-label="Dataset version" title="Which version of the data every page shows">
      {versions.map((v) => <option key={v.id} value={v.id}>{v.label} · {KIND[v.kind] || v.kind}{v.id === dataset.current_version ? ' (current)' : ''}</option>)}
    </select>}
  </>
  const pill = <button className={`agentpill ${needs ? 'attn' : ''}`} onClick={() => setDrawer('agents')} title="See what the agents are doing">
    <span className={running ? 'st-running' : needs ? 'st-awaiting_approval' : 'st-completed'}><span className="sdot" /></span><span className="lbl">{needs ? 'Needs approval' : running ? `${running} agent${running > 1 ? 's' : ''} working` : 'Agents idle'}</span></button>

  if (error && !dataset) return <><AppBar /><div className="stage"><ErrorNote error={error} /><p className="mt"><Link to="/">Back to datasets</Link></p></div></>
  if (!dataset) return <><AppBar /><div className="stage"><Loading label="Opening dataset" /></div></>

  return (
    <Ctx.Provider value={value}>
      <AppBar crumb={crumb} extra={pill} />
      <nav className="stepper" aria-label="Steps">
        <ol>
          {STEPS.map((s, i) => {
            const status = statuses[s.key]
            return (
              <li key={s.key}>
                <Link to={`/d/${id}/${s.key}`} className={`stp ${status} ${currentStep === s.key ? 'current' : ''}`} title={s.blurb} aria-current={currentStep === s.key ? 'step' : undefined}>
                  <span className="n">{status === 'done' ? <Icon name="check" size={11} strokeWidth={3} /> : String(i + 1).padStart(2, '0')}</span>{s.label}
                  {status === 'action' && <span className="flag" aria-label="needs you" />}{status === 'busy' && <span className="flag" aria-label="working" />}
                </Link>
              </li>)
          })}
        </ol>
        <div className="meter" title={`${doneCount} of ${STEPS.length} steps done`}><i style={{ width: `${(doneCount / STEPS.length) * 100}%` }} /></div>
      </nav>
      <main id="main" className={`stage ${wide ? 'wide' : ''}`} key={loc.pathname}><Outlet /></main>

      <button className="btn primary fab" onClick={() => setDrawer('ask')}>Ask the agents</button>
      {drawer === 'ask' && <Drawer title="Ask the agents" onClose={() => setDrawer(null)}><AskPanel id={id} version={value.version} suggestions={ASK_HINTS[currentStep] || ASK_HINTS.data} /></Drawer>}
      {drawer === 'agents' && <Drawer title="What the agents are doing" onClose={() => setDrawer(null)}><AgentPanel id={id} agents={agents} events={events} onClose={() => setDrawer(null)} /></Drawer>}
      <div className="toasts" aria-live="polite">{toasts.map((t) => (
        <div key={t.tid} className={`toast ${t.kind}`}><span>{t.text}</span><button onClick={() => { nav(`/d/${id}/${t.go}`); setToasts((l) => l.filter((x) => x.tid !== t.tid)) }}>{t.label}</button></div>))}</div>
    </Ctx.Provider>
  )
}
