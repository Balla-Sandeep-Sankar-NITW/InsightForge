import { useEffect, useRef, useState } from 'react'
import { api, fmt } from '../api'
import { useAsync } from '../hooks'
import { useWorkspace } from '../components/Workspace'
import { ChartBlock } from '../components/ChartBlock'
import { Button, Card, Disclose, Empty, ErrorNote, Field, Footer, Loading, Notice, Page, Table } from '../components/ui'

const TYPES = ['histogram', 'scatter', 'box', 'violin', 'bar', 'count', 'line', 'pie', 'heatmap', 'pairplot']
const NEEDS = { histogram: 'x', count: 'x', pie: 'x', scatter: 'xy', line: 'xy', box: 'xy', violin: 'xy', bar: 'xy', heatmap: '', pairplot: '' }
const EXAMPLES = ['Show a correlation heatmap', 'Distribution of the target', 'How many rows are there?', 'Average of each number by category']

function Answer({ a }) {
  const d = a.m.data || {}
  return (
    <Card title={a.q}>
      {d.kind === 'chart' ? <ChartBlock chart={d.chart} /> : <p style={{ whiteSpace: 'pre-wrap' }}>{a.m.content}</p>}
      {d.kind === 'table' && d.table && <Table dense rows={d.table.rows.map((r) => Object.fromEntries(d.table.columns.map((c, j) => [c, r[j]])))}
        columns={d.table.columns.map((c) => ({ key: c, label: c, render: (r) => typeof r[c] === 'number' ? fmt(r[c], 4) : String(r[c] ?? '–') }))} />}
    </Card>
  )
}

function Builder({ cols, onBuilt }) {
  const { id, version } = useWorkspace()
  const [spec, setSpec] = useState({ type: 'histogram', x: cols[0] || '', y: '', color: '', agg: 'mean' })
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState(null)
  const need = NEEDS[spec.type]
  async function build() {
    setBusy(true); setErr(null)
    try { onBuilt(await api.post(`/api/datasets/${id}/charts/build`, { version, spec: { ...spec, columns: [] } }), `${spec.type} chart`) } catch (e) { setErr(e) } finally { setBusy(false) }
  }
  const sel = (k, opts, none) => <select value={spec[k]} onChange={(e) => setSpec({ ...spec, [k]: e.target.value })}>{none && <option value="">None</option>}{opts.map((c) => <option key={c}>{c}</option>)}</select>
  return (
    <div className="mt-s">
      <div className="grid g3">
        <Field label="Chart type">{sel('type', TYPES)}</Field>
        {need.includes('x') && <Field label="Main column">{sel('x', cols)}</Field>}
        {need.includes('y') && <Field label="Second column">{sel('y', cols, true)}</Field>}
        {need !== '' && <Field label="Colour by" hint="optional">{sel('color', cols, true)}</Field>}
        {spec.type === 'bar' && <Field label="Combine with">{sel('agg', ['mean', 'sum', 'median', 'min', 'max', 'count'])}</Field>}
      </div>
      <div className="row mt"><Button variant="primary" disabled={busy} onClick={build}>Draw chart</Button></div>
      <ErrorNote error={err} />
    </div>
  )
}

export default function ExplorePage() {
  const { id, version, revision, markVisited } = useWorkspace()
  useEffect(() => { markVisited('explore') }, [])
  const eda = useAsync(() => api.get(`/api/datasets/${id}/eda`, { version }), [id, version, revision])
  const charts = useAsync(() => api.get(`/api/datasets/${id}/eda/charts`, { version }), [id, version, revision])
  const profile = useAsync(() => api.get(`/api/datasets/${id}/profile`, { version }), [id, version])
  const [q, setQ] = useState('')
  const [answers, setAnswers] = useState([])
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState(null)
  const [showAll, setShowAll] = useState(false)
  const cols = profile.data?.profile.column_profiles.map((c) => c.name) || []
  // "Draw chart" lives at the bottom of the page but the result is added at the top: bring it into view.
  const newest = useRef(null)
  const scrollToNew = useRef(false)
  useEffect(() => {
    if (!scrollToNew.current || !newest.current) return
    scrollToNew.current = false
    const calm = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
    newest.current.scrollIntoView({ behavior: calm ? 'auto' : 'smooth', block: 'start' })
  }, [answers])

  async function ask(text) {
    text = (text ?? q).trim()
    if (!text) return
    setBusy(true); setErr(null)
    try { const m = await api.post(`/api/datasets/${id}/chat`, { message: text, version }); setAnswers((l) => [{ id: Date.now() + Math.random(), q: text, m }, ...l]); setQ('') } catch (e) { setErr(e) } finally { setBusy(false) }
  }
  const e = eda.data?.eda
  const list = charts.data?.charts || []
  return (
    <Page title="Explore" lead="The agents already drew the most useful charts. Ask for anything else in plain English.">
      <div className="hero">
        <div className="row"><input type="text" style={{ fontSize: 14, padding: '9px 12px' }} placeholder="Ask a question or request a chart, e.g. scatter plot of age vs income" value={q} onChange={(x) => setQ(x.target.value)} onKeyDown={(x) => x.key === 'Enter' && ask()} />
          <Button variant="primary" className="lg" disabled={busy || !q.trim()} onClick={() => ask()}>{busy ? 'Working…' : 'Ask'}</Button></div>
        <div className="row wrap mt-s">{EXAMPLES.map((x) => <button key={x} className="chip" onClick={() => ask(x)}>{x}</button>)}</div>
        <ErrorNote error={err} />
      </div>
      {answers.length > 0 && <div className="section col">{answers.map((a, i) => <div key={a.id} ref={i === 0 ? newest : null} style={{ scrollMarginTop: 120 }}><Answer a={a} /></div>)}</div>}

      <div className="section"><h2>Key findings</h2>
        {eda.loading && !eda.data ? <Loading /> : !e ? <Notice kind="info">The EDA Agent is still working. Findings appear here as soon as it finishes.</Notice> :
          <div className="card"><div className="card-b">
            {e.target && <p className="small muted">Looking at <strong>{e.target.column}</strong> as the likely target ({e.target.task}).</p>}
            {e.findings.length ? <ul className="plain">{e.findings.slice(0, 6).map((f, i) => <li key={i}>{f}</li>)}</ul> : <p className="muted">Nothing unusual stands out.</p>}
          </div></div>}
      </div>

      <div className="section"><h2>Charts</h2>
        {!charts.data?.charts ? <Loading label="Drawing charts" /> : list.length === 0 ? <Empty>No charts yet.</Empty> : <>
          <div className="grid g2">{(showAll ? list : list.slice(0, 4)).map((c, i) => <Card key={i} title={c.title} className={['pairplot', 'heatmap'].includes(c.spec?.type) ? 'span-all' : ''}><ChartBlock chart={c} /></Card>)}</div>
          {list.length > 4 && <div className="row mt" style={{ justifyContent: 'center' }}><Button onClick={() => setShowAll(!showAll)}>{showAll ? 'Show fewer charts' : `Show all ${list.length} charts`}</Button></div>}</>}
      </div>

      <div className="section"><Disclose title="Build a chart yourself" sub="pick the type and columns"><Builder cols={cols} onBuilt={(c, label) => { scrollToNew.current = true; setAnswers((l) => [{ id: Date.now() + Math.random(), q: label, m: { content: c.description, data: { kind: 'chart', chart: c } } }, ...l]) }} /></Disclose></div>
      <Footer back={{ to: `/d/${id}/clean`, label: 'Clean' }} next={{ to: `/d/${id}/build`, label: 'Build a model' }} />
    </Page>
  )
}
