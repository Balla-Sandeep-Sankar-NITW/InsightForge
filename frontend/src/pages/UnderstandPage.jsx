import { Fragment, useMemo, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { api, fmt } from '../api'
import { useAsync } from '../hooks'
import { useWorkspace } from '../components/Workspace'
import Plot from '../components/Plot'
import { Badge, Bar, Button, Disclose, Empty, ErrorNote, Field, Footer, Loading, Modal, Notice, Page, Table } from '../components/ui'

const TYPES = [['', 'Keep as it is'], ['numeric', 'A number (decimals allowed)'], ['integer', 'A whole number'], ['text', 'Text'], ['category', 'A category'], ['datetime', 'A date'], ['boolean', 'Yes / No']]
const TYPE_WORD = Object.fromEntries(TYPES)
const KIND_WORD = { numeric: 'number', numeric_as_text: 'number stored as text', categorical: 'category', boolean: 'yes / no', datetime: 'date', datetime_as_text: 'date stored as text', identifier: 'ID', constant: 'one value', text: 'free text' }

export function describeEdit(col, e) {
  const out = []
  const mapped = Object.entries(e.mapping || {}).filter(([, v]) => String(v).trim() !== '')
  if (mapped.length) out.push(`In “${col}”, replace ${mapped.slice(0, 4).map(([k, v]) => `${k} → ${v}`).join(', ')}${mapped.length > 4 ? ` and ${mapped.length - 4} more` : ''}`)
  if (e.type) out.push(`Treat “${col}” as ${TYPE_WORD[e.type].toLowerCase()}`)
  if (e.name && e.name.trim() && e.name.trim() !== col) out.push(`Rename “${col}” to “${e.name.trim()}”`)
  return out
}
export function buildOps(edits) {
  const ops = []
  Object.entries(edits).forEach(([col, e]) => {
    const mapping = Object.fromEntries(Object.entries(e.mapping || {}).filter(([, v]) => String(v).trim() !== ''))
    if (Object.keys(mapping).length) ops.push({ type: 'map_values', column: col, params: { mapping, unmapped: 'keep' } })
    if (e.type) ops.push({ type: 'convert_type', column: col, params: { to: e.type } })
    if (e.name && e.name.trim() && e.name.trim() !== col) ops.push({ type: 'rename_column', column: col, params: { new_name: e.name.trim() } })
  })
  return ops
}

function Distribution({ c }) {
  let fig = null
  if (c.hist) {
    const mids = c.hist.counts.map((_, i) => (c.hist.edges[i] + c.hist.edges[i + 1]) / 2)
    fig = { data: [{ type: 'bar', x: mids, y: c.hist.counts, marker: { color: '#F0541E' } }], layout: { height: 210, margin: { l: 40, r: 10, t: 10, b: 30 }, bargap: 0.05 } }
  } else if (c.top_values) {
    fig = { data: [{ type: 'bar', x: c.top_values.map((t) => t.value), y: c.top_values.map((t) => t.count), marker: { color: '#F0541E' } }], layout: { height: 210, margin: { l: 40, r: 10, t: 10, b: 60 } } }
  }
  const rows = [['What it looks like', KIND_WORD[c.kind] || c.kind], ['Empty', `${c.missing} (${c.missing_pct}%)`], ['Different values', c.unique]]
  if (c.mean !== undefined) rows.push(['Average', fmt(c.mean)], ['Smallest / largest', `${fmt(c.min)} / ${fmt(c.max)}`], ['Unusual values', `${c.outliers} (${c.outlier_pct}%)`])
  return (
    <div className="grid g2">
      <dl className="kv">{rows.map(([k, v]) => <Fragment key={k}><dt>{k}</dt><dd>{v}</dd></Fragment>)}</dl>
      <div>{fig ? <Plot figure={fig} /> : <Empty>No distribution to show</Empty>}</div>
    </div>
  )
}

function ValueMapper({ id, version, column, mapping, setMapping }) {
  const vals = useAsync(() => api.get(`/api/datasets/${id}/columns/values`, { column, version }), [id, column, version])
  if (!vals.data) return <Loading />
  const v = vals.data.values
  const set = (k, x) => setMapping({ ...mapping, [k]: x })
  const number = () => setMapping(Object.fromEntries(v.map((x, i) => [x.value, String(i)])))
  const binary = (swap) => setMapping({ [v[0].value]: swap ? '0' : '1', [v[1].value]: swap ? '1' : '0' })
  return (
    <div>
      <p className="small muted">Type what each value should become. Values you leave blank stay as they are. If every value becomes a number, the column becomes numeric.</p>
      <div className="row wrap mb">
        {v.length === 2 && <><Button size="sm" onClick={() => binary(false)}>{v[0].value} = 1, {v[1].value} = 0</Button><Button size="sm" onClick={() => binary(true)}>{v[0].value} = 0, {v[1].value} = 1</Button></>}
        {v.length > 2 && <Button size="sm" onClick={number}>Number them 0, 1, 2…</Button>}
        <Button size="sm" onClick={() => setMapping({})}>Clear</Button>
      </div>
      <div className="scroll-list" style={{ maxHeight: 240 }}>
        {v.map((x) => <div key={x.value} className="row" style={{ padding: '5px 10px', borderBottom: '1px solid var(--line)' }}>
          <span className="grow nowrap" style={{ overflow: 'hidden', textOverflow: 'ellipsis' }}>{x.value} <span className="muted small">· {x.count.toLocaleString()} rows</span></span>
          <span className="muted">→</span><input type="text" style={{ width: 130 }} placeholder="unchanged" value={mapping[x.value] ?? ''} onChange={(e) => set(x.value, e.target.value)} aria-label={`New value for ${x.value}`} /></div>)}
      </div>
      {vals.data.truncated && <p className="small muted mt-s">This column has {vals.data.unique} different values; the 60 most common are shown. Values that are not listed stay as they are.</p>}
    </div>
  )
}

function ColumnModal({ c, edit, onSave, onClose }) {
  const { id, version } = useWorkspace()
  const [name, setName] = useState(edit?.name ?? c.name)
  const [type, setType] = useState(edit?.type ?? '')
  const [mapping, setMapping] = useState(edit?.mapping ?? {})
  const [showValues, setShowValues] = useState(Object.keys(edit?.mapping || {}).length > 0)
  const changed = name.trim() !== c.name || type || Object.values(mapping).some((x) => String(x).trim() !== '')
  return (
    <Modal title={c.name} onClose={onClose}>
      <Distribution c={c} />
      <h4 className="mt">Change this column</h4>
      <div className="grid g2 mt-s">
        <Field label="Name"><input type="text" value={name} onChange={(e) => setName(e.target.value)} /></Field>
        <Field label="Treat it as"><select value={type} onChange={(e) => setType(e.target.value)}>{TYPES.map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select></Field>
      </div>
      <div className="mt">
        {!showValues ? <Button size="sm" onClick={() => setShowValues(true)}>Replace values, e.g. male / female → 1 / 0</Button> : <ValueMapper id={id} version={version} column={c.name} mapping={mapping} setMapping={setMapping} />}
      </div>
      <div className="row mt" style={{ justifyContent: 'flex-end' }}>
        {edit && <Button variant="danger" onClick={() => onSave(null)}>Undo my changes</Button>}
        <Button onClick={onClose}>Cancel</Button>
        <Button variant="primary" disabled={!changed} onClick={() => onSave({ name, type, mapping })}>Save for this column</Button>
      </div>
      <p className="small muted mt-s">Changes are collected first. You review everything together before anything is applied.</p>
    </Modal>
  )
}

function ReviewModal({ edits, onClose, onDone }) {
  const { id, version, bump } = useWorkspace()
  const ops = useMemo(() => buildOps(edits), [edits])
  const preview = useAsync(() => api.post(`/api/datasets/${id}/transform/preview`, { version, operations: ops }), [id, version, JSON.stringify(ops)])
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState(null)
  async function apply() {
    setBusy(true); setErr(null)
    try { const r = await api.post(`/api/datasets/${id}/transform`, { version, operations: ops, kind: 'edit', note: `Column edits: ${Object.keys(edits).length} column(s)` }); bump(); onDone(r) } catch (e) { setErr(e) } finally { setBusy(false) }
  }
  const p = preview.data
  const list = (v) => (v || []).slice(0, 4).map((x) => (x === null ? '–' : String(x))).join(', ')
  return (
    <Modal title="Review your changes" onClose={onClose}>
      <ul className="plain">{Object.entries(edits).flatMap(([col, e]) => describeEdit(col, e)).map((t, i) => <li key={i}>{t}</li>)}</ul>
      {!p ? <Loading /> : p.errors.length > 0 ? <div className="mt"><Notice kind="bad" title="This cannot be applied yet.">{p.errors[0]}</Notice></div> : p.columns.length > 0 && <div className="mt">
        <h4>What it will look like</h4>
        <Table dense rows={p.columns} rowKey={(r) => r.name + r.status} columns={[{ key: 'name', label: 'Column', render: (r) => <strong>{r.name}</strong> },
          { key: 'status', label: '', render: (r) => <Badge>{{ new: 'new', changed: 'changed', removed: 'renamed' }[r.status]}</Badge> },
          { key: 'before', label: 'Before', render: (r) => <span className="muted">{r.before ? list(r.before) : '–'}</span> }, { key: 'after', label: 'After', render: (r) => r.after ? list(r.after) : '–' }]} /></div>}
      <p className="small muted mt">This creates a new version of your data. The original stays untouched, and the agents will check the new version and prepare fresh cleaning suggestions.</p>
      <ErrorNote error={err} />
      <div className="row mt" style={{ justifyContent: 'flex-end' }}><Button onClick={onClose}>Back</Button>
        <Button variant="primary" disabled={busy || !p || p.errors.length > 0} onClick={apply}>{busy ? 'Applying…' : 'Apply as a new version'}</Button></div>
    </Modal>
  )
}

export default function UnderstandPage() {
  const { id, version, revision, statuses } = useWorkspace()
  const nav = useNavigate()
  const { data, error, reload } = useAsync(() => api.get(`/api/datasets/${id}/profile`, { version }), [id, version, revision])
  const [all, setAll] = useState(false)
  const [open, setOpen] = useState(null)
  const [edits, setEdits] = useState({})
  const [review, setReview] = useState(false)
  const [done, setDone] = useState(null)
  if (error) return <ErrorNote error={error} />
  if (!data) return <Loading label="Profiling your data" />
  const p = data.profile
  const ready = data.ready
  const rank = { high: 0, medium: 1, low: 2 }
  const warns = [...p.warnings].sort((a, b) => rank[a.severity] - rank[b.severity])
  const col = p.column_profiles.find((c) => c.name === open)
  const nEdits = Object.keys(edits).length
  const next = statuses.clean === 'action' ? { to: `/d/${id}/clean`, label: 'Review proposed fixes' } : statuses.clean === 'done' ? { to: `/d/${id}/explore`, label: 'Explore my data' } : { to: `/d/${id}/clean`, label: 'Continue to cleaning' }

  return (
    <Page title="What is in your data" lead={ready ? p.summary : 'The Profiling Agent is checking every column. This takes a few seconds.'}>
      {!ready && <Loading label="Profiling" />}
      {done && <div className="mb"><Notice kind="ok" title={`Saved as ${done.version.label}.`}>The agents are checking the new version and will prepare fresh cleaning suggestions.</Notice></div>}
      <div className="tiles">
        <div className="tile"><div className="v">{p.missing_pct}%</div><div className="l">of cells are empty</div></div>
        <div className="tile"><div className="v">{p.duplicate_rows}</div><div className="l">duplicate rows</div></div>
        <div className="tile"><div className="v">{warns.length}</div><div className="l">{warns.length === 1 ? 'thing needs' : 'things need'} attention</div></div>
      </div>

      <div className="section"><h2>Needs attention</h2>
        {warns.length === 0 ? <Notice kind="ok">No problems found. The data looks tidy.</Notice> :
          <div className="card"><div className="card-b" style={{ paddingTop: 6, paddingBottom: 6 }}>
            {(all ? warns : warns.slice(0, 5)).map((w, i) => <div key={i} className="issue"><span className={`sev ${w.severity}`} /><span>{w.message}</span></div>)}
            {warns.length > 5 && <button className="btn link small mt-s" onClick={() => setAll(!all)}>{all ? 'Show fewer' : `Show all ${warns.length}`}</button>}
          </div></div>}
        {warns.length > 0 && <p className="small muted mt-s">You will decide what to do about these on the next step. Nothing is changed automatically.</p>}
      </div>

      {p.target_candidates.length > 0 && <div className="section"><h2>What could you predict?</h2>
        <p className="muted small">The agent thinks these columns make good targets. Choosing one takes you to the model builder with it preselected.</p>
        <div className="row wrap">{p.target_candidates.slice(0, 4).map((t) => (
          <button key={t.column} className="chip" style={{ padding: '6px 14px', fontSize: 13 }} onClick={() => nav(`/d/${id}/build?target=${encodeURIComponent(t.column)}&task=${t.task}`)} title={t.reason}>
            <strong>{t.column}</strong> <span className="muted">· {t.task === 'classification' ? 'a category' : 'a number'}</span></button>))}</div></div>}

      <div className="section"><Disclose title="Your columns" sub={`${p.columns} columns · see details, rename, change the type, or replace values`} open={nEdits > 0}>
        <p className="small muted mt-s">Open a column to see how its values are spread out. You can also rename it, tell the agents it is a different kind of data, or replace values (for example male / female → 1 / 0).</p>
        <Table dense rows={p.column_profiles} rowKey={(r) => r.name} columns={[
          { key: 'name', label: 'Column', render: (r) => <span><strong>{edits[r.name]?.name?.trim() && edits[r.name].name.trim() !== r.name ? edits[r.name].name : r.name}</strong>{edits[r.name] && <> <Badge kind="warn">edited</Badge></>}</span> },
          { key: 'kind', label: 'Looks like', render: (r) => <Badge>{KIND_WORD[r.kind] || r.kind}</Badge> },
          { key: 'missing', label: 'Empty', render: (r) => <div style={{ minWidth: 70 }}><span className="small">{r.missing_pct}%</span><Bar value={r.missing_pct} thin /></div> },
          { key: 's', label: 'Examples', render: (r) => <span className="muted small">{r.sample.slice(0, 3).join(', ')}</span> },
          { key: 'x', label: '', render: (r) => <Button size="sm" onClick={() => setOpen(r.name)}>Open</Button> }]} />
      </Disclose></div>
      {col && <ColumnModal key={col.name} c={col} edit={edits[col.name]} onClose={() => setOpen(null)}
        onSave={(e) => { setEdits((s) => { const n = { ...s }; e ? (n[col.name] = e) : delete n[col.name]; return n }); setOpen(null) }} />}
      {review && <ReviewModal edits={edits} onClose={() => setReview(false)} onDone={(r) => { setReview(false); setEdits({}); setDone(r) }} />}

      {nEdits > 0 && <div className="sticky-bar"><span className="small"><strong>{nEdits}</strong> column{nEdits > 1 ? 's' : ''} edited. Nothing is applied yet.</span>
        <span className="row"><Button onClick={() => setEdits({})}>Discard</Button><Button variant="primary" className="lg" onClick={() => setReview(true)}>Review and apply</Button></span></div>}
      <Footer back={{ to: `/d/${id}/data`, label: 'Data' }} next={next}>
        <Button onClick={() => { api.post(`/api/datasets/${id}/pipeline/run`, { goal: 'refresh' }); setTimeout(reload, 1500) }}>Re-check data</Button></Footer>
    </Page>
  )
}
