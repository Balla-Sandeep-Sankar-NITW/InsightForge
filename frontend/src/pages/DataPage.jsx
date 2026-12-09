import { useEffect, useState } from 'react'
import { api, ago, fmt } from '../api'
import { useAsync } from '../hooks'
import { useWorkspace } from '../components/Workspace'
import DataTable from '../components/DataTable'
import { Badge, Button, Disclose, DownloadButton, ErrorNote, Footer, Icon, Loading, Notice, Page, Table } from '../components/ui'

// Naming: one friendly suggestion is offered once, and the name can be changed at any time.
function NameCard() {
  const { id, dataset, reloadDataset, bump } = useWorkspace()
  const key = `if_name_prompt_${id}`
  const [editing, setEditing] = useState(false)
  const [value, setValue] = useState(dataset.name)
  const [suggestion, setSuggestion] = useState(null)
  const [prompted, setPrompted] = useState(() => !!localStorage.getItem(key))
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState(null)
  useEffect(() => { api.get(`/api/datasets/${id}/suggest-name`).then((s) => setSuggestion(s.suggestion)).catch(() => {}) }, [id])
  useEffect(() => setValue(dataset.name), [dataset.name])
  const dismiss = () => { localStorage.setItem(key, '1'); setPrompted(true) }

  async function save(name) {
    setBusy(true); setErr(null)
    try { await api.patch(`/api/datasets/${id}`, { name }); await reloadDataset(); bump(); setEditing(false); dismiss() } catch (e) { setErr(e) } finally { setBusy(false) }
  }
  const showPrompt = !prompted && suggestion && suggestion !== dataset.name && !editing
  return (
    <div className="mb">
      {showPrompt && <div className="mb"><Notice kind="info" title="Give your dataset a clearer name?">
        We suggest <strong>{suggestion}</strong>. You can use it, choose your own, or keep “{dataset.name}”.
        <div className="row mt-s"><Button size="sm" variant="primary" disabled={busy} onClick={() => save(suggestion)}>Use this name</Button>
          <Button size="sm" onClick={() => { setValue(dataset.name); setEditing(true) }}>Choose my own</Button><Button size="sm" onClick={dismiss}>Keep current name</Button></div></Notice></div>}
      <div className="card"><div className="card-b row between">
        {!editing ? <>
          <div><div className="small muted">Dataset name</div><strong style={{ fontSize: 16 }}>{dataset.name}</strong></div>
          <Button size="sm" onClick={() => { setValue(dataset.name); setEditing(true) }}>Rename</Button></> : <>
          <div className="grow"><div className="small muted">Dataset name</div>
            <input type="text" autoFocus maxLength={80} value={value} onChange={(e) => setValue(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter' && value.trim()) save(value); if (e.key === 'Escape') setEditing(false) }} />
            {suggestion && suggestion !== value && <button className="chip mt-s" onClick={() => setValue(suggestion)}>Suggested: {suggestion}</button>}</div>
          <div className="row"><Button onClick={() => setEditing(false)}>Cancel</Button><Button variant="primary" disabled={busy || !value.trim()} onClick={() => save(value)}>Save name</Button></div></>}
      </div><ErrorNote error={err} /></div>
    </div>
  )
}

function Versions() {
  const { id, dataset, revision, reloadDataset, bump } = useWorkspace()
  const [confirm, setConfirm] = useState(null)
  const [busy, setBusy] = useState(null)
  const [err, setErr] = useState(null)
  const versions = useAsync(() => api.get(`/api/datasets/${id}/versions`), [id, revision, dataset.version_count])
  const [pair, setPair] = useState([])
  const cmp = useAsync(() => pair.length === 2 ? api.get(`/api/datasets/${id}/compare`, { a: pair[0], b: pair[1] }) : Promise.resolve(null), [id, pair.join()])
  const toggle = (vid) => setPair((p) => p.includes(vid) ? p.filter((x) => x !== vid) : [...p, vid].slice(-2))
  async function remove(v) {
    setBusy(v.id); setErr(null)
    try {
      await api.del(`/api/datasets/${id}/versions/${v.id}`)
      setPair((p) => p.filter((x) => x !== v.id)); setConfirm(null)
      await reloadDataset(); bump()
    } catch (e) { setErr(e); setConfirm(null) } finally { setBusy(null) }
  }
  if (!versions.data) return <Loading />
  return (
    <>
      <p className="small muted mt-s">Every change creates a new version and the original upload is never overwritten. Tick two versions to see what differs. You can delete versions you no longer need, except the original.</p>
      <Table dense rows={versions.data} rowKey={(r) => r.id} columns={[
        { key: 'p', label: '', width: 28, render: (r) => <input type="checkbox" checked={pair.includes(r.id)} onChange={() => toggle(r.id)} aria-label={`Compare ${r.label}`} /> },
        { key: 'label', label: 'Version', render: (r) => <strong>{r.label}{r.id === dataset.current_version && <> <Badge kind="info">current</Badge></>}</strong> },
        { key: 'kind', label: 'Created by', render: (r) => ({ upload: 'Upload', cleaning: 'Cleaning', feature: 'New columns', edit: 'Column edits', combine: 'Combine', reduce: 'Reduction' }[r.kind] || r.kind) },
        { key: 'rows', label: 'Rows', num: true, render: (r) => r.rows.toLocaleString() }, { key: 'cols', label: 'Columns', num: true },
        { key: 't', label: 'When', render: (r) => <span className="muted">{ago(r.created_at)}</span> },
        { key: 'x', label: '', render: (r) => r.kind === 'upload' ? <span className="muted small">Original</span> : (
          <span className="row" style={{ justifyContent: 'flex-end' }}>{confirm === r.id
            ? <><Button size="sm" variant="danger solid" disabled={busy === r.id} onClick={() => remove(r)}>{busy === r.id ? 'Deleting…' : `Delete ${r.label}`}</Button><Button size="sm" disabled={busy === r.id} onClick={() => setConfirm(null)}>Cancel</Button></>
            : <Button size="sm" variant="danger" disabled={!!busy} onClick={() => { setErr(null); setConfirm(r.id) }} aria-label={`Delete version ${r.label}`}>Delete</Button>}</span>) }]} />
      <div className="mt-s"><ErrorNote error={err} /></div>
      {confirm && <p className="small muted mt-s">Deleting a version removes its data file and analysis. Versions built from it are kept. This cannot be undone.</p>}
      {cmp.data && <div className="mt">
        <h4>{cmp.data.a.label} → {cmp.data.b.label}</h4>
        <p className="small">Rows {cmp.data.a.rows.toLocaleString()} → {cmp.data.b.rows.toLocaleString()} · Columns {cmp.data.a.cols} → {cmp.data.b.cols} · Empty cells {cmp.data.a.missing.toLocaleString()} → {cmp.data.b.missing.toLocaleString()}</p>
        {cmp.data.columns_removed.length > 0 && <p className="small"><strong>Removed:</strong> {cmp.data.columns_removed.join(', ')}</p>}
        {cmp.data.columns_added.length > 0 && <p className="small"><strong>Added:</strong> {cmp.data.columns_added.join(', ')}</p>}
        {cmp.data.numeric_changes.length > 0 && <Table dense rows={cmp.data.numeric_changes} columns={[{ key: 'column', label: 'Column whose values changed' },
          { key: 'a', label: 'Average before', num: true, render: (r) => fmt(r.mean_a) }, { key: 'b', label: 'Average after', num: true, render: (r) => fmt(r.mean_b) }]} />}
        {cmp.data.operations.length > 0 && <ul className="plain small">{cmp.data.operations.map((o, i) => <li key={i}>{o.detail}</li>)}</ul>}
      </div>}
    </>
  )
}

export default function DataPage() {
  const { id, version, dataset, revision } = useWorkspace()
  const [page, setPage] = useState(1)
  useEffect(() => setPage(1), [version])
  const prev = useAsync(() => api.get(`/api/datasets/${id}/preview`, { version, page, size: 10 }), [id, version, page, revision])
  const pages = prev.data ? Math.max(1, Math.ceil(prev.data.total / prev.data.size)) : 1
  return (
    <Page title="Your data" lead="This is the table you uploaded. Nothing here changes it. Look it over, then continue to see what the agents found.">
      <NameCard />
      <div className="tiles mb">
        <div className="tile"><div className="v">{dataset.current.rows.toLocaleString()}</div><div className="l">rows</div></div>
        <div className="tile"><div className="v">{dataset.current.cols}</div><div className="l">columns</div></div>
        <div className="tile"><div className="v">{dataset.version_count}</div><div className="l">version{dataset.version_count > 1 ? 's' : ''}</div></div>
      </div>
      <ErrorNote error={prev.error} />
      {!prev.data ? <Loading /> : <div className="card">
        <DataTable columns={prev.data.columns} rows={prev.data.rows} dtypes={prev.data.dtypes} />
        <div className="row between small" style={{ padding: '8px 14px', borderTop: '1px solid var(--line)' }}>
          <span className="muted">Showing {(page - 1) * 10 + 1}–{Math.min(page * 10, prev.data.total)} of {prev.data.total.toLocaleString()} rows</span>
          <span className="row"><Button size="sm" disabled={page <= 1} onClick={() => setPage(page - 1)}>Previous</Button><Button size="sm" disabled={page >= pages} onClick={() => setPage(page + 1)}>More rows</Button></span>
        </div></div>}
      <div className="section"><Disclose title="Versions and history" sub={`${dataset.version_count} saved`}><Versions /></Disclose></div>
      <Footer next={{ to: `/d/${id}/understand`, label: 'Understand my data' }}><DownloadButton size="" path={`/api/datasets/${id}/download?version=${version}`}>Download CSV</DownloadButton></Footer>
    </Page>
  )
}
