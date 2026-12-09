import { useMemo, useRef, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { api, ago } from '../api'
import { useAsync } from '../hooks'
import { AppBar, useCommands } from '../components/Chrome'
import { Button, ErrorNote, Loading, Spinner, Table } from '../components/ui'

const SORTS = { recent: 'Newest first', name: 'Name A to Z', size: 'Most rows' }

export default function Home() {
  const nav = useNavigate()
  const input = useRef(null)
  const [over, setOver] = useState(false)
  const [busy, setBusy] = useState(null)
  const [error, setError] = useState(null)
  const [confirm, setConfirm] = useState(null)
  const [q, setQ] = useState('')
  const [sort, setSort] = useState('recent')
  const [pick, setPick] = useState('')
  const list = useAsync(() => api.get('/api/datasets'), [])
  const sys = useAsync(() => api.get('/api/system'), [])
  const samples = useAsync(() => api.get('/api/datasets/samples'), [])

  async function upload(file) {
    if (!file) return
    setBusy('upload'); setError(null)
    try { const ds = await api.upload(file); nav(`/d/${ds.id}/understand`) } catch (e) { setError(e) } finally { setBusy(null) }
  }
  async function sample(key) {
    setBusy(key); setError(null)
    try { const ds = await api.post(`/api/datasets/samples/${key}`); nav(`/d/${ds.id}/understand`) } catch (e) { setError(e) } finally { setBusy(null) }
  }
  async function remove(d) {
    setConfirm(null); setError(null)
    try { await api.del(`/api/datasets/${d.id}`); list.reload() } catch (e) { setError(e) }
  }
  const all = useMemo(() => list.data || [], [list.data])
  const chosen = (samples.data || []).find((x) => x.key === pick)
  const sets = useMemo(() => {
    const needle = q.trim().toLowerCase()
    const out = all.filter((d) => !needle || d.name.toLowerCase().includes(needle))
    return out.sort(sort === 'name' ? (a, b) => a.name.localeCompare(b.name) : sort === 'size' ? (a, b) => b.current.rows - a.current.rows : (a, b) => b.created_at - a.created_at)
  }, [all, q, sort])

  useCommands('home', [
    { id: 'upload', group: 'Actions', label: 'Upload a file…', run: () => input.current?.click() },
    ...all.map((d) => ({ id: `ds-${d.id}`, group: 'Datasets', label: `Open ${d.name}`, hint: `${d.current.rows.toLocaleString()} rows`, run: () => nav(`/d/${d.id}`) })),
    ...(samples.data || []).map((s) => ({ id: `sm-${s.key}`, group: 'Samples', label: `Create the ${s.name} sample`, keywords: s.blurb, run: () => sample(s.key) })),
  ], [all, samples.data])

  return (
    <>
      <AppBar />
      <main id="main" className="home">
        <h1>Datasets</h1>
        <p className="lead">Upload a table to start. Agents profile it and propose cleaning; nothing changes until you approve it.</p>

        <div className={`dropzone ${over ? 'over' : ''}`} onClick={() => input.current?.click()} role="button" tabIndex={0} onKeyDown={(e) => e.key === 'Enter' && input.current?.click()}
          onDragOver={(e) => { e.preventDefault(); setOver(true) }} onDragLeave={() => setOver(false)} onDrop={(e) => { e.preventDefault(); setOver(false); upload(e.dataTransfer.files?.[0]) }}>
          {busy === 'upload' ? <span><Spinner /> Uploading and starting the agents…</span> : <>
            <strong>Drop a file here, or click to choose one</strong>
            <div className="muted small mt-s">CSV, TSV or Excel (.xlsx), up to <span className="mono">{sys.data?.max_upload_mb || 50} MB</span></div></>}
          <input ref={input} type="file" accept=".csv,.tsv,.txt,.xlsx" hidden onChange={(e) => { upload(e.target.files?.[0]); e.target.value = '' }} />
        </div>
        <div className="mt"><ErrorNote error={error} /></div>

        <div className="section"><h2>Your datasets</h2>
          {list.loading && !list.data ? <Loading /> : list.error ? <ErrorNote error={list.error} /> : <>
            {all.length > 1 && <div className="listbar">
              <input type="search" placeholder="Filter by name" aria-label="Filter datasets" value={q} onChange={(e) => setQ(e.target.value)} />
              <select style={{ width: 170 }} value={sort} onChange={(e) => setSort(e.target.value)} aria-label="Sort datasets">{Object.entries(SORTS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select>
              <span className="muted small nowrap">{sets.length} of {all.length}</span></div>}
            <div className="card"><Table rows={sets} rowKey={(d) => d.id} onRow={(d) => nav(`/d/${d.id}`)} empty={q ? `No dataset matches “${q}”.` : 'No datasets yet. Upload a file above, or start from a sample below.'}
              columns={[
                { key: 'name', label: 'Name', render: (d) => <strong>{d.name}</strong> },
                { key: 'rows', label: 'Rows', num: true, render: (d) => d.current.rows.toLocaleString() },
                { key: 'cols', label: 'Columns', num: true, render: (d) => d.current.cols },
                { key: 'v', label: 'Versions', num: true, render: (d) => d.version_count },
                { key: 'ago', label: 'Added', render: (d) => <span className="muted">{ago(d.created_at)}</span> },
                { key: 'x', label: '', render: (d) => (
                  <span className="row" style={{ justifyContent: 'flex-end' }} onClick={(e) => e.stopPropagation()}>
                    {confirm === d.id ? <><Button size="sm" variant="danger solid" onClick={() => remove(d)}>Delete for good</Button><Button size="sm" onClick={() => setConfirm(null)}>Cancel</Button></>
                      : <Button size="sm" variant="danger" onClick={() => setConfirm(d.id)} aria-label={`Delete ${d.name}`}>Delete</Button>}
                  </span>) }]} /></div></>}
          {confirm && <p className="small muted mt-s">This removes the dataset with all its versions, models and reports. It cannot be undone.</p>}
        </div>

        {(samples.data || []).length > 0 && <div className="section"><h2>Start from a sample</h2>
          <div className="card pad">
            <p className="muted small" style={{ margin: '0 0 12px' }}>Not ready to upload? Pick a sample dataset. It is generated for you in one click and is a quick way to see the whole workflow.</p>
            <div className="row wrap">
              <select style={{ flex: '1 1 280px', maxWidth: 460 }} value={pick} onChange={(e) => setPick(e.target.value)} aria-label="Sample dataset">
                <option value="">Choose a sample dataset…</option>
                {samples.data.map((s) => <option key={s.key} value={s.key}>{s.name}</option>)}
              </select>
              <Button variant="primary" disabled={!pick || !!busy} onClick={() => sample(pick)}>{busy === pick ? 'Creating…' : 'Create dataset'}</Button>
            </div>
            {chosen && <div className="mt" style={{ borderTop: '1px solid var(--line)', paddingTop: 12 }}>
              <div style={{ fontWeight: 600 }}>{chosen.name}</div><div className="small muted">{chosen.blurb}</div>
              <div className="row wrap" style={{ gap: 5, marginTop: 8 }}>{chosen.tags.map((t) => <span key={t} className="badge">{t}</span>)}</div></div>}
          </div></div>}

        <p className="site-foot"><Link to="/guide">Guide</Link><span>·</span><Link to="/terms">Terms and conditions</Link></p>
      </main>
    </>
  )
}
