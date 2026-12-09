import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { ICONS } from '../lib/icons'
import { download } from '../api'
import Plot from './Plot'

export function Button({ variant, size, className = '', ...p }) {
  return <button {...p} className={`btn ${variant || ''} ${size || ''} ${className}`} />
}
export const Spinner = () => <span className="spinner" aria-label="Loading" />
export function Loading({ label = 'Loading' }) {
  return (
    <div style={{ padding: '18px 4px' }} role="status" aria-label={label}>
      <div className="skeleton" style={{ height: 14, width: '38%', marginBottom: 12 }} /><div className="skeleton" style={{ height: 12, width: '92%', marginBottom: 8 }} />
      <div className="skeleton" style={{ height: 12, width: '84%', marginBottom: 8 }} /><div className="skeleton" style={{ height: 12, width: '66%' }} />
      <div className="small muted" style={{ marginTop: 12 }}>{label}…</div>
    </div>
  )
}
export const Empty = ({ children }) => <div className="empty">{children}</div>

export function Card({ title, actions, children, flush, className = '' }) {
  return (
    <section className={`card ${className}`}>
      {(title || actions) && <header className="card-h"><h3>{title}</h3><div className="row">{actions}</div></header>}
      <div className={`card-b ${flush ? 'flush' : ''}`}>{children}</div>
    </section>
  )
}
export const Stat = ({ label, value, sub }) => (
  <div className="stat"><div className="v">{value}</div><div className="l">{label}{sub ? ` · ${sub}` : ''}</div></div>
)
export const Notice = ({ kind = 'info', title, children, actions }) => (
  <div className={`notice ${kind}`}><div className="row between"><div>{title && <strong>{title}</strong>}{title && children ? ' ' : ''}{children}</div>{actions && <div className="row">{actions}</div>}</div></div>
)
export const Badge = ({ kind, children }) => <span className={`badge ${kind || ''}`}>{children}</span>
export const ErrorNote = ({ error }) => error ? <Notice kind="bad">{String(error.message || error)}</Notice> : null

export function PageHead({ title, children, actions }) {
  return (
    <div className="page-head">
      <div><h1 className="page-title">{title}</h1>{children && <p className="lead">{children}</p>}</div>
      <div className="row">{actions}</div>
    </div>
  )
}

export function Tabs({ tabs, value, onChange }) {
  return <div className="tabs" role="tablist">{tabs.map(([k, label]) => <button key={k} role="tab" className={value === k ? 'on' : ''} onClick={() => onChange(k)}>{label}</button>)}</div>
}
export function Seg({ options, value, onChange }) {
  return <div className="seg">{options.map(([k, label]) => <button key={k} className={value === k ? 'on' : ''} onClick={() => onChange(k)} type="button">{label}</button>)}</div>
}
export function Field({ label, hint, children }) {
  return <label className="field"><span>{label}{hint && <span className="hint"> · {hint}</span>}</span>{children}</label>
}

export function Table({ columns, rows, onRow, selected, dense, empty = 'No rows', rowKey }) {
  if (!rows || !rows.length) return <Empty>{empty}</Empty>
  return (
    <div className="tbl-wrap">
      <table className={`tbl ${dense ? 'dense' : ''}`}>
        <thead><tr>{columns.map((c) => <th key={c.key} className={c.num ? 'num' : ''} style={c.width ? { width: c.width } : null}>{c.label}</th>)}</tr></thead>
        <tbody>{rows.map((r, i) => {
          const id = rowKey ? rowKey(r) : i
          return <tr key={id} className={`${onRow ? 'click' : ''} ${selected === id ? 'sel' : ''}`} onClick={onRow ? () => onRow(r) : undefined}>
            {columns.map((c) => <td key={c.key} className={c.num ? 'num' : ''}>{c.render ? c.render(r, i) : r[c.key]}</td>)}
          </tr>
        })}</tbody>
      </table>
    </div>
  )
}

export function Bar({ value, max = 100, thin }) {
  return <div className={`bar ${thin ? 'thin' : ''}`}><i style={{ width: `${Math.max(0, Math.min(100, (value / (max || 1)) * 100))}%` }} /></div>
}

const STATUS_LABEL = { not_started: 'Not started', waiting: 'Waiting', running: 'Running', completed: 'Completed', awaiting_approval: 'Needs approval', failed: 'Failed' }
export const statusLabel = (s) => STATUS_LABEL[s] || s
export const StatusDot = ({ status }) => <span className={`st-${status}`}><span className="sdot" /></span>
export function StatusBadge({ status }) {
  const kind = { completed: 'ok', running: 'info', awaiting_approval: 'warn', failed: 'bad' }[status] || ''
  return <span className={`badge ${kind} st-${status}`}><span className="sdot" />{statusLabel(status)}</span>
}

export function Collapsible({ title, children, open: o = false }) {
  const [open, setOpen] = useState(o)
  return <div><button className="btn link" onClick={() => setOpen(!open)}>{open ? 'Hide' : 'Show'} {title}</button>{open && <div className="mt-s">{children}</div>}</div>
}

export function Json({ data }) { return <pre className="json">{JSON.stringify(data, null, 2)}</pre> }

// ---------------------------------------------------------------------------------------------- v2 primitives

export function Icon({ name, size = 16, ...rest }) {
  const d = ICONS[name] || ICONS.info
  return <svg className="ico" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="square" strokeLinejoin="miter" aria-hidden="true" {...rest}><path d={d} /></svg>
}

export const Brand = ({ to = "/" }) => <Link to={to} className="brand"><span className="mark"><i /></span>InsightForge</Link>

export function Page({ title, lead, children, actions }) {
  return (
    <div>
      <div className="page-head">
        <div><h1 className="page-title">{title}</h1>{lead && <p className="lead">{lead}</p>}</div>
        {actions && <div className="row">{actions}</div>}
      </div>
      {children}
    </div>
  )
}

// Back / primary-next footer used at the end of every step.
export function Footer({ back, next, children }) {
  return (
    <div className="foot">
      {back ? <Link className="btn" to={back.to}><Icon name="back" size={14} /> {back.label}</Link> : <span />}
      <div className="row">{children}{next && (next.onClick
        ? <button className="btn primary lg" onClick={next.onClick} disabled={next.disabled}>{next.label} <Icon name="arrow" size={14} /></button>
        : <Link className="btn primary lg" to={next.to}>{next.label} <Icon name="arrow" size={14} /></Link>)}</div>
    </div>
  )
}

// Progressive disclosure: advanced or secondary content stays folded until asked for.
export function Disclose({ title, sub, children, open: initial = false }) {
  const [open, setOpen] = useState(initial)
  return (
    <div className="disclose">
      <button onClick={() => setOpen(!open)} aria-expanded={open}><span>{title}{sub && <span className="sub">{sub}</span>}</span><Icon name="down" size={15} /></button>
      {open && <div>{children}</div>}
    </div>
  )
}

export function Drawer({ title, onClose, children, footer }) {
  useEffect(() => { const h = (e) => e.key === 'Escape' && onClose(); window.addEventListener('keydown', h); return () => window.removeEventListener('keydown', h) }, [onClose])
  return (
    <>
      <div className="scrim" onClick={onClose} />
      <aside className="drawer" role="dialog" aria-label={title}>
        <div className="drawer-h"><h3>{title}</h3><button className="btn sm" onClick={onClose} aria-label="Close"><Icon name="x" size={14} /></button></div>
        <div className="drawer-b">{children}</div>
        {footer && <div className="drawer-f">{footer}</div>}
      </aside>
    </>
  )
}

export function Modal({ title, onClose, children, big }) {
  useEffect(() => { const h = (e) => e.key === 'Escape' && onClose(); window.addEventListener('keydown', h); return () => window.removeEventListener('keydown', h) }, [onClose])
  return (
    <>
      <div className="scrim" style={{ zIndex: 99 }} onClick={onClose} />
      <div className={`modal ${big ? 'big' : ''}`} role="dialog" aria-modal="true" aria-label={title}>
        <div className="card-h"><h3>{title}</h3><button className="btn sm" onClick={onClose} aria-label="Close"><Icon name="x" size={14} /></button></div>
        <div className="card-b">{children}</div>
      </div>
    </>
  )
}


// Authenticated download button (links cannot carry the sign-in token).
export function DownloadButton({ path, filename, children, variant, size = 'sm', className = '' }) {
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState(null)
  async function go() { setBusy(true); setErr(null); try { await download(path, filename) } catch (e) { setErr(e.message) } finally { setBusy(false) } }
  return <><button className={`btn ${variant || ''} ${size} ${className}`} disabled={busy} onClick={go}><Icon name="download" size={14} /> {busy ? 'Preparing…' : children}</button>{err && <span className="small" style={{ color: 'var(--bad)' }}>{err}</span>}</>
}

// A row that leads to an analysis tool: a title and one sentence. (`icon` and `tone` are accepted but unused.)
export function Tool({ title, desc, onClick, to, badge }) {
  const inner = <><span className="t">{title} {badge}</span><span className="d">{desc}</span></>
  return to ? <Link className="tool" to={to}>{inner}</Link> : <button className="tool" onClick={onClick}>{inner}</button>
}

// Renders the standard result of an analysis tool: conclusion, notes, tables and figures.
export function ResultView({ r }) {
  if (!r) return null
  const yes = r.significant === true, no = r.significant === false
  return (
    <div className="col" style={{ gap: 18 }}>
      {r.conclusion && <div className={`conclusion ${yes ? 'yes' : no ? 'no' : ''}`}><span className="ic"><Icon name={yes ? 'check' : 'info'} size={18} /></span><div><strong style={{ display: 'block', marginBottom: 2 }}>{r.title}</strong>{r.conclusion}</div></div>}
      {r.summary && !r.conclusion && <Notice kind="info" title={r.title ? `${r.title}` : undefined}>{r.summary}</Notice>}
      {(r.warnings || []).map((w, i) => <Notice key={i} kind="warn">{w}</Notice>)}
      {(r.details || []).length > 0 && <ul className="plain small muted">{r.details.map((d, i) => <li key={i}>{d}</li>)}</ul>}
      {(r.notes || []).length > 0 && <ul className="plain">{r.notes.map((d, i) => <li key={i}>{d}</li>)}</ul>}
      {(r.figures || []).map((f, i) => <div key={i} className="card pad">{f.title && <h4 style={{ marginBottom: 6 }}>{f.title}</h4>}<Plot figure={f.figure} /></div>)}
      {(r.tables || []).map((tb, i) => <div key={i}><h4 style={{ margin: '4px 0 8px' }}>{tb.title}</h4><div className="card"><Table dense rows={tb.rows.map((row) => Object.fromEntries(tb.columns.map((c, j) => [c, row[j]])))}
        columns={tb.columns.map((c) => ({ key: c, label: c.replace(/_/g, ' '), num: tb.rows.some((row) => typeof row[tb.columns.indexOf(c)] === 'number'), render: (row) => (row[c] === null || row[c] === undefined ? '–' : typeof row[c] === 'number' ? Number(row[c].toPrecision(4)) : typeof row[c] === 'boolean' ? (row[c] ? 'yes' : 'no') : String(row[c])) }))} /></div></div>)}
    </div>
  )
}
