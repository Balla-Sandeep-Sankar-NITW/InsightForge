import { useMemo, useState } from 'react'
import { api } from '../api'
import { useAsync } from '../hooks'
import { useWorkspace } from './Workspace'

// Columns of the dataset (current version) grouped by what they hold, so each tool can offer sensible choices.
export function useColumns() {
  const { id, version, revision } = useWorkspace()
  const p = useAsync(() => api.get(`/api/datasets/${id}/profile`, { version }), [id, version, revision])
  return useMemo(() => {
    const cols = p.data?.profile.column_profiles || []
    const by = (f) => cols.filter(f).map((c) => c.name)
    return {
      ready: !!p.data, cols, profile: p.data?.profile,
      all: cols.map((c) => c.name),
      nums: by((c) => ['numeric', 'numeric_as_text'].includes(c.kind) || (c.kind === 'boolean' && c.mean !== undefined)),
      cats: by((c) => ['categorical', 'boolean'].includes(c.kind) && c.unique <= 40),
      dates: by((c) => ['datetime', 'datetime_as_text'].includes(c.kind)),
      usable: by((c) => !['identifier', 'constant', 'text'].includes(c.kind)),
      kind: (n) => cols.find((c) => c.name === n)?.kind,
      task: (n) => { const c = cols.find((x) => x.name === n); return c && (['categorical', 'boolean'].includes(c.kind) || c.unique <= 10) ? 'classification' : 'regression' },
    }
  }, [p.data])
}

export function Select({ label, hint, value, onChange, options, none, width }) {
  return (
    <label className="field" style={width ? { width } : undefined}><span>{label}{hint && <span className="hint"> · {hint}</span>}</span>
      <select value={value ?? ''} onChange={(e) => onChange(e.target.value)}>{none !== undefined && <option value="">{none}</option>}{options.map((o) => Array.isArray(o) ? <option key={o[0]} value={o[0]}>{o[1]}</option> : <option key={o}>{o}</option>)}</select></label>
  )
}

export function MultiPicker({ label, options, value, onChange, quick = [] }) {
  const [filter, setFilter] = useState('')
  const set = new Set(value)
  const shown = options.filter((o) => o.toLowerCase().includes(filter.toLowerCase()))
  return (
    <div>
      <div className="row between"><strong className="small">{label} · {value.length} selected</strong>
        <span className="row small">{quick.map(([l, v]) => <button key={l} className="btn link" onClick={() => onChange(v)}>{l}</button>)}<button className="btn link" onClick={() => onChange(options)}>All</button><button className="btn link" onClick={() => onChange([])}>None</button></span></div>
      {options.length > 8 && <input type="search" className="mt-s" placeholder="Filter columns" value={filter} onChange={(e) => setFilter(e.target.value)} />}
      <div className="scroll-list mt-s" style={{ maxHeight: 200 }}>{shown.map((o) => <label key={o}><input type="checkbox" checked={set.has(o)} onChange={() => onChange(set.has(o) ? value.filter((x) => x !== o) : [...value, o])} /><span className="grow">{o}</span></label>)}</div>
    </div>
  )
}
