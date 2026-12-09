export default function DataTable({ columns, rows, dtypes }) {
  const fmt = (v) => v === null || v === undefined ? <span className="muted">null</span> : typeof v === 'number' ? Number(v.toFixed(4)).toString() : String(v)
  return (
    <div className="tbl-wrap" style={{ maxHeight: 520 }}>
      <table className="tbl dense">
        <thead><tr><th className="num">#</th>{columns.map((c) => <th key={c} title={dtypes?.[c]}>{c}</th>)}</tr></thead>
        <tbody>{rows.map((r, i) => <tr key={i}><td className="num muted">{i + 1}</td>{r.map((v, j) => <td key={j} className={typeof v === 'number' ? 'num' : ''}>{fmt(v)}</td>)}</tr>)}</tbody>
      </table>
    </div>
  )
}
