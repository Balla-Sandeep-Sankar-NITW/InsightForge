import { useEffect, useState } from 'react'
import { api } from '../api'
import { useWorkspace } from '../components/Workspace'
import { Select, useColumns } from '../components/pickers'
import { Button, ErrorNote, Field, Footer, Icon, Notice, Page, ResultView } from '../components/ui'

const FREQ = [['auto', 'Detect automatically'], ['H', 'Hourly'], ['D', 'Daily'], ['W', 'Weekly'], ['M', 'Monthly'], ['Q', 'Quarterly'], ['Y', 'Yearly']]
const ORDER = [['forecast', 'Forecast'], ['backtest', 'Backtest'], ['decomposition', 'Trend and seasonality'], ['acf', 'Autocorrelation']]

export default function TimeSeriesPage() {
  const { id, version } = useWorkspace()
  const C = useColumns()
  const [v, setV] = useState({ date: '', value: '', agg: 'mean', freq: 'auto', horizon: 12 })
  const [res, setRes] = useState(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState(null)
  useEffect(() => { if (C.ready) setV((s) => ({ ...s, date: s.date || C.dates[0] || '', value: s.value || C.nums[0] || '' })) }, [C.ready])
  const set = (k) => (x) => setV((s) => ({ ...s, [k]: x }))
  async function run() { setBusy(true); setErr(null); try { setRes(await api.post(`/api/datasets/${id}/analysis/timeseries`, { ...v, version })) } catch (e) { setErr(e); setRes(null) } finally { setBusy(false) } }
  const dateOptions = C.dates.length ? C.dates : C.all
  return (
    <Page title="Time series" lead="See the trend and the seasonal pattern in a number over time, then forecast it. Several methods are tested on the most recent data they have not seen, and the best one makes the forecast.">
      {C.ready && !C.dates.length && <div className="mb"><Notice kind="warn">No date column was detected. You can still choose one below if a column holds dates in an unusual format.</Notice></div>}
      <div className="card pad">
        <div className="grid g3">
          <Select label="Date column" value={v.date} onChange={set('date')} options={dateOptions} />
          <Select label="Number to analyse" value={v.value} onChange={set('value')} options={C.nums} />
          <Select label="When several rows share a date" value={v.agg} onChange={set('agg')} options={[['mean', 'Average them'], ['sum', 'Add them up'], ['median', 'Take the median'], ['max', 'Take the maximum'], ['min', 'Take the minimum'], ['count', 'Count them']]} />
          <Select label="Time step" value={v.freq} onChange={set('freq')} options={FREQ} />
          <Field label="Forecast how many steps ahead?"><input type="number" min="1" max="60" value={v.horizon} onChange={(e) => set('horizon')(Number(e.target.value))} /></Field>
        </div>
        <ErrorNote error={err} />
        <div className="row mt"><Button variant="primary" className="lg" disabled={busy || !v.date || !v.value} onClick={run}>{busy ? 'Analysing…' : <>Analyse and forecast <Icon name="arrow" size={15} /></>}</Button></div>
      </div>
      {res && <div className="section">
        <div className="tiles t4 mb"><div className="tile"><div className="v">{res.points}</div><div className="l">{res.frequency}s of history</div></div><div className="tile"><div className="v" style={{ fontSize: 17 }}>{res.start} → {res.end}</div><div className="l">period covered</div></div>
          <div className="tile"><div className="v" style={{ fontSize: 17 }}>{res.winner}</div><div className="l">best backtested model</div></div>{res.seasonal_strength !== undefined && <div className="tile"><div className="v">{Math.round(res.seasonal_strength * 100)}%</div><div className="l">seasonal strength</div></div>}</div>
        <ResultView r={{ notes: res.notes, tables: res.tables, figures: ORDER.filter(([k]) => res.figures[k]).map(([k, t]) => ({ title: t, figure: res.figures[k] })) }} />
      </div>}
      <Footer back={{ to: `/d/${id}/analyze`, label: 'Analyze' }} next={{ to: `/d/${id}/build`, label: 'Build a model' }} />
    </Page>
  )
}
