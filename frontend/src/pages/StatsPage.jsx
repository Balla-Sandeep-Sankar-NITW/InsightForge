import { useEffect, useState } from 'react'
import { api } from '../api'
import { useWorkspace } from '../components/Workspace'
import { MultiPicker, Select, useColumns } from '../components/pickers'
import { Button, ErrorNote, Footer, Icon, Page, ResultView, Seg, Tabs } from '../components/ui'

const TABS = [['compare', 'Compare groups'], ['associate', 'Relationship'], ['normality', 'Distribution'], ['regression', 'What drives it?']]
const GUIDE = {
  compare: 'Use when you want to know whether a number differs between groups, such as income by city or spend by plan. The right test (t-test, ANOVA or their rank-based versions) is chosen for you.',
  associate: 'Use to test whether two columns move together. Two numbers give a correlation, two categories a chi-square test, and a number with a category a group comparison.',
  normality: 'Use before relying on tests that assume a bell curve. Shows a histogram and a Q-Q plot, and tells you what to do if the data is skewed.',
  regression: 'Use to see which columns drive an outcome, holding the others fixed. A number is explained with linear regression, a yes/no target with logistic regression. Gives effect sizes, p-values and warnings.',
}

export default function StatsPage() {
  const { id, version } = useWorkspace()
  const C = useColumns()
  const [tab, setTab] = useState('compare')
  const [v, setV] = useState({ value: '', group: '', a: '', b: '', column: '', target: '', features: [] })
  const [res, setRes] = useState(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState(null)
  const set = (k) => (x) => setV((s) => ({ ...s, [k]: x }))
  useEffect(() => { if (C.ready) setV((s) => ({ ...s, value: s.value || C.nums[0] || '', group: s.group || C.cats[0] || '', a: s.a || C.nums[0] || C.all[0] || '', b: s.b || C.nums[1] || C.all[1] || '', column: s.column || C.nums[0] || '', target: s.target || C.nums[0] || '' })) }, [C.ready])
  useEffect(() => { setRes(null); setErr(null) }, [tab])

  async function run() {
    setBusy(true); setErr(null)
    try {
      const body = { kind: tab, version, ...(tab === 'compare' ? { value: v.value, group: v.group } : tab === 'associate' ? { a: v.a, b: v.b } : tab === 'normality' ? { column: v.column } : { target: v.target, features: v.features }) }
      setRes(await api.post(`/api/datasets/${id}/analysis/stats`, body))
    } catch (e) { setErr(e); setRes(null) } finally { setBusy(false) }
  }
  const ok = tab === 'compare' ? v.value && v.group && v.value !== v.group : tab === 'associate' ? v.a && v.b && v.a !== v.b : tab === 'normality' ? v.column : v.target && v.features.length
  return (
    <Page title="Statistics" lead="Answer a question with evidence. Every test explains its verdict in plain language, with the size of the effect and any warnings.">
      <Tabs tabs={TABS} value={tab} onChange={setTab} />
      <div className="card pad">
        <p className="muted small" style={{ marginTop: 0 }}>{GUIDE[tab]}</p>
        <div className="grid g3 mt-s">
          {tab === 'compare' && <><Select label="Number to compare" value={v.value} onChange={set('value')} options={C.nums} /><Select label="Between groups of" value={v.group} onChange={set('group')} options={C.cats.length ? C.cats : C.all} /></>}
          {tab === 'associate' && <><Select label="First column" value={v.a} onChange={set('a')} options={C.usable} /><Select label="Second column" value={v.b} onChange={set('b')} options={C.usable} /></>}
          {tab === 'normality' && <Select label="Numeric column" value={v.column} onChange={set('column')} options={C.nums} />}
          {tab === 'regression' && <Select label="Outcome to explain" hint="a number, or a yes/no column" value={v.target} onChange={(x) => setV((s) => ({ ...s, target: x, features: s.features.filter((f) => f !== x) }))} options={C.usable} />}
        </div>
        {tab === 'regression' && <div className="mt"><MultiPicker label="Explanatory columns" options={C.usable.filter((n) => n !== v.target)} value={v.features} onChange={set('features')} quick={[['Numbers', C.nums.filter((n) => n !== v.target)]]} /></div>}
        <ErrorNote error={err} />
        <div className="row mt"><Button variant="primary" className="lg" disabled={busy || !ok} onClick={run}>{busy ? 'Testing…' : <>Run the test <Icon name="arrow" size={15} /></>}</Button></div>
      </div>
      {res && <div className="section"><ResultView r={res} /></div>}
      <Footer back={{ to: `/d/${id}/analyze`, label: 'Analyze' }} next={{ to: `/d/${id}/build`, label: 'Build a model' }} />
    </Page>
  )
}
