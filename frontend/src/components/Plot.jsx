import { useEffect, useRef } from 'react'
import { useIsDark } from '../lib/theme'

export const CHART_COLORS = ['#F0541E', '#3F8FB5', '#E3B02B', '#8A5CC2', '#4FA06B', '#D1708E', '#7A869A', '#B0753C']
const FONT = "'Schibsted Grotesk Variable', 'Schibsted Grotesk', system-ui, sans-serif"

// Plotly is large, so it is fetched the first time a chart is drawn instead of with the first page.
let plotlyPromise
const loadPlotly = () => (plotlyPromise ||= import('plotly.js-dist-min').then((m) => m.default || m))

// The backend draws every figure; the theme (text, grid and axis colours) is applied here so charts follow light and dark mode.
function themed(figure, dark, height) {
  const ink = dark ? '#c3c8d0' : '#394049', grid = dark ? '#2a2d34' : '#e6e8ec', line = dark ? '#3b3f48' : '#c6ccd5'
  const layout = { colorway: CHART_COLORS, ...(figure.layout || {}), autosize: true, paper_bgcolor: 'rgba(0,0,0,0)' }
  layout.font = { ...(layout.font || {}), family: FONT, size: 12, color: ink }
  if (layout.title && typeof layout.title === 'object') layout.title = { ...layout.title, font: { ...(layout.title.font || {}), color: dark ? '#eceef1' : '#15171c' } }
  for (const k of Object.keys(layout)) {
    if (/^(x|y)axis\d*$/.test(k) && layout[k]) layout[k] = { ...layout[k], gridcolor: grid, linecolor: line, zerolinecolor: line, tickfont: { ...(layout[k].tickfont || {}), color: ink }, title: layout[k].title && typeof layout[k].title === 'object' ? { ...layout[k].title, font: { ...(layout[k].title.font || {}), color: ink } } : layout[k].title }
  }
  if (layout.legend) layout.legend = { ...layout.legend, font: { ...(layout.legend.font || {}), color: ink } }
  if (dark) { layout.plot_bgcolor = 'rgba(0,0,0,0)' }
  if (height) layout.height = height
  delete layout.width
  return layout
}

// Renders a Plotly figure that was built by the Python backend (or live data assembled by a page).
export default function Plot({ figure, height }) {
  const ref = useRef(null)
  const dark = useIsDark()
  useEffect(() => {
    if (!figure || !ref.current) return undefined
    let alive = true
    loadPlotly().then((Plotly) => {
      if (!alive || !ref.current) return
      Plotly.react(ref.current, figure.data || [], themed(figure, dark, height), { displaylogo: false, responsive: true, scrollZoom: false, modeBarButtonsToRemove: ['lasso2d', 'select2d', 'sendDataToCloud'], toImageButtonOptions: { format: 'png', scale: 2 } })
    })
    return () => { alive = false }
  }, [figure, height, dark])
  useEffect(() => { const el = ref.current; return () => { if (el) loadPlotly().then((P) => P.purge(el)) } }, [])
  if (!figure) return null
  return <div ref={ref} className="plot" />
}
