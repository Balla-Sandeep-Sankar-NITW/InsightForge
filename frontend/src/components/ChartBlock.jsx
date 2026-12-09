import { useState } from 'react'
import Plot from './Plot'
import { Icon, Modal } from './ui'

// A chart with a short description. "Expand" opens it large, for reading axes or screenshots.
export function ChartBlock({ chart }) {
  const [big, setBig] = useState(false)
  return (
    <div>
      <div className="chartwrap">
        <button className="btn sm expand" onClick={() => setBig(true)} aria-label="Expand chart"><Icon name="expand" size={13} /> Expand</button>
        <Plot figure={chart.figure} />
      </div>
      {chart.description && <p className="muted small" style={{ margin: '4px 6px 0' }}>{chart.description}</p>}
      {big && <Modal big title={chart.title || 'Chart'} onClose={() => setBig(false)}><Plot figure={chart.figure} height={Math.max(520, Math.round(window.innerHeight * 0.68))} />{chart.description && <p className="muted small">{chart.description}</p>}</Modal>}
    </div>
  )
}
