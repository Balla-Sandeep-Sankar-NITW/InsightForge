import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { useAuth } from '../auth'
import { useTheme } from '../lib/theme'
import { AppBar } from './Chrome'
import { Brand, Icon } from './ui'

// Reading layout for the Guide and Terms: works signed in (full app bar) and signed out (a plain header).
function PublicBar() {
  const { user } = useAuth()
  const theme = useTheme()
  return (
    <header className="pubbar"><div className="pubbar-in">
      <Brand /><span className="spacer" />
      <Link to="/guide" className="barlink">Guide</Link><Link to="/terms" className="barlink">Terms</Link>
      <button className="iconbtn" onClick={theme.toggle} aria-label="Switch theme"><Icon name={theme.dark ? 'sun' : 'moon'} size={16} /></button>
      <Link to="/" className="btn primary sm">{user ? 'Open the app' : 'Sign in'}</Link>
    </div></header>
  )
}

export default function DocLayout({ title, stamp, toc, children }) {
  const { user } = useAuth()
  const [active, setActive] = useState(toc[0]?.[0])
  useEffect(() => { document.title = `${title} · InsightForge`; window.scrollTo(0, 0) }, [title])
  useEffect(() => {  // highlight the section being read
    const obs = new IntersectionObserver((es) => { const v = es.filter((e) => e.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top)[0]; if (v) setActive(v.target.id) }, { rootMargin: '-90px 0px -65% 0px' })
    toc.forEach(([id]) => { const el = document.getElementById(id); if (el) obs.observe(el) })
    return () => obs.disconnect()
  }, [toc])
  return (
    <>
      {user ? <AppBar /> : <PublicBar />}
      <div className="doc">
        <nav className="doc-toc" aria-label="On this page"><b>On this page</b>{toc.map(([id, label]) => <a key={id} href={`#${id}`} className={active === id ? 'on' : ''}>{label}</a>)}</nav>
        <main id="main" className="doc-body">
          <h1>{title}</h1>{stamp && <p className="stamp">{stamp}</p>}
          {children}
          <p className="site-foot"><Link to="/guide">Guide</Link><span>·</span><Link to="/terms">Terms and conditions</Link><span>·</span><Link to="/">{user ? 'Back to the app' : 'Sign in'}</Link></p>
        </main>
      </div>
    </>
  )
}
