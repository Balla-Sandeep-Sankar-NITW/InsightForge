import { Fragment, createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { useAuth } from '../auth'
import { useTheme } from '../lib/theme'
import { Brand, Icon, Modal } from './ui'

// Shared frame pieces: the app bar, the command palette (Ctrl/Cmd+K) and the keyboard shortcut sheet.
const Ctx = createContext({ setCommands: () => {}, openPalette: () => {} })
export const useChrome = () => useContext(Ctx)
const isMac = typeof navigator !== 'undefined' && /Mac|iPhone|iPad/.test(navigator.platform)
export const MOD = isMac ? '⌘' : 'Ctrl'
const typing = (e) => /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName) || e.target.isContentEditable

// A page registers its own commands while it is on screen: useCommands('workspace', [...], [deps]).
export function useCommands(owner, list, deps) {
  const { setCommands } = useChrome()
  useEffect(() => { setCommands((m) => ({ ...m, [owner]: list })); return () => setCommands((m) => { const n = { ...m }; delete n[owner]; return n }) }, deps) // eslint-disable-line react-hooks/exhaustive-deps
}

export function ChromeProvider({ children }) {
  const nav = useNavigate()
  const theme = useTheme()
  const { config, user, logout } = useAuth()
  const [commands, setCommands] = useState({})
  const [open, setOpen] = useState(false)
  const [keys, setKeys] = useState(false)
  const openPalette = useCallback(() => setOpen(true), [])

  useEffect(() => {
    const h = (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); setOpen((o) => !o); return }
      if (typing(e) || e.metaKey || e.ctrlKey || e.altKey) return
      if (e.key === '/') { e.preventDefault(); setOpen(true) } else if (e.key === '?') { e.preventDefault(); setKeys(true) }
    }
    window.addEventListener('keydown', h)
    return () => window.removeEventListener('keydown', h)
  }, [])

  const ctx = useMemo(() => ({ setCommands, openPalette, theme }), [openPalette, theme])
  const base = useMemo(() => [
    { id: 'home', group: 'Go to', label: 'All datasets', desc: 'Upload, open or delete a dataset.', run: () => nav('/') },
    { id: 'guide', group: 'Go to', label: 'Guide: how InsightForge works', desc: 'The eight steps, what each one does, and a short glossary.', run: () => nav('/guide') },
    { id: 'terms', group: 'Go to', label: 'Terms and conditions', desc: 'The rules for using this service and how your data is handled.', run: () => nav('/terms') },
    ...(config?.enabled ? [{ id: 'account', group: 'Go to', label: 'Account and password', desc: 'Set or change your password, or delete your account.', run: () => nav('/account') }] : []),
    { id: 'theme', group: 'Interface', icon: theme.dark ? 'sun' : 'moon', label: theme.dark ? 'Switch to light theme' : 'Switch to dark theme', desc: 'Your choice is remembered on this device.', verb: 'Switch', run: theme.toggle },
    { id: 'keys', group: 'Interface', icon: 'command', label: 'Keyboard shortcuts', desc: 'Every shortcut in one list.', tag: '?', verb: 'Show', run: () => setKeys(true) },
    ...(config?.enabled && user ? [{ id: 'out', group: 'Interface', icon: 'back', label: 'Sign out', desc: 'Sign out on this device.', verb: 'Sign out', run: logout }] : []),
  ], [nav, theme.dark, config?.enabled, user, logout]) // eslint-disable-line react-hooks/exhaustive-deps
  const all = useMemo(() => [...Object.values(commands).flat(), ...base], [commands, base])

  return (
    <Ctx.Provider value={ctx}>
      <a href="#main" className="skip">Skip to content</a>
      {children}
      {open && <Palette items={all} onClose={() => setOpen(false)} />}
      {keys && <Modal title="Keyboard shortcuts" onClose={() => setKeys(false)}>
        <dl className="keys">
          <dt><kbd>{MOD}</kbd><kbd>K</kbd></dt><dd>Search and jump to anything</dd>
          <dt><kbd>/</kbd></dt><dd>Same, when you are not typing</dd>
          <dt><kbd>[</kbd> <kbd>]</kbd></dt><dd>Previous or next step (inside a dataset)</dd>
          <dt><kbd>?</kbd></dt><dd>Show this list</dd>
          <dt><kbd>Esc</kbd></dt><dd>Close a panel or dialog</dd>
        </dl>
      </Modal>}
    </Ctx.Provider>
  )
}

// Typed text must appear inside the label, keywords or group; a looser "letters in order" match is allowed only against the label itself.
function score(q, label, rest) {
  if (!q) return 1
  const l = label.toLowerCase()
  const at = l.indexOf(q)
  if (at >= 0) return 200 - at
  const r = rest.toLowerCase().indexOf(q)
  if (r >= 0) return 100 - Math.min(r, 90)
  if (q.length < 3) return 0
  let i = 0
  for (const ch of l) if (ch === q[i]) i += 1
  return i === q.length ? 10 : 0
}

// Bold the part of a label that matched what was typed.
function Hit({ text, q }) {
  const at = q ? text.toLowerCase().indexOf(q.toLowerCase()) : -1
  if (at < 0) return text
  return <>{text.slice(0, at)}<mark>{text.slice(at, at + q.length)}</mark>{text.slice(at + q.length)}</>
}

const GROUP_ICON = { 'Steps': 'arrow', 'Go to': 'arrow', 'Tools': 'list', 'Actions': 'command', 'Datasets': 'menu', 'Samples': 'plus', 'Versions': 'copy', 'Interface': 'sun', 'This dataset': 'menu', 'Recent': 'up' }
const RECENT = 'if_recent_cmds'
const recent = () => { try { return JSON.parse(localStorage.getItem(RECENT) || '[]') } catch { return [] } }
const remember = (id) => { try { localStorage.setItem(RECENT, JSON.stringify([id, ...recent().filter((x) => x !== id)].slice(0, 5))) } catch { /* private mode */ } }
const TABS = [['all', 'Everything'], ['nav', 'Go to'], ['do', 'Actions']]
const isNav = (it) => ['Steps', 'Go to', 'Tools', 'Datasets', 'This dataset', 'Versions'].includes(it.group)

function Palette({ items, onClose }) {
  const [q, setQ] = useState('')
  const [tab, setTab] = useState('all')
  const [at, setAt] = useState(0)
  const box = useRef(null)
  const list = useMemo(() => {
    const s = q.trim().toLowerCase()
    let pool = items.filter((it) => tab === 'all' || (tab === 'nav') === isNav(it))
    if (!s) {  // nothing typed: show what was used last, then everything
      const r = recent().map((id) => pool.find((it) => it.id === id)).filter(Boolean).map((it) => ({ ...it, group: 'Recent', _k: `r-${it.id}` }))
      return [...r, ...pool.map((it) => ({ ...it, _k: it.id }))].slice(0, 60)
    }
    return pool.map((it) => ({ it, sc: score(s, it.label, `${it.keywords || ''} ${it.group}`) })).filter((x) => x.sc > 0).sort((a, b) => b.sc - a.sc).map((x) => ({ ...x.it, _k: x.it.id })).slice(0, 40)
  }, [items, q, tab])
  useEffect(() => { setAt(0) }, [q, tab])
  useEffect(() => { box.current?.querySelector('.on')?.scrollIntoView({ block: 'nearest' }) }, [at])
  const go = (it) => { remember(it.id); onClose(); setTimeout(() => it.run(), 0) }
  function key(e) {
    if (e.key === 'Escape') onClose()
    else if (e.key === 'ArrowDown') { e.preventDefault(); setAt((a) => Math.min(a + 1, list.length - 1)) }
    else if (e.key === 'ArrowUp') { e.preventDefault(); setAt((a) => Math.max(a - 1, 0)) }
    else if (e.key === 'Tab') { e.preventDefault(); setTab((t) => TABS[(TABS.findIndex((x) => x[0] === t) + (e.shiftKey ? TABS.length - 1 : 1)) % TABS.length][0]) }
    else if (e.key === 'Enter' && list[at]) { e.preventDefault(); go(list[at]) }
  }
  const cur = list[at]
  let last = null
  return (
    <>
      <div className="scrim" style={{ zIndex: 109 }} onClick={onClose} />
      <div className="palette" role="dialog" aria-label="Search and jump">
        <div className="pal-top">
          <Icon name="search" size={18} />
          <input type="text" autoFocus placeholder="Type a step, a tool, a dataset or an action" value={q} onChange={(e) => setQ(e.target.value)} onKeyDown={key} aria-label="Search" />
          <kbd>Esc</kbd>
        </div>
        <div className="pal-tabs" role="tablist">{TABS.map(([k, label]) => <button key={k} role="tab" aria-selected={tab === k} className={tab === k ? 'on' : ''} onClick={() => setTab(k)}>{label}</button>)}
          <span className="pal-count">{list.length} result{list.length === 1 ? '' : 's'}</span></div>
        <div className="pal-body">
          <ul ref={box} className="pal-list">
            {list.length === 0 && <li className="pal-empty"><strong>Nothing matches “{q}”.</strong><span>Try a step name like “clean”, a tool like “PCA”, or an action like “download”.</span></li>}
            {list.map((it, i) => {
              const head = it.group !== last ? <li className="grp" key={`g-${it.group}-${i}`}>{it.group}</li> : null
              last = it.group
              return [head, <li key={it._k} className={`item ${i === at ? 'on' : ''}`} onMouseMove={() => setAt(i)} onClick={() => go(it)}>
                <span className="gl"><Icon name={it.icon || GROUP_ICON[it.group] || 'arrow'} size={15} /></span>
                <span className="tx"><span className="ti"><Hit text={it.label} q={q.trim()} /></span>{it.desc && <span className="de">{it.desc}</span>}</span>
                {it.tag && <span className="tag">{it.tag}</span>}</li>]
            })}
          </ul>
          <aside className="pal-preview" aria-live="polite">
            {cur ? <>
              <span className="pv-group">{cur.group === 'Recent' ? 'Recently used' : cur.group}</span>
              <h4>{cur.label}</h4>
              {cur.desc && <p>{cur.desc}</p>}
              {cur.meta && <dl className="kv">{cur.meta.map(([k, v]) => <Fragment key={k}><dt>{k}</dt><dd>{v}</dd></Fragment>)}</dl>}
              <span className="pv-go"><kbd>Enter</kbd> {cur.verb || 'Open'}</span>
            </> : <p className="muted">Pick a result to see what it does.</p>}
          </aside>
        </div>
        <div className="foot-k"><span><kbd>↑</kbd><kbd>↓</kbd> move</span><span><kbd>Enter</kbd> open</span><span><kbd>Tab</kbd> switch list</span><span><kbd>Esc</kbd> close</span></div>
      </div>
    </>
  )
}

// The bar across the top of every screen. `crumb` is the dataset name and version when inside a dataset; `extra` sits next to the search box.
export function AppBar({ crumb, extra }) {
  const { openPalette, theme } = useChrome()
  const { config, user, logout } = useAuth()
  const [menu, setMenu] = useState(false)
  const initial = (user?.name || user?.email || '?').trim()[0]
  return (
    <header className="appbar">
      <div className="appbar-in">
        <Brand />
        {crumb && <div className="crumb"><span className="sep">/</span>{crumb}</div>}
        <span className="spacer" />
        <Link to="/guide" className="barlink">Guide</Link>
        <button className="cmdk" onClick={openPalette} aria-label="Search and jump"><Icon name="search" size={14} /><span className="lbl">Search or jump to…</span><span className="k"><kbd>{MOD}</kbd><kbd>K</kbd></span></button>
        {extra}
        <button className="iconbtn" onClick={theme.toggle} aria-label={theme.dark ? 'Switch to light theme' : 'Switch to dark theme'} title="Theme"><Icon name={theme.dark ? 'sun' : 'moon'} size={16} /></button>
        {config?.enabled && user && <div className="menu-wrap">
          <button className="avatar" onClick={() => setMenu(!menu)} aria-label="Account" aria-expanded={menu}>{initial}</button>
          {menu && <><div style={{ position: 'fixed', inset: 0, zIndex: 79 }} onClick={() => setMenu(false)} />
            <div className="menu" onClick={() => setMenu(false)}>
              <div className="who"><b>{user.name}</b>{user.email}</div><hr />
              <Link to="/account">Account and password</Link>
              <Link to="/">All datasets</Link>
              <Link to="/guide">Guide</Link>
              <Link to="/terms">Terms and conditions</Link><hr />
              <button onClick={logout}>Sign out</button></div></>}
        </div>}
      </div>
    </header>
  )
}
