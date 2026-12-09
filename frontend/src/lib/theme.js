import { useEffect, useMemo, useState } from 'react'

// light | dark | system. The choice is remembered on this device; "system" follows the operating system.
const KEY = 'if_theme'
const read = () => { try { return localStorage.getItem(KEY) || 'system' } catch { return 'system' } }
const systemDark = () => window.matchMedia?.('(prefers-color-scheme: dark)').matches

export const resolved = (pref) => (pref === 'system' ? (systemDark() ? 'dark' : 'light') : pref)

export function applyTheme(pref = read()) {
  document.documentElement.dataset.theme = resolved(pref)
  window.dispatchEvent(new Event('if:theme'))
}

export function useTheme() {
  const [pref, setPref] = useState(read)
  useEffect(() => {
    const mq = window.matchMedia?.('(prefers-color-scheme: dark)')
    const on = () => pref === 'system' && applyTheme('system')
    mq?.addEventListener?.('change', on)
    return () => mq?.removeEventListener?.('change', on)
  }, [pref])
  const set = (p) => { try { localStorage.setItem(KEY, p) } catch { /* private mode */ } setPref(p); applyTheme(p) }
  const toggle = () => set(resolved(pref) === 'dark' ? 'light' : 'dark')
  const dark = resolved(pref) === 'dark'
  return useMemo(() => ({ pref, dark, set, toggle }), [pref, dark]) // eslint-disable-line react-hooks/exhaustive-deps
}

// Re-renders a component when the theme changes (used by charts, whose colours are set in JavaScript).
export function useIsDark() {
  const [dark, setDark] = useState(() => document.documentElement.dataset.theme === 'dark')
  useEffect(() => { const h = () => setDark(document.documentElement.dataset.theme === 'dark'); window.addEventListener('if:theme', h); return () => window.removeEventListener('if:theme', h) }, [])
  return dark
}
