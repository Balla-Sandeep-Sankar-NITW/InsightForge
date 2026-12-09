import { useState } from 'react'
import { api } from '../api'
import { useAuth, PasswordField } from '../auth'
import { AppBar } from '../components/Chrome'
import { Button, Notice } from '../components/ui'

// Account settings: set or change the password, sign out, delete the account.
export default function Account() {
  const { user, config, logout, deleteAccount, updateUser } = useAuth()
  const [current, setCurrent] = useState('')
  const [pw, setPw] = useState('')
  const [pw2, setPw2] = useState('')
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState(null)
  const [typed, setTyped] = useState('')
  const [delBusy, setDelBusy] = useState(false)
  const min = config?.min_password_length || 8
  const has = user?.has_password
  const mismatch = pw2 && pw !== pw2

  async function save(e) {
    e.preventDefault(); setBusy(true); setMsg(null)
    try {
      await api.post('/api/auth/change-password', { current, password: pw })
      updateUser({ has_password: true }); setCurrent(''); setPw(''); setPw2('')
      setMsg({ kind: 'ok', text: has ? 'Password changed. You were signed out on your other devices.' : 'Password set. You can now sign in with your email and password.' })
    } catch (x) { setMsg({ kind: 'bad', text: x.message }) } finally { setBusy(false) }
  }
  async function remove() { setDelBusy(true); try { await deleteAccount() } catch (x) { setMsg({ kind: 'bad', text: x.message }); setDelBusy(false) } }

  return (
    <>
      <AppBar crumb={<span style={{ color: 'var(--ink)', fontWeight: 600 }}>Account</span>} />
      <main id="main" className="stage" style={{ maxWidth: 760 }}>
        <div className="page-head"><div><h1 className="page-title">Account</h1><p className="lead">Your sign-in details. Datasets, models and reports belong to this account and nobody else can open them.</p></div></div>
        {!config?.enabled ? <Notice kind="info">Sign-in is turned off on this server, so there is no account to manage.</Notice> : <>
          <div className="card"><div className="card-h"><h3>Profile</h3></div><div className="card-b"><dl className="kv"><dt>Name</dt><dd>{user.name}</dd><dt>Email</dt><dd className="mono">{user.email}</dd><dt>Sign-in</dt><dd>{has ? 'Email and password' : 'Emailed code only. Add a password below to skip the email step.'}</dd></dl></div></div>

          <div className="card mt"><div className="card-h"><h3>{has ? 'Change password' : 'Set a password'}</h3></div>
            <form className="card-b col" style={{ gap: 14, maxWidth: 420 }} onSubmit={save}>
              {has && <PasswordField label="Current password" value={current} onChange={setCurrent} autoComplete="current-password" />}
              <PasswordField label="New password" value={pw} onChange={setPw} autoComplete="new-password" meter={min} />
              <PasswordField label="Repeat new password" value={pw2} onChange={setPw2} autoComplete="new-password" />
              {mismatch && <div className="small" style={{ color: 'var(--bad)' }}>The two passwords are different.</div>}
              {msg && <Notice kind={msg.kind}>{msg.text}</Notice>}
              <div><Button variant="primary" type="submit" disabled={busy || pw.length < min || pw !== pw2 || (has && !current)}>{busy ? 'Saving…' : has ? 'Change password' : 'Set password'}</Button></div>
            </form></div>

          <div className="card mt"><div className="card-h"><h3>Session</h3></div><div className="card-b row between"><span className="muted">Sign out on this device.</span><Button onClick={logout}>Sign out</Button></div></div>

          <div className="card mt" style={{ borderColor: 'var(--bad-line)' }}><div className="card-h"><h3 style={{ color: 'var(--bad)' }}>Delete account</h3></div>
            <div className="card-b col"><p className="small" style={{ margin: 0 }}>This permanently deletes your account and every dataset, model and report in it. To confirm, type your email address.</p>
              <div className="row" style={{ maxWidth: 480 }}><input type="text" placeholder={user.email} value={typed} onChange={(e) => setTyped(e.target.value)} aria-label="Type your email to confirm" /><Button variant="danger solid" disabled={typed.trim().toLowerCase() !== user.email.toLowerCase() || delBusy} onClick={remove}>{delBusy ? 'Deleting…' : 'Delete everything'}</Button></div></div></div>
        </>}
      </main>
    </>
  )
}
