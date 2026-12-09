import React from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter } from 'react-router-dom'
import '@fontsource-variable/schibsted-grotesk'
import '@fontsource-variable/jetbrains-mono'
import App from './App'
import ErrorBoundary from './components/ErrorBoundary'
import { AuthProvider } from './auth'
import './styles.css'
import { applyTheme } from './lib/theme'

applyTheme()
createRoot(document.getElementById('root')).render(<React.StrictMode><BrowserRouter><AuthProvider><ErrorBoundary><App /></ErrorBoundary></AuthProvider></BrowserRouter></React.StrictMode>)
