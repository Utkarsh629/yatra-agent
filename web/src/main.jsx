import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
// Self-hosted fonts. Rozha One: latin + devanagari (the wordmark's यात्रा); Inter: weight axis.
import '@fontsource/rozha-one/latin-400.css'
import '@fontsource/rozha-one/devanagari-400.css'
import '@fontsource-variable/inter/wght.css'
import './index.css'
import App from './App.jsx'

createRoot(document.getElementById('root')).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
