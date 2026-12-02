import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    // The dev server forwards /api to FastAPI, so the browser sees one origin: no CORS locally.
    proxy: { '/api': 'http://localhost:8000' },
  },
})
