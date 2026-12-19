import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

import { fileURLToPath } from 'node:url'

export default defineConfig(({ mode }) => ({
  base: mode === 'pages' ? './' : '/',
  build: { outDir: mode === 'pages' ? 'dist/pages' : 'dist' },
  resolve: {
    alias: {
      '@app': fileURLToPath(new URL(mode === 'pages' ? './src/PagesApp.jsx' : './src/App.jsx', import.meta.url)),
    },
  },
  plugins: [react()],
  server: {
    proxy: {
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
        rewrite: path => path.replace(/^\/api/, '')
      }
    }
  }
}))
