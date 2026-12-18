import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

const backendPort = process.env.RVC_PORT || '7865';

export default defineConfig({
  plugins: [react()],
  clearScreen: false,
  server: {
    port: 1420,
    strictPort: true,
    host: '127.0.0.1',
    proxy: {
      '/api': { target: `http://127.0.0.1:${backendPort}`, changeOrigin: true },
      '/files': { target: `http://127.0.0.1:${backendPort}`, changeOrigin: true },
      '/ws': { target: `ws://127.0.0.1:${backendPort}`, ws: true },
    },
  },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    target: 'es2021',
    chunkSizeWarningLimit: 1500,
  },
});
