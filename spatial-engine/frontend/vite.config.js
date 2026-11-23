import { defineConfig } from 'vite';
import { existsSync, readdirSync } from 'node:fs';
import { resolve } from 'node:path';

// Layouts: every folder in ui/ with an index.html is a page of its own (ui/studio, ui/classic...),
// all running src/main.js. index.html at the root opens the default one; delete a folder to
// remove a layout. Pages may use __UI_LIST__ (the layouts that exist), filled in at build time.
const UIS = readdirSync(resolve(__dirname, 'ui'), { withFileTypes: true })
  .filter((d) => d.isDirectory() && existsSync(resolve(__dirname, 'ui', d.name, 'index.html')))
  .map((d) => d.name);
const uiList = { name: 'ui-list', transformIndexHtml: (html) => html.replaceAll('__UI_LIST__', JSON.stringify(UIS)) };

const api = process.env.API_PROXY_TARGET || 'http://localhost:8000';

// Cross-origin isolation lets the splat sorter share memory with its worker (faster sorting);
// 'credentialless' keeps the Google Fonts stylesheet loading. The backend sends the same headers.
const isolation = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'credentialless',
};

export default defineConfig({
  root: '.',
  plugins: [uiList],
  publicDir: 'public',
  build: {
    outDir: 'dist',
    sourcemap: false,
    chunkSizeWarningLimit: 1200,
    rollupOptions: {
      input: Object.fromEntries([['index', resolve(__dirname, 'index.html')],
        ...UIS.map((u) => [`ui-${u}`, resolve(__dirname, 'ui', u, 'index.html')])]),
      output: {
        // libraries change rarely: separate chunks stay cached across app updates
        manualChunks: { three: ['three', 'three-mesh-bvh'], splats: ['@mkkellogg/gaussian-splats-3d'] },
      },
    },
  },
  // pre-bundle on server start, not on the first page load
  optimizeDeps: {
    include: ['three', 'three-mesh-bvh', '@mkkellogg/gaussian-splats-3d',
      'three/examples/jsm/loaders/GLTFLoader.js', 'three/examples/jsm/loaders/PLYLoader.js',
      'three/examples/jsm/controls/OrbitControls.js', 'three/examples/jsm/controls/PointerLockControls.js'],
  },
  server: {
    port: 5173,
    headers: isolation,
    warmup: { clientFiles: ['./src/main.js'] },
    proxy: {
      '/api': { target: api, changeOrigin: true },
      '/scenes': { target: api, changeOrigin: true },
    },
  },
  preview: { headers: isolation },
});
