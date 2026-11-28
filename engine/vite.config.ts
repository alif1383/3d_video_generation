import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig, type Plugin } from 'vite';
import { createStudioApiMiddleware } from './src/cli/server.js';

const repoRoot = path.dirname(fileURLToPath(import.meta.url));

function studioApiPlugin(): Plugin {
  const middleware = createStudioApiMiddleware(repoRoot);
  return {
    name: 'frame-gen-studio-api',
    configureServer(server) {
      server.middlewares.use(middleware);
    },
    configurePreviewServer(server) {
      server.middlewares.use(middleware);
    },
  };
}

export default defineConfig({
  plugins: [studioApiPlugin()],
  server: {
    port: 5173,
    strictPort: false,
  },
  build: {
    target: 'es2022',
    outDir: 'dist',
    sourcemap: true,
  },
});
