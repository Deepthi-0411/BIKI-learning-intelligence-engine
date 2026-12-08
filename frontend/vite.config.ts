import path from "node:path";
import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// The dev server proxies /api/* to the FastAPI backend, so the browser only ever talks to
// one origin (no CORS change on the backend). Override the target with BIKI_BACKEND_URL.
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), "");
  const backend = env.BIKI_BACKEND_URL || "http://127.0.0.1:8000";
  const proxy = {
    "/api": {
      target: backend,
      changeOrigin: true,
      rewrite: (p: string) => p.replace(/^\/api/, ""),
      // A tutor reply can take up to the backend's request deadline (90 s by default).
      timeout: 150_000,
      proxyTimeout: 150_000,
    },
  };
  return {
    plugins: [react(), tailwindcss()],
    resolve: { alias: { "@": path.resolve(import.meta.dirname, "src") } },
    server: { port: 5173, strictPort: false, proxy },
    preview: { port: 4173, proxy },
  };
});
