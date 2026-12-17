import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The API serves the built files under a strict CSP (script-src 'self', style-src 'self'),
// so the build must not emit any inline script or style.
export default defineConfig({
  plugins: [react()],
  build: {
    outDir: "dist",
    emptyOutDir: true,
    modulePreload: { polyfill: false },
    assetsInlineLimit: 0,
    sourcemap: false,
  },
  server: {
    // npm run dev: the page on :5173, API calls forwarded to the API on :8000
    proxy: { "/v1": "http://127.0.0.1:8000" },
  },
});
