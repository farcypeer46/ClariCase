import { defineConfig } from "vite";
export default defineConfig({
  server: {
    host: "127.0.0.1",
    port: 5173,
    strictPort: true,
    proxy: { "/api": { target: "http://127.0.0.1:8100", changeOrigin: true } },
  },
  preview: { host: "127.0.0.1", port: 5173 },
  build: {
    rollupOptions: { output: { manualChunks: { spatial: ["three"] } } },
  },
});
