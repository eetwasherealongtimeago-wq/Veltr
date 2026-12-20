import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The production build is served by the Veltr backend (veltr/web/dist).
// In development, run `python -m veltr serve --port 8765` and `npm run dev`.
export default defineConfig({
  plugins: [react()],
  build: {
    outDir: "../veltr/web/dist",
    emptyOutDir: true,
    chunkSizeWarningLimit: 1500,
  },
  server: {
    port: 5173,
    proxy: {
      "/api": { target: "http://127.0.0.1:8765", ws: true, changeOrigin: false },
    },
  },
});
