import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// 開發時 /api 轉到 FastAPI 後端 (GUI/Backend/app.py 的 HOST:PORT)
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      "/api": "http://127.0.0.1:8000",
    },
  },
});
