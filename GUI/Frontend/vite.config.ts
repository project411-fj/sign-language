import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// 開發時 /api 轉到 FastAPI 後端 (GUI/Backend/app.py 的 HOST:PORT)
// 注意：Vite 開發伺服器只能在本機用，絕對不要加 --host 或開放到網路上 (曾經被入侵執行任意程式碼)。
// 要給其他裝置用：npm run build，由後端直接提供網頁，再經過 Caddy 的 HTTPS 公開 (見 GUI/Caddyfile)。
export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    proxy: {
      "/api": "http://127.0.0.1:8000",
    },
  },
});
