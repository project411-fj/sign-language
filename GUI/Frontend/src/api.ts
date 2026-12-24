export type Word = [string, number];

export interface Sentence {
  start: number;          // 在原影片裡的秒數
  end: number;
  words: Word[];          // 有把握的關鍵詞
  candidates: Word[];     // 沒超過門檻、分數較高的詞 (只當參考)
  roi?: [number, number, number]; // 手語員的正方形範圍 [x1, y1, 邊長] (原畫面像素)；舊的紀錄沒有
  options: string[] | null; // Claude (或 Gemini) 造的完整句子 (只有一句；舊的歷史紀錄可能有 3 句，只顯示第一句)：words 一定用到、candidates 可用可不用 (沒有詞或造句失敗時是 null)
}

// raw：RAW 模式，完整的新聞影片 (找節目片段 → 找手語員 → ...)
// clip：片段模式，影片已經是手語員的片段，直接從抽取關鍵點開始
export type Mode = "raw" | "clip";
export const MODE_NAMES: Record<Mode, string> = { raw: "RAW", clip: "片段" };

export interface Summary {
  title: string;
  points: string[];
}

export interface TranslateResult {
  mode?: Mode;            // 舊的紀錄沒有這個欄位 (都是 RAW 模式)
  text: string;
  sentences: Sentence[];
  compose_error: string | null;  // 造句失敗的原因
  summary?: Summary | null;       // Claude (或 Gemini) 寫的重點摘要 (舊的紀錄沒有這個欄位；沒有句子或失敗時是 null)
  summary_error?: string | null;
  clips: number;          // 找到幾段手語員片段
  frames: number;
  width?: number;         // 原影片的寬高 (舊的紀錄沒有)
  height?: number;
  fps: number;
  seconds: number;
}

export interface HistoryItem {
  id: string;             // 工作編號 (job_id)
  name: string;           // 影片檔名
  time: number;           // 完成時間 (毫秒)
  video: boolean;         // 後端有沒有保存影片 (有的話用 videoUrl 播放)
  result: TranslateResult;
}

// 最近幾次的翻譯結果，存在後端，所有裝置共用
export async function fetchHistory(): Promise<HistoryItem[]> {
  const res = await fetch("/api/history");
  if (!res.ok) throw new Error(`伺服器錯誤 (${res.status})`);
  return res.json();
}

// 沒有填 API 金鑰時的錯誤訊息 (有填時是 null)
export async function fetchKeyError(): Promise<string | null> {
  const res = await fetch("/api/key");
  if (!res.ok) throw new Error(`伺服器錯誤 (${res.status})`);
  return (await res.json()).error;
}

export const videoUrl = (id: string) => `/api/videos/${id}`;

// 幫一筆紀錄 (重新) 產生重點摘要，結果也會存進後端的紀錄
export async function makeSummary(id: string): Promise<{ summary: Summary | null; summary_error: string | null }> {
  const res = await fetch(`/api/history/${id}/summary`, { method: "POST" });
  if (res.status === 405) throw new Error("後端還是舊版本，沒有摘要功能：請重新啟動後端 (python GUI/Backend/app.py)");
  const body = await res.json().catch(() => null);
  if (!res.ok || !body) throw new Error(body?.detail ?? `伺服器錯誤 (${res.status})`);
  return body;
}

export async function clearHistory(): Promise<void> {
  await fetch("/api/history", { method: "DELETE" });
}

export interface Step {
  name: string;
  progress: number;       // 0~1
}

export interface Progress {
  steps: Step[];          // 第一步是上傳，後面是後端回報的步驟
  current: number;        // 目前在第幾步
  queued: boolean;        // 後端正在處理別的影片，排隊中
}

interface Job {
  status: "queued" | "running" | "done" | "error";
  step: number;
  steps: Step[];
  result: TranslateResult | null;
  error: string | null;
}

const POLL_MS = 500;
const BACKEND_STEPS: Record<Mode, string[]> = {   // 跟 app.py 的 MODES 對應 (開始處理前先顯示，之後用後端回報的)
  raw: ["判斷節目片段", "找手語員", "抽取關鍵點", "切句與辨識", "造句"],
  clip: ["抽取關鍵點", "切句與辨識", "造句"],
};

function upload(file: File, mode: Mode, onProgress: (p: number) => void): Promise<string> {
  // fetch 拿不到上傳進度，所以用 XMLHttpRequest
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/translate");
    xhr.upload.onprogress = (e) => { if (e.lengthComputable) onProgress(e.loaded / e.total); };
    xhr.onload = () => {
      let body: { job_id?: string; detail?: string } | null = null;
      try { body = JSON.parse(xhr.responseText); } catch { /* 不是 JSON */ }
      if (xhr.status >= 200 && xhr.status < 300 && body?.job_id) resolve(body.job_id);
      else reject(new Error(body?.detail ?? `伺服器錯誤 (${xhr.status})`));
    };
    xhr.onerror = () => reject(new Error("無法連線到後端，請確認 python GUI/Backend/app.py 有在執行"));
    const form = new FormData();
    form.append("mode", mode);
    form.append("file", file);
    xhr.send(form);
  });
}

export async function translateVideo(file: File, mode: Mode, onProgress: (p: Progress) => void): Promise<string> {
  const steps: Step[] = [{ name: "上傳影片", progress: 0 }, ...BACKEND_STEPS[mode].map((name) => ({ name, progress: 0 }))];
  onProgress({ steps, current: 0, queued: false });

  const jobId = await upload(file, mode, (p) => {
    steps[0] = { ...steps[0], progress: p };
    onProgress({ steps: [...steps], current: 0, queued: false });
  });
  steps[0] = { ...steps[0], progress: 1 };

  for (;;) {
    const res = await fetch(`/api/jobs/${jobId}`).catch(() => null);
    if (!res) throw new Error("和後端的連線中斷，請確認後端是否還在執行");
    const job: Job | null = await res.json().catch(() => null);
    if (!res.ok || !job) throw new Error((job as { detail?: string } | null)?.detail ?? `伺服器錯誤 (${res.status})`);

    const all = [steps[0], ...job.steps];
    onProgress({ steps: all, current: job.step + 1, queued: job.status === "queued" });
    if (job.status === "done" && job.result) return jobId;   // 結果已經存進後端的紀錄 (fetchHistory)
    if (job.status === "error") throw new Error(job.error ?? "處理失敗");
    await new Promise((r) => setTimeout(r, POLL_MS));
  }
}
