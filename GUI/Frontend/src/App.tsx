import { useEffect, useRef, useState } from "react";
import {
  clearHistory, fetchHistory, fetchKeyError, makeSummary, MODE_NAMES, translateVideo, videoUrl,
  type HistoryItem, type Mode, type Progress, type Sentence, type TranslateResult,
} from "./api";

// 側邊欄的近期紀錄存在後端 (GUI/Backend/history.json + videos/)，所有裝置共用，影片也能在其他裝置播放
const HISTORY_MAX = 10;           // 跟 app.py 的 HISTORY_MAX 相同
const HISTORY_POLL_MS = 5000;     // 每隔多久重新讀一次，其他裝置翻譯完的結果才會出現

type View = "replay" | "summary";   // 結果區：影片回放 / AI 摘要
const VIEW_NAMES: Record<View, string> = { replay: "影片回放", summary: "AI 摘要" };

// 上傳清單裡的一支影片
interface Upload {
  key: number;
  file: File;
  url: string;                    // 本機影片的網址 (後端沒保存影片時，回放用它)
  thumb: string | null;           // 縮圖 (null = 產生中，"" = 做不出縮圖)
  status: "waiting" | "running" | "done" | "error";
  progress: Progress | null;
  error: string;
  jobId: string | null;           // 翻譯完成後的紀錄編號
}

let nextKey = 1;

export default function App() {
  const [uploads, setUploads] = useState<Upload[]>([]);
  const [mode, setMode] = useState<Mode>("raw");
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [viewId, setViewId] = useState<string | null>(null);  // 正在看哪一筆紀錄
  const [loading, setLoading] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [view, setView] = useState<View>("replay");
  const [playing, setPlaying] = useState<number | null>(null);   // 影片回放：正在播哪一句
  const [keyError, setKeyError] = useState<string | null>(null);   // 沒有填 API 金鑰
  const inputRef = useRef<HTMLInputElement>(null);
  const uploadsRef = useRef<Upload[]>([]);     // 給 unmount 時釋放網址用
  uploadsRef.current = uploads;

  const viewing = history.find((h) => h.id === viewId) ?? null;
  const result = viewing?.result ?? null;
  const mine = uploads.find((u) => u.jobId !== null && u.jobId === viewId) ?? null;   // 這次在這台裝置上傳的
  // 後端有保存影片就從後端播放；沒有的話，這次上傳的影片用本機的檔案
  const src = viewing?.video ? videoUrl(viewing.id) : mine?.url ?? "";
  // 在看之前的紀錄 (不是這次上傳的影片)：不顯示上傳區，只顯示紀錄
  const browsing = viewing !== null && mine === null;
  const running = uploads.find((u) => u.status === "running") ?? null;
  const pending = uploads.filter((u) => u.status === "waiting" || u.status === "error").length;

  // 換一筆紀錄時，收起正在播的句子
  useEffect(() => setPlaying(null), [viewId]);

  async function refreshHistory() {
    try {
      setHistory(await fetchHistory());
    } catch { /* 後端沒開：保留畫面上的紀錄，下次再讀 */ }
  }

  useEffect(() => {
    refreshHistory();
    const timer = setInterval(refreshHistory, HISTORY_POLL_MS);
    window.addEventListener("focus", refreshHistory);
    return () => {
      clearInterval(timer);
      window.removeEventListener("focus", refreshHistory);
      uploadsRef.current.forEach((u) => URL.revokeObjectURL(u.url));
    };
  }, []);

  // 網頁開著時跟後端保持連線：所有網頁都關掉後，後端會自動結束 (見 app.py 的 exit_when_unused)
  useEffect(() => {
    const alive = new EventSource("/api/alive");
    return () => alive.close();
  }, []);

  // 打開網頁、切回這個視窗時檢查有沒有填金鑰 (填好後不用重新啟動，錯誤就會消失)
  useEffect(() => {
    const check = () => { fetchKeyError().then(setKeyError).catch(() => { /* 後端沒開 */ }); };
    check();
    window.addEventListener("focus", check);
    return () => window.removeEventListener("focus", check);
  }, []);

  function update(key: number, patch: Partial<Upload>) {
    setUploads((list) => list.map((u) => (u.key === key ? { ...u, ...patch } : u)));
  }

  function add(files: FileList | null | undefined) {
    const videos = Array.from(files ?? []).filter((f) => f.type.startsWith("video/") || !f.type);
    if (!videos.length) return;
    const added: Upload[] = videos.map((file) => ({
      key: nextKey++, file, url: URL.createObjectURL(file), thumb: null,
      status: "waiting", progress: null, error: "", jobId: null,
    }));
    setUploads((list) => [...list, ...added]);
    for (const u of added) makeThumbnail(u.url).then((thumb) => update(u.key, { thumb }));
  }

  function remove(key: number) {
    const u = uploads.find((x) => x.key === key);
    if (!u || u.status === "running") return;
    URL.revokeObjectURL(u.url);
    setUploads((list) => list.filter((x) => x.key !== key));
    if (u.jobId && u.jobId === viewId) setViewId(null);
  }

  function clearUploads() {
    uploads.forEach((u) => URL.revokeObjectURL(u.url));
    setUploads([]);
    if (mine) setViewId(null);
  }

  // 一支一支依序翻譯 (後端同一時間也只處理一支)，失敗的跳過、繼續下一支
  async function submit() {
    const queue = uploads.filter((u) => u.status === "waiting" || u.status === "error");
    if (!queue.length) return;
    setLoading(true);
    for (const u of queue) {
      update(u.key, { status: "running", progress: null, error: "" });
      try {
        const id = await translateVideo(u.file, mode, (progress) => update(u.key, { progress }));
        await refreshHistory();
        update(u.key, { status: "done", jobId: id });
        setViewId(id);                 // 顯示剛翻譯完的這支
      } catch (e) {
        update(u.key, { status: "error", error: e instanceof Error ? e.message : String(e) });
      }
    }
    setLoading(false);
  }

  async function clearAll() {
    if (!window.confirm("清除所有裝置上的翻譯紀錄？")) return;
    await clearHistory();
    setViewId(null);
    await refreshHistory();
  }

  return (
    <div className="layout">
      <aside className="sidebar">
        <div className="sidebar-head">
          <h2>最近 {HISTORY_MAX} 次</h2>
          {history.length > 0 && <button className="link" onClick={clearAll}>清除</button>}
        </div>
        {history.length === 0 ? (
          <p className="none">還沒有翻譯紀錄</p>
        ) : (
          <ul className="history">
            {history.map((h) => (
              <li key={h.id}>
                <button className={h.id === viewId ? "active" : ""} onClick={() => setViewId(h.id)}>
                  <span className="h-name" title={h.name}>{h.name}</span>
                  <span className="h-meta">
                    {fmtDate(h.time)} · {MODE_NAMES[h.result.mode ?? "raw"]} · {h.result.sentences.length} 句
                  </span>
                  <span className="h-text">{preview(h)}</span>
                </button>
              </li>
            ))}
          </ul>
        )}
      </aside>

      <main className="page">
        <header>
          <h1>手語翻譯</h1>
          <p className="sub">上傳新聞影片，系統會找出畫面裡的手語員，逐句辨識手語關鍵詞</p>
        </header>

        {keyError && <p className="error key-error" role="alert">{keyError}。目前只能辨識關鍵詞。</p>}

        {browsing ? (
          <div className="back">
            <button className="secondary" onClick={() => setViewId(null)}>
              ← 回到上傳{loading && "（翻譯中…）"}
            </button>
          </div>
        ) : (<>
        <div className="modes" role="radiogroup" aria-label="模式">
          {(Object.keys(MODE_NAMES) as Mode[]).map((m) => (
            <button key={m} role="radio" aria-checked={mode === m} className={mode === m ? "active" : ""}
              onClick={() => setMode(m)} disabled={loading}>
              {MODE_NAMES[m]}模式
            </button>
          ))}
          <span className="mode-hint">
            {mode === "raw"
              ? "完整的新聞影片：先找出目標節目的片段和手語員，再辨識"
              : "已經裁好的手語員片段：省略找手語員，直接從抽取關鍵點開始"}
          </span>
        </div>

        <section
          className={`drop ${dragging ? "dragging" : ""} ${uploads.length ? "has-files" : ""}`}
          onClick={() => inputRef.current?.click()}
          onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => { e.preventDefault(); setDragging(false); add(e.dataTransfer.files); }}
        >
          <input
            ref={inputRef}
            type="file"
            accept="video/*"
            multiple
            hidden
            onChange={(e) => { add(e.target.files); e.target.value = ""; }}
          />
          {uploads.length ? (
            <div className="uploads">
              {uploads.map((u) => (
                <div key={u.key} className={`upload ${u.status} ${u.jobId && u.jobId === viewId ? "active" : ""}`}
                  onClick={(e) => { e.stopPropagation(); if (u.jobId) setViewId(u.jobId); }}
                  title={u.jobId ? "查看翻譯結果" : u.file.name}>
                  <div className="u-thumb">
                    {u.thumb ? <img src={u.thumb} alt="" />
                      : <span>{u.thumb === null ? "產生縮圖中…" : "無法產生縮圖"}</span>}
                    {u.status !== "running" && (
                      <button className="u-remove" aria-label="移除" title="移除"
                        onClick={(e) => { e.stopPropagation(); remove(u.key); }}>×</button>
                    )}
                  </div>
                  <span className="u-name">{u.file.name}</span>
                  <span className="u-status">{statusText(u)}</span>
                </div>
              ))}
              <div className="upload add">
                <div className="u-thumb"><span>＋ 加入影片</span></div>
              </div>
            </div>
          ) : (
            <div className="hint">
              <strong>點擊選擇影片</strong>，或把影片拖曳到這裡（可以一次選好幾支）
              <span>支援 mp4、mov、webm 等格式</span>
            </div>
          )}
        </section>

        <div className="actions">
          {uploads.length > 0 && (
            <span className="filename">
              共 {uploads.length} 支，完成 {uploads.filter((u) => u.status === "done").length} 支
            </span>
          )}
          {uploads.length > 0 && !loading && <button className="secondary" onClick={clearUploads}>清空</button>}
          <button onClick={submit} disabled={!pending || loading}>
            {loading ? "翻譯中…" : pending > 1 ? `開始翻譯（${pending} 支）` : "開始翻譯"}
          </button>
        </div>

        {running?.progress && (
          <>
            <p className="now">正在翻譯：{running.file.name}</p>
            <ol className="steps">
              {running.progress.steps.map((s, i) => {
                const p = running.progress!;
                const state = i < p.current || s.progress >= 1 ? "done" : i === p.current ? "active" : "waiting";
                return (
                  <li key={s.name} className={state}>
                    <span className="name">
                      {s.name}
                      {i === p.current && p.queued && <em>（排隊中，等前一支影片處理完）</em>}
                    </span>
                    <div className="bar"><div style={{ width: `${Math.round(s.progress * 100)}%` }} /></div>
                    <span className="pct">{state === "done" ? "完成" : `${Math.round(s.progress * 100)}%`}</span>
                  </li>
                );
              })}
            </ol>
          </>
        )}
        {uploads.filter((u) => u.status === "error").map((u) => (
          <div key={u.key} className="error">{u.file.name}：{u.error}</div>
        ))}
        </>)}

        {viewing && result && (
          <section className="result">
            <h2>翻譯結果{browsing && `：${viewing.name}（${fmtDate(viewing.time)}）`}</h2>
            <div className="tabs" role="tablist">
              {(Object.keys(VIEW_NAMES) as View[]).map((v) => (
                <button key={v} role="tab" aria-selected={view === v} className={view === v ? "active" : ""}
                  onClick={() => setView(v)}>
                  {VIEW_NAMES[v]}
                </button>
              ))}
            </div>

            {view === "summary" ? (
              <SummaryView key={viewing.id} id={viewing.id} result={result} onSaved={refreshHistory} />
            ) : result.sentences.length === 0 ? (
              <p className="text">（沒有辨識到內容）</p>
            ) : (<>
              {!src && <p className="note">這筆紀錄沒有保存影片，無法回放。</p>}
              <ol className="sentences">
                {result.sentences.map((s, i) => (
                  <li key={i} className={playing === i ? "playing" : ""}>
                    <div className="row">
                      <button className="time" onClick={() => setPlaying(playing === i ? null : i)} disabled={!src}
                        title={src ? (playing === i ? "收起這一句的影片" : "播放這一句的影片") : undefined}>
                        {playing === i ? "▼ " : "▶ "}{fmt(s.start)} – {fmt(s.end)}
                      </button>
                      <div className="body">
                        <div className="words">
                          <span className="label">模型辨識的詞</span>
                          {s.words.length === 0 && s.candidates.length === 0 && <span className="none">（沒有）</span>}
                          {s.words.map(([w, p]) => (
                            <span key={w} className="chip" title={`有把握 · 分數 ${p.toFixed(2)}`}>{w}</span>
                          ))}
                          {s.candidates.map(([w, p]) => (
                            <span key={w} className="chip maybe" title={`其他可能 · 分數 ${p.toFixed(2)}`}>{w}</span>
                          ))}
                        </div>
                        <div className="sentence">
                          <span className="label">完整句子</span>
                          {s.options?.length ? (
                            <p>{s.options[0]}</p>
                          ) : (
                            <span className="none">
                              {s.words.length || s.candidates.length ? "（沒有產生句子）" : "（沒有辨識到詞，無法造句）"}
                            </span>
                          )}
                        </div>
                      </div>
                    </div>
                    {playing === i && src && (
                      <ClipPlayer key={`${viewing.id}-${i}`} src={src} sentence={s}
                        width={result.width} height={result.height} />
                    )}
                  </li>
                ))}
              </ol>
            </>)}
            {result.compose_error && <div className="error">{result.compose_error}</div>}
            <p className="meta">
              {result.clips} 段手語員片段 · {result.sentences.length} 句 · {result.frames} 格 · {result.fps} fps · 處理 {result.seconds} 秒
            </p>
          </section>
        )}
      </main>
    </div>
  );
}

// 只播放一句的區間 (start ~ end)，到結尾自動停下；有 roi 時只顯示手語員那一塊 (正方形)
function ClipPlayer({ src, sentence, width, height }: {
  src: string; sentence: Sentence; width?: number; height?: number;
}) {
  const ref = useRef<HTMLVideoElement>(null);
  const [ended, setEnded] = useState(false);
  const [paused, setPaused] = useState(true);
  const { start, end, roi } = sentence;

  function replay() {
    const v = ref.current;
    if (!v) return;
    v.currentTime = start;
    setEnded(false);
    v.play().catch(() => setPaused(true));
  }

  function toggle() {
    const v = ref.current;
    if (!v) return;
    if (ended) replay();
    else if (v.paused) v.play().catch(() => {});
    else v.pause();
  }

  // 每一畫面檢查有沒有播到這一句的結尾 (timeupdate 一秒只有幾次，會多播一小段)
  useEffect(() => {
    let id = 0;
    const tick = () => {
      const v = ref.current;
      if (v && !v.paused && v.currentTime >= end) {
        v.pause();
        v.currentTime = end;
        setEnded(true);
      }
      id = requestAnimationFrame(tick);
    };
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [end]);

  // 有裁切範圍 → 正方形的框，影片放大並平移，讓 roi 剛好填滿框 (百分比都相對於框的邊長)
  const crop = roi && width && height;
  const style = crop ? {
    width: `${(width / roi[2]) * 100}%`,
    left: `${(-roi[0] / roi[2]) * 100}%`,
    top: `${(-roi[1] / roi[2]) * 100}%`,
  } : undefined;

  return (
    <div className="clip">
      <div className={crop ? "frame square" : "frame"} onClick={toggle}>
        <video ref={ref} src={src} style={style} muted playsInline preload="auto"
          onLoadedMetadata={replay} onPlay={() => setPaused(false)} onPause={() => setPaused(true)} />
        {(paused || ended) && <span className="overlay">{ended ? "↻ 重播" : "▶"}</span>}
      </div>
      <div className="clip-bar">
        <span>{fmt(start)} – {fmt(end)}{crop ? " · 只顯示手語員" : ""}</span>
        <button className="link" onClick={replay}>從頭播放</button>
      </div>
    </div>
  );
}

// AI 摘要：Claude (或 Gemini) 依造好的句子另外寫的重點摘要 (標題 + 幾點重點)。
// 舊的紀錄沒有摘要、或上次失敗時，可以按按鈕 (重新) 產生
function SummaryView({ id, result, onSaved }: { id: string; result: TranslateResult; onSaved: () => Promise<void> }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const summary = result.summary;
  const hasSentences = result.sentences.some((s) => s.options?.length);

  async function generate() {
    setBusy(true);
    setError("");
    try {
      const r = await makeSummary(id);
      if (r.summary_error) setError(r.summary_error);
      await onSaved();          // 重新讀紀錄，摘要就會出現
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  if (!hasSentences) {
    return <p className="none">{result.sentences.length ? "（沒有產生句子，無法摘要）" : "（沒有辨識到內容）"}</p>;
  }
  const failed = Boolean(error || (!summary && result.summary_error));   // 詳細原因只印在後端的終端機
  return (
    <div className="summary">
      {summary ? (<>
        <h3>{summary.title}</h3>
        <ul>{summary.points.map((p, i) => <li key={i}>{p}</li>)}</ul>
      </>) : (
        <p className="none">{busy ? "正在產生摘要…" : failed ? "" : "這筆紀錄還沒有摘要。"}</p>
      )}
      {failed && <div className="error">失敗</div>}
      <button className={summary ? "link" : ""} onClick={generate} disabled={busy}>
        {busy ? "產生中…" : summary ? "重新產生摘要" : "產生摘要"}
      </button>
    </div>
  );
}

function statusText(u: Upload) {
  if (u.status === "waiting") return "等待翻譯";
  if (u.status === "error") return "失敗 (可以重試)";
  if (u.status === "done") return "完成 · 點擊查看";
  const p = u.progress;
  if (!p) return "準備中…";
  const step = p.steps[p.current];
  return p.queued ? "排隊中…" : `${step?.name ?? ""} ${Math.round((step?.progress ?? 0) * 100)}%`;
}

// 影片 10% 的位置 (最多第 3 秒) 取一格畫面 → JPEG 的 data URL；讀不到時回傳 ""
function makeThumbnail(url: string): Promise<string> {
  return new Promise((resolve) => {
    const v = document.createElement("video");
    v.muted = true;
    v.preload = "auto";
    v.playsInline = true;
    const done = (t: string) => { v.removeAttribute("src"); v.load(); resolve(t); };
    v.onloadedmetadata = () => { v.currentTime = Math.min(3, (v.duration || 0) * 0.1); };
    v.onseeked = () => {
      const scale = Math.min(1, 960 / (v.videoWidth || 960));
      const c = document.createElement("canvas");
      c.width = Math.round(v.videoWidth * scale);
      c.height = Math.round(v.videoHeight * scale);
      const ctx = c.getContext("2d");
      if (!ctx || !c.width || !c.height) return done("");
      ctx.drawImage(v, 0, 0, c.width, c.height);
      done(c.toDataURL("image/jpeg", 0.85));
    };
    v.onerror = () => done("");
    v.src = url;
  });
}

// 側邊欄的預覽：第一句有造出來的完整句子
function preview(h: HistoryItem) {
  const first = h.result.sentences.find((s) => s.options?.length)?.options?.[0];
  return first ?? (h.result.sentences.length ? "（沒有產生句子）" : "（沒有辨識到內容）");
}

function fmt(t: number) {
  const m = Math.floor(t / 60);
  const s = (t - m * 60).toFixed(1).padStart(4, "0");
  return `${m}:${s}`;
}

function fmtDate(ms: number) {
  const d = new Date(ms);
  const p = (n: number) => String(n).padStart(2, "0");
  return `${p(d.getMonth() + 1)}/${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`;
}
