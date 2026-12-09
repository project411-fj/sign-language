import { useEffect, useRef, useState } from "react";
import { clearHistory, fetchHistory, translateVideo, videoUrl, type HistoryItem, type Progress } from "./api";

// 側邊欄的近期紀錄存在後端 (GUI/Backend/history.json + videos/)，所有裝置共用，影片也能在其他裝置播放
const HISTORY_MAX = 5;            // 跟 app.py 的 HISTORY_MAX 相同
const HISTORY_POLL_MS = 5000;     // 每隔多久重新讀一次，其他裝置翻譯完的結果才會出現

export default function App() {
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string>("");
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [viewId, setViewId] = useState<string | null>(null);  // 正在看哪一筆紀錄
  const [runId, setRunId] = useState<string | null>(null);    // 目前選的影片翻譯出來的是哪一筆 (只有這筆能跳到影片時間)
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [progress, setProgress] = useState<Progress | null>(null);
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);         // 上傳區的本機影片
  const resultVideoRef = useRef<HTMLVideoElement>(null);   // 結果區的影片 (從後端播放紀錄裡的影片)

  const viewing = history.find((h) => h.id === viewId) ?? null;
  const result = viewing?.result ?? null;
  // 剛在這台裝置上傳的影片用本機預覽；其他紀錄 (包括別台裝置翻譯的) 從後端播放
  const local = viewing !== null && viewing.id === runId && previewUrl !== "";
  const remoteSrc = viewing && !local && viewing.video ? videoUrl(viewing.id) : "";
  const canSeek = local || remoteSrc !== "";

  function seek(t: number) {
    const v = local ? videoRef.current : resultVideoRef.current;
    if (!v) return;
    v.currentTime = t;
    v.play();
  }

  async function refreshHistory() {
    try {
      setHistory(await fetchHistory());
    } catch { /* 後端沒開：保留畫面上的紀錄，下次再讀 */ }
  }

  useEffect(() => {
    refreshHistory();
    const timer = setInterval(refreshHistory, HISTORY_POLL_MS);
    window.addEventListener("focus", refreshHistory);
    return () => { clearInterval(timer); window.removeEventListener("focus", refreshHistory); };
  }, []);

  // 換影片時釋放舊的預覽網址
  useEffect(() => () => { if (previewUrl) URL.revokeObjectURL(previewUrl); }, [previewUrl]);

  function choose(f: File | undefined) {
    if (!f) return;
    setFile(f);
    setPreviewUrl(URL.createObjectURL(f));
    setViewId(null);
    setRunId(null);
    setError("");
    setProgress(null);
  }

  async function submit() {
    if (!file) return;
    setLoading(true);
    setError("");
    setViewId(null);
    setProgress(null);
    try {
      const id = await translateVideo(file, setProgress);
      await refreshHistory();
      setViewId(id);
      setRunId(id);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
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
                  <span className="h-meta">{fmtDate(h.time)} · {h.result.sentences.length} 句</span>
                  <span className="h-text">{h.result.text || "（沒有辨識到內容）"}</span>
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

        <section
          className={`drop ${dragging ? "dragging" : ""}`}
          onClick={() => inputRef.current?.click()}
          onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => { e.preventDefault(); setDragging(false); choose(e.dataTransfer.files[0]); }}
        >
          <input
            ref={inputRef}
            type="file"
            accept="video/*"
            hidden
            onChange={(e) => choose(e.target.files?.[0])}
          />
          {previewUrl ? (
            <video ref={videoRef} src={previewUrl} controls onClick={(e) => e.stopPropagation()} />
          ) : (
            <div className="hint">
              <strong>點擊選擇影片</strong>，或把影片拖曳到這裡
              <span>支援 mp4、mov、webm 等格式</span>
            </div>
          )}
        </section>

        <div className="actions">
          {file && <span className="filename">{file.name}</span>}
          <button onClick={submit} disabled={!file || loading}>
            {loading ? "翻譯中…" : "開始翻譯"}
          </button>
        </div>

        {progress && (loading || error) && (
          <ol className="steps">
            {progress.steps.map((s, i) => {
              const state = i < progress.current || s.progress >= 1 ? "done"
                : i === progress.current ? (error ? "failed" : "active") : "waiting";
              return (
                <li key={s.name} className={state}>
                  <span className="name">
                    {s.name}
                    {i === progress.current && progress.queued && !error && <em>（排隊中，等前一支影片處理完）</em>}
                  </span>
                  <div className="bar"><div style={{ width: `${Math.round(s.progress * 100)}%` }} /></div>
                  <span className="pct">{state === "done" ? "完成" : `${Math.round(s.progress * 100)}%`}</span>
                </li>
              );
            })}
          </ol>
        )}
        {error && <div className="error">{error}</div>}

        {viewing && result && (
          <section className="result">
            <h2>翻譯結果{viewing.id !== runId && `：${viewing.name}（${fmtDate(viewing.time)}）`}</h2>
            {remoteSrc && <video key={viewing.id} ref={resultVideoRef} src={remoteSrc} controls className="player" />}
            {!canSeek && <p className="note">這筆紀錄沒有保存影片，無法跳到該句的時間。</p>}
            {result.sentences.length === 0 ? (
              <p className="text">（沒有辨識到內容）</p>
            ) : (
              <ol className="sentences">
                {result.sentences.map((s, i) => (
                  <li key={i}>
                    <button className="time" onClick={() => seek(s.start)} disabled={!canSeek}
                      title={canSeek ? "跳到這一句" : undefined}>
                      {fmt(s.start)} – {fmt(s.end)}
                    </button>
                    <div>
                      <div className="words">
                        {s.words.length
                          ? s.words.map(([w, p]) => <span key={w} className="word" title={`分數 ${p}`}>{w}</span>)
                          : <span className="none">沒有把握的詞</span>}
                      </div>
                      <div className="sentence">
                        <span className="label">完整句子（可能的 3 種意思）</span>
                        {s.options?.length ? (
                          <ol>{s.options.map((o, j) => <li key={j}>{o}</li>)}</ol>
                        ) : (
                          <span className="none">
                            {s.words.length || s.candidates.length ? "（沒有產生句子）" : "（沒有辨識到詞，無法造句）"}
                          </span>
                        )}
                      </div>
                      {s.candidates.length > 0 && (
                        <div className="candidates">其他可能：{s.candidates.map(([w]) => w).join("、")}</div>
                      )}
                    </div>
                  </li>
                ))}
              </ol>
            )}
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
