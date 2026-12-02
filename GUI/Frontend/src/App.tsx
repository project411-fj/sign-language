import { useEffect, useRef, useState } from "react";
import { translateVideo, type Progress, type TranslateResult } from "./api";

export default function App() {
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string>("");
  const [result, setResult] = useState<TranslateResult | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [progress, setProgress] = useState<Progress | null>(null);
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);

  function seek(t: number) {
    const v = videoRef.current;
    if (!v) return;
    v.currentTime = t;
    v.play();
  }

  // 換影片時釋放舊的預覽網址
  useEffect(() => () => { if (previewUrl) URL.revokeObjectURL(previewUrl); }, [previewUrl]);

  function choose(f: File | undefined) {
    if (!f) return;
    setFile(f);
    setPreviewUrl(URL.createObjectURL(f));
    setResult(null);
    setError("");
    setProgress(null);
  }

  async function submit() {
    if (!file) return;
    setLoading(true);
    setError("");
    setResult(null);
    setProgress(null);
    try {
      setResult(await translateVideo(file, setProgress));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }

  return (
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

      {progress && !result && (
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

      {result && (
        <section className="result">
          <h2>翻譯結果</h2>
          {result.sentences.length === 0 ? (
            <p className="text">（沒有辨識到內容）</p>
          ) : (
            <ol className="sentences">
              {result.sentences.map((s, i) => (
                <li key={i}>
                  <button className="time" onClick={() => seek(s.start)} title="跳到這一句">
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
  );
}

function fmt(t: number) {
  const m = Math.floor(t / 60);
  const s = (t - m * 60).toFixed(1).padStart(4, "0");
  return `${m}:${s}`;
}
