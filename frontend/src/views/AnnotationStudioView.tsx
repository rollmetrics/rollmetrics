import { useCallback, useEffect, useRef, useState } from "react";
import { api, withAuthUrl } from "../api";

interface AnnotationMoment {
  video_sec: number;
  label: string;
}

interface StampedEvent {
  video_sec: number;
  athlete: "A" | "B";
  pts_delta: number;
  adv_delta: number;
  pen_delta: number;
  label: string;
}

interface AnnotationItem {
  match_id: string;
  queue: string;
  title: string;
  event_name: string;
  belt: string;
  uniform: string;
  youtube_url: string;
  start_sec: number;
  end_sec: number;
  athlete_a_appearance: string;
  athlete_b_appearance: string;
  pts_a: number;
  adv_a: number;
  pen_a: number;
  pts_b: number;
  adv_b: number;
  pen_b: number;
  winner: string;
  method: string;
  notes: string;
  moments: AnnotationMoment[];
  human_annotated: boolean;
  source_badge: string;
  athlete_a_name?: string;
  athlete_b_name?: string;
  clock_at_end?: string;
  web_hint?: string;
  triangulation_status?: string;
}

function isZeroClock(clockStr?: string): boolean {
  const s = (clockStr || "").trim();
  return s.length > 0 && /^0*:0*0?$/.test(s);
}

function fmtTime(sec: number): string {
  const s = Math.max(0, Math.round(sec));
  const m = Math.floor(s / 60);
  return `${m}:${String(s % 60).padStart(2, "0")}`;
}

function extractYoutubeId(url: string, matchId: string): string {
  const m = url.match(/(?:v=|youtu\.be\/)([A-Za-z0-9_-]{11})/);
  if (m) return m[1];
  const stripped = matchId.replace(/^(ibjjf|flograppling|youtube-colo)-/, "");
  return stripped.length === 11 ? stripped : "";
}

function suggestWinnerAndMethod(
  pa: number,
  aa: number,
  pena: number,
  pb: number,
  ab: number,
  penb: number,
  curWinner: string,
  curMethod: string,
): { winner: string; method: string } {
  if (curMethod === "submission" || curMethod === "dq") {
    return { winner: curWinner || "A", method: curMethod };
  }
  if (pa !== pb) return { winner: pa > pb ? "A" : "B", method: "points" };
  if (aa !== ab) return { winner: aa > ab ? "A" : "B", method: "advantages" };
  if (pena !== penb) return { winner: pena < penb ? "A" : "B", method: "penalties" };
  return { winner: curWinner || "A", method: curMethod || "referee_decision" };
}

export function AnnotationStudioView({ onBack }: { onBack: () => void }) {
  const [queue, setQueue] = useState<"scoreboard_ocr" | "matside" | "heldout">(() => {
    if (typeof window !== "undefined") {
      const p = new URLSearchParams(window.location.search).get("tab");
      if (p === "ocr" || p === "scoreboard_ocr") return "scoreboard_ocr";
      if (p === "heldout") return "heldout";
    }
    return "matside";
  });
  const [showCardVideo, setShowCardVideo] = useState<boolean>(false);
  const [showAppearanceChips, setShowAppearanceChips] = useState<boolean>(false);
  const [items, setItems] = useState<AnnotationItem[]>([]);
  const [completed, setCompleted] = useState<number>(0);
  const [idx, setIdx] = useState<number>(0);
  const [loading, setLoading] = useState<boolean>(true);
  const [saving, setSaving] = useState<boolean>(false);
  const [toast, setToast] = useState<string>("");
  const [error, setError] = useState<string>("");

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [useYoutubeEmbed, setUseYoutubeEmbed] = useState<boolean>(false);
  const [ytStartSec, setYtStartSec] = useState<number>(0);
  const [speed, setSpeed] = useState<number>(1.0);
  const [curTime, setCurTime] = useState<number>(0);

  const [appA, setAppA] = useState<string>("");
  const [appB, setAppB] = useState<string>("");
  const [ptsA, setPtsA] = useState<number>(0);
  const [advA, setAdvA] = useState<number>(0);
  const [penA, setPenA] = useState<number>(0);
  const [ptsB, setPtsB] = useState<number>(0);
  const [advB, setAdvB] = useState<number>(0);
  const [penB, setPenB] = useState<number>(0);
  const [winner, setWinner] = useState<string>("A");
  const [method, setMethod] = useState<string>("points");
  const [notes, setNotes] = useState<string>("");
  const [stamped, setStamped] = useState<StampedEvent[]>([]);

  const hydrateItem = useCallback((it: AnnotationItem | undefined) => {
    if (!it) return;
    setAppA(it.athlete_a_appearance);
    setAppB(it.athlete_b_appearance);
    setPtsA(it.pts_a);
    setAdvA(it.adv_a);
    setPenA(it.pen_a);
    setPtsB(it.pts_b);
    setAdvB(it.adv_b);
    setPenB(it.pen_b);
    setWinner(it.winner || "A");
    setMethod(it.method || "points");
    setNotes(it.notes || "");
    setStamped([]);
    setYtStartSec(Math.max(0, Math.round(it.start_sec)));
    setCurTime(Math.max(0, it.start_sec));
  }, []);

  const loadQueue = useCallback(
    async (targetQueue: "scoreboard_ocr" | "matside" | "heldout", keepIndex = false) => {
      setLoading(true);
      setError("");
      setShowCardVideo(false);
      try {
        const res = await api.getAdminAnnotationQueue(targetQueue);
        setItems(res.items);
        setCompleted(res.completed);
        let nextIdx = keepIndex ? idx : res.items.findIndex((x) => !x.human_annotated);
        if (nextIdx < 0 || nextIdx >= res.items.length) nextIdx = 0;
        setIdx(nextIdx);
        hydrateItem(res.items[nextIdx]);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to load annotation queue.");
      } finally {
        setLoading(false);
      }
    },
    [hydrateItem, idx],
  );

  useEffect(() => {
    void loadQueue(queue, false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [queue]);

  const active = items[idx];

  const selectMatch = (newIdx: number) => {
    if (newIdx < 0 || newIdx >= items.length) return;
    setIdx(newIdx);
    hydrateItem(items[newIdx]);
    setToast("");
  };

  const seekTo = (sec: number, autoPlay = true) => {
    const clamped = Math.max(0, sec);
    setCurTime(clamped);
    if (useYoutubeEmbed) {
      setYtStartSec(Math.round(clamped));
      return;
    }
    const v = videoRef.current;
    if (!v) return;
    v.currentTime = clamped;
    if (autoPlay) {
      void v.play().catch(() => {});
    }
  };

  const changeRate = (r: number) => {
    setSpeed(r);
    if (videoRef.current) {
      videoRef.current.playbackRate = r;
    }
  };

  const bumpScore = (
    side: "A" | "B",
    field: "pts" | "adv" | "pen",
    delta: number,
    stampAtVideo = false,
  ) => {
    const nextPa = side === "A" && field === "pts" ? Math.max(0, ptsA + delta) : ptsA;
    const nextAa = side === "A" && field === "adv" ? Math.max(0, advA + delta) : advA;
    const nextPena = side === "A" && field === "pen" ? Math.max(0, penA + delta) : penA;
    const nextPb = side === "B" && field === "pts" ? Math.max(0, ptsB + delta) : ptsB;
    const nextAb = side === "B" && field === "adv" ? Math.max(0, advB + delta) : advB;
    const nextPenb = side === "B" && field === "pen" ? Math.max(0, penB + delta) : penB;

    setPtsA(nextPa);
    setAdvA(nextAa);
    setPenA(nextPena);
    setPtsB(nextPb);
    setAdvB(nextAb);
    setPenB(nextPenb);

    const sug = suggestWinnerAndMethod(nextPa, nextAa, nextPena, nextPb, nextAb, nextPenb, winner, method);
    setWinner(sug.winner);
    setMethod(sug.method);

    if (stampAtVideo && delta > 0) {
      const t = !useYoutubeEmbed && videoRef.current ? videoRef.current.currentTime : curTime;
      const tag = field === "pts" ? `+${delta}p` : field === "adv" ? "+1a" : "+1pen";
      setStamped((prev) => [
        ...prev,
        {
          video_sec: Math.round(t * 10) / 10,
          athlete: side,
          pts_delta: field === "pts" ? delta : 0,
          adv_delta: field === "adv" ? delta : 0,
          pen_delta: field === "pen" ? delta : 0,
          label: `${side} ${tag} @ ${fmtTime(t)}`,
        },
      ]);
    }
  };

  const applyAppearanceChip = (side: "A" | "B", chip: string) => {
    const isModifier = chip.startsWith("+ ");
    const clean = isModifier ? chip.slice(2) : chip;
    const setter = side === "A" ? setAppA : setAppB;
    const cur = side === "A" ? appA : appB;
    if (isModifier) {
      if (cur.toLowerCase().includes(clean.toLowerCase())) return;
      setter(cur.trim() ? `${cur.trim()} (${clean})` : clean);
    } else {
      setter(clean);
    }
  };

  const swapAthletesAppearance = () => {
    const prevA = appA;
    setAppA(appB);
    setAppB(prevA);
  };

  const handleSaveAndNext = async (overrideNotes?: string) => {
    if (!active) return;
    setSaving(true);
    setError("");
    const finalNotes = overrideNotes !== undefined ? overrideNotes : notes;
    try {
      await api.saveAdminAnnotation(active.match_id, {
        pts_a: ptsA,
        adv_a: advA,
        pen_a: penA,
        pts_b: ptsB,
        adv_b: advB,
        pen_b: penB,
        winner,
        method,
        athlete_a_appearance: appA,
        athlete_b_appearance: appB,
        start_sec: active.start_sec,
        end_sec: active.end_sec,
        stamped_events: stamped,
        notes: finalNotes,
      });
      const updated = items.map((it, i) =>
        i === idx
          ? {
              ...it,
              pts_a: ptsA,
              adv_a: advA,
              pen_a: penA,
              pts_b: ptsB,
              adv_b: advB,
              pen_b: penB,
              winner,
              method,
              athlete_a_appearance: appA,
              athlete_b_appearance: appB,
              notes: finalNotes,
              human_annotated: true,
            }
          : it,
      );
      setItems(updated);
      const doneCount = updated.filter((x) => x.human_annotated).length;
      setCompleted(doneCount);
      setToast(`Saved ${active.match_id} (${doneCount}/${updated.length} complete)`);
      const nextUnverified = updated.findIndex((x, i) => i > idx && !x.human_annotated);
      if (nextUnverified >= 0) {
        setIdx(nextUnverified);
        hydrateItem(updated[nextUnverified]);
      } else if (idx + 1 < updated.length) {
        setIdx(idx + 1);
        hydrateItem(updated[idx + 1]);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save annotation.");
    } finally {
      setSaving(false);
    }
  };

  useEffect(() => {
    if (queue !== "scoreboard_ocr" || !active || saving) return;
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === "Enter" && !ev.shiftKey && !ev.metaKey && !ev.ctrlKey) {
        const tag = (ev.target as HTMLElement | null)?.tagName?.toLowerCase();
        if (tag === "textarea" || tag === "button") return;
        ev.preventDefault();
        void handleSaveAndNext();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const ytId = active ? extractYoutubeId(active.youtube_url, active.match_id) : "";

  return (
    <main data-testid="annotation-studio-view" className="annotate-shell">
      <header className="annotate-header">
        <div style={{ display: "flex", alignItems: "center", gap: "0.75rem", minWidth: 0 }}>
          <img src="/logo-mark.svg" alt="" width={24} height={24} />
          <div style={{ minWidth: 0 }}>
            <div style={{ fontWeight: 700, fontSize: "0.98rem", letterSpacing: "-0.01em" }}>
              RollMetrics Annotation Studio
            </div>
            <div style={{ fontSize: "0.73rem", color: "#94A3B8" }}>
              Athlete A = LEFT at t=0s · Athlete B = RIGHT at t=0s
            </div>
          </div>
        </div>

        <div className="annotate-tabs">
          <button
            type="button"
            className="mini-btn"
            style={{
              background: queue === "scoreboard_ocr" ? "#059669" : "rgba(255,255,255,0.06)",
              borderColor: queue === "scoreboard_ocr" ? "#059669" : "rgba(255,255,255,0.12)",
              color: "#F8FAFC",
              fontWeight: 600,
            }}
            onClick={() => setQueue("scoreboard_ocr")}
            data-testid="queue-ocr-btn"
          >
            Scoreboard OCR Verify (Fast)
          </button>
          <button
            type="button"
            className="mini-btn"
            style={{
              background: queue === "matside" ? "#2563EB" : "rgba(255,255,255,0.06)",
              borderColor: queue === "matside" ? "#2563EB" : "rgba(255,255,255,0.12)",
              color: "#F8FAFC",
            }}
            onClick={() => setQueue("matside")}
            data-testid="queue-matside-btn"
          >
            1. Matside No-Scoreboard (Needs Points)
          </button>
          <button
            type="button"
            className="mini-btn"
            style={{
              background: queue === "heldout" ? "#2563EB" : "rgba(255,255,255,0.06)",
              borderColor: queue === "heldout" ? "#2563EB" : "rgba(255,255,255,0.12)",
              color: "#F8FAFC",
            }}
            onClick={() => setQueue("heldout")}
            data-testid="queue-heldout-btn"
          >
            2. Gold Heldout Audit (25 Broadcast)
          </button>
          <span
            style={{
              fontFamily: "var(--font-mono, monospace)",
              fontSize: "0.78rem",
              padding: "0.25rem 0.6rem",
              borderRadius: "999px",
              background: "rgba(34,197,94,0.14)",
              color: "#86EFAC",
            }}
          >
            {completed} / {items.length} Verified
          </span>
          <button type="button" className="mini-btn" onClick={onBack} data-testid="annotate-back-btn">
            Back to App
          </button>
        </div>
      </header>

      {error && (
        <div style={{ background: "rgba(220,38,38,0.15)", color: "#FCA5A5", padding: "0.5rem 0.75rem", borderRadius: "8px", fontSize: "0.82rem" }}>
          {error}
        </div>
      )}
      {toast && (
        <div style={{ background: "rgba(34,197,94,0.16)", color: "#86EFAC", padding: "0.45rem 0.75rem", borderRadius: "8px", fontSize: "0.82rem" }}>
          {toast}
        </div>
      )}

      {loading || !active ? (
        <div style={{ padding: "2rem", color: "#94A3B8" }}>
          {loading ? "Loading annotation queue..." : "No matches in queue."}
        </div>
      ) : (
        <div className="annotate-grid">
          {/* LEFT / TOP: Scoreboard OCR Card or Video Player */}
          <div className="annotate-media-col" style={{ display: "flex", flexDirection: "column", gap: "0.6rem" }}>
            <div
              style={{
                background: "#05070A",
                borderRadius: "10px",
                border: "1px solid rgba(255,255,255,0.1)",
                overflow: "hidden",
              }}
            >
              {queue === "scoreboard_ocr" && !showCardVideo ? (
                <div style={{ position: "relative" }}>
                  <a
                    href={withAuthUrl(`/api/admin/annotations/card/${encodeURIComponent(active.match_id)}?v=2`)}
                    target="_blank"
                    rel="noreferrer"
                    title="Tap to open full-resolution card for pinch-zoom"
                  >
                    <img
                      key={`card-${active.match_id}`}
                      data-testid="annotate-ocr-card-img"
                      src={withAuthUrl(`/api/admin/annotations/card/${encodeURIComponent(active.match_id)}?v=2`)}
                      alt={`Scoreboard OCR card for ${active.match_id}`}
                      style={{ width: "100%", height: "auto", display: "block", background: "#05070A" }}
                    />
                  </a>
                  <div
                    style={{
                      borderTop: "1px solid rgba(255,255,255,0.08)",
                      background: "#05070A",
                      padding: "0.4rem 0.55rem",
                    }}
                  >
                    <div style={{ fontSize: "0.7rem", color: "#94A3B8", marginBottom: "0.25rem", fontWeight: 600 }}>
                      FINAL MOMENTS LOOP (Tap / Horn / Hand Raise)
                    </div>
                    <img
                      key={`gif-${active.match_id}`}
                      data-testid="annotate-ocr-end-gif"
                      src={withAuthUrl(`/api/admin/annotations/end-gif/${encodeURIComponent(active.match_id)}`)}
                      alt={`Final moments loop for ${active.match_id}`}
                      onError={(e) => {
                        e.currentTarget.style.display = "none";
                      }}
                      style={{
                        width: "100%",
                        maxHeight: "260px",
                        objectFit: "contain",
                        display: "block",
                        borderRadius: "6px",
                        background: "#000",
                      }}
                    />
                  </div>
                  <div className="annotate-card-bar">
                    <span>Tap image to zoom · Enter to confirm</span>
                    <div style={{ display: "flex", gap: "0.4rem", flexWrap: "wrap" }}>
                      <button
                        type="button"
                        className="mini-btn"
                        onClick={() => setShowCardVideo(true)}
                      >
                        Open Video
                      </button>
                      <button
                        type="button"
                        className="mini-btn"
                        style={{ color: "#FCA5A5", borderColor: "rgba(248,113,113,0.35)" }}
                        onClick={() => void handleSaveAndNext("EXCLUDED_NO_SCOREBOARD")}
                        data-testid="btn-exclude-ocr"
                      >
                        Exclude (No Board)
                      </button>
                    </div>
                  </div>
                </div>
              ) : useYoutubeEmbed && ytId ? (
                <iframe
                  key={`${active.match_id}-${ytStartSec}`}
                  title={active.title}
                  data-testid="annotate-youtube-iframe"
                  src={`https://www.youtube.com/embed/${ytId}?start=${ytStartSec}&autoplay=1&rel=0`}
                  allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
                  allowFullScreen
                  style={{ width: "100%", aspectRatio: "16 / 9", border: "none", display: "block" }}
                />
              ) : (
                <video
                  key={active.match_id}
                  ref={videoRef}
                  data-testid="annotate-mp4-video"
                  src={withAuthUrl(`/api/admin/annotations/video/${encodeURIComponent(active.match_id)}`)}
                  controls
                  playsInline
                  preload="metadata"
                  onError={() => {
                    if (ytId) setUseYoutubeEmbed(true);
                  }}
                  onLoadedMetadata={() => {
                    if (videoRef.current) {
                      videoRef.current.playbackRate = speed;
                      videoRef.current.currentTime = Math.max(0, active.start_sec);
                    }
                  }}
                  onTimeUpdate={(e) => setCurTime(e.currentTarget.currentTime)}
                  style={{ width: "100%", maxHeight: "62dvh", display: "block", background: "#000" }}
                />
              )}
            </div>

            {!(queue === "scoreboard_ocr" && !showCardVideo) && (
            <>
            <div style={{ display: "flex", flexWrap: "wrap", gap: "0.4rem", alignItems: "center", justifyContent: "space-between" }}>
              <div style={{ display: "flex", flexWrap: "wrap", gap: "0.35rem", alignItems: "center" }}>
                <button type="button" className="mini-btn" onClick={() => seekTo(active.start_sec + 2, false)}>
                  Start ({fmtTime(active.start_sec + 2)})
                </button>
                <button type="button" className="mini-btn" onClick={() => seekTo(curTime - 5, true)}>
                  -5s
                </button>
                <button type="button" className="mini-btn" onClick={() => seekTo(curTime + 5, true)}>
                  +5s
                </button>
                <button type="button" className="mini-btn" onClick={() => seekTo(Math.max(0, active.end_sec - 4), false)}>
                  Finish ({fmtTime(Math.max(0, active.end_sec - 4))})
                </button>
                {!useYoutubeEmbed && (
                  <>
                    <span style={{ fontSize: "0.75rem", color: "#94A3B8", marginLeft: "0.3rem" }}>Speed:</span>
                    {[0.5, 1, 1.5, 2].map((r) => (
                      <button
                        key={r}
                        type="button"
                        className="mini-btn"
                        style={{
                          background: speed === r ? "rgba(248,250,252,0.18)" : "transparent",
                          fontWeight: speed === r ? 700 : 400,
                        }}
                        onClick={() => changeRate(r)}
                      >
                        {r}x
                      </button>
                    ))}
                  </>
                )}
              </div>
              <div style={{ display: "flex", gap: "0.5rem", alignItems: "center" }}>
                {ytId && (
                  <button
                    type="button"
                    className="mini-btn"
                    data-testid="toggle-player-mode-btn"
                    onClick={() => setUseYoutubeEmbed((v) => !v)}
                  >
                    {useYoutubeEmbed ? "Use MP4 Stream" : "Use YouTube Embed"}
                  </button>
                )}
                <a
                  href={`${active.youtube_url}${active.youtube_url.includes("?") ? "&" : "?"}t=${Math.round(active.start_sec)}s`}
                  target="_blank"
                  rel="noreferrer"
                  style={{ fontSize: "0.76rem", color: "#93C5FD" }}
                >
                  YouTube Tab
                </a>
              </div>
            </div>

            <div
              style={{
                background: "rgba(255,255,255,0.03)",
                border: "1px solid rgba(255,255,255,0.08)",
                borderRadius: "8px",
                padding: "0.55rem 0.7rem",
              }}
            >
              <div style={{ fontSize: "0.72rem", color: "#94A3B8", marginBottom: "0.35rem" }}>
                Jump to AI-detected exchanges (seeks 3s before each moment):
              </div>
              <div style={{ display: "flex", flexWrap: "wrap", gap: "0.35rem" }}>
                {active.moments.length === 0 ? (
                  <span style={{ fontSize: "0.74rem", color: "#64748B" }}>No pre-detected scoring exchanges; scrub or use 2x speed.</span>
                ) : (
                  active.moments.map((m, mi) => (
                    <button
                      key={`${m.video_sec}-${mi}`}
                      type="button"
                      className="mini-btn"
                      onClick={() => seekTo(Math.max(0, m.video_sec - 3), true)}
                    >
                      {fmtTime(m.video_sec)} · {m.label}
                    </button>
                  ))
                )}
              </div>
            </div>

            <div
              style={{
                background: "rgba(255,255,255,0.02)",
                border: "1px solid rgba(255,255,255,0.07)",
                borderRadius: "8px",
                padding: "0.5rem 0.7rem",
              }}
            >
              <div style={{ fontSize: "0.72rem", color: "#94A3B8", marginBottom: "0.35rem" }}>
                Optional: Stamp call at current playhead ({fmtTime(curTime)}) &amp; add to score:
              </div>
              <div style={{ display: "flex", flexWrap: "wrap", gap: "0.3rem" }}>
                <button type="button" className="mini-btn" onClick={() => bumpScore("A", "pts", 2, true)}>A +2</button>
                <button type="button" className="mini-btn" onClick={() => bumpScore("A", "pts", 3, true)}>A +3</button>
                <button type="button" className="mini-btn" onClick={() => bumpScore("A", "pts", 4, true)}>A +4</button>
                <button type="button" className="mini-btn" onClick={() => bumpScore("A", "adv", 1, true)}>A +Adv</button>
                <span style={{ color: "#475569", alignSelf: "center" }}>|</span>
                <button type="button" className="mini-btn" onClick={() => bumpScore("B", "pts", 2, true)}>B +2</button>
                <button type="button" className="mini-btn" onClick={() => bumpScore("B", "pts", 3, true)}>B +3</button>
                <button type="button" className="mini-btn" onClick={() => bumpScore("B", "pts", 4, true)}>B +4</button>
                <button type="button" className="mini-btn" onClick={() => bumpScore("B", "adv", 1, true)}>B +Adv</button>
              </div>
              {stamped.length > 0 && (
                <div style={{ display: "flex", flexWrap: "wrap", gap: "0.3rem", marginTop: "0.4rem" }}>
                  {stamped.map((st, si) => (
                    <span
                      key={si}
                      style={{
                        fontSize: "0.72rem",
                        background: "rgba(37,99,235,0.2)",
                        padding: "0.15rem 0.45rem",
                        borderRadius: "999px",
                      }}
                    >
                      {st.label}
                    </span>
                  ))}
                </div>
              )}
            </div>
            </>
            )}
          </div>

          {/* RIGHT / BOTTOM: Clean Score & Identity Card */}
          <div
            className="annotate-form-col"
            style={{
              background: "rgba(255,255,255,0.03)",
              border: "1px solid rgba(255,255,255,0.1)",
              borderRadius: "12px",
              padding: "0.9rem",
              display: "flex",
              flexDirection: "column",
              gap: "0.75rem",
            }}
          >
            <div style={{ display: "flex", gap: "0.4rem", alignItems: "center" }}>
              <button type="button" className="mini-btn" disabled={idx <= 0} onClick={() => selectMatch(idx - 1)}>
                Prev
              </button>
              <select
                className="input-clean"
                value={idx}
                onChange={(e) => selectMatch(Number(e.target.value))}
                style={{ flex: 1, fontSize: "0.8rem" }}
                data-testid="annotate-match-select"
              >
                {items.map((it, i) => (
                  <option key={it.match_id} value={i}>
                    #{i + 1} {it.human_annotated ? "[Done] " : ""}{it.title} ({it.belt} {it.uniform})
                  </option>
                ))}
              </select>
              <button
                type="button"
                className="mini-btn"
                disabled={idx >= items.length - 1}
                onClick={() => selectMatch(idx + 1)}
              >
                Next
              </button>
            </div>

            <div style={{ display: "flex", flexWrap: "wrap", gap: "0.4rem", alignItems: "center" }}>
              <span
                style={{
                  fontSize: "0.74rem",
                  fontWeight: 700,
                  padding: "0.2rem 0.55rem",
                  borderRadius: "999px",
                  background: "rgba(148,163,184,0.14)",
                  color: "#CBD5E1",
                }}
              >
                {active.source_badge}
              </span>
              {active.clock_at_end && (
                <span
                  data-testid="annotate-end-clock-badge"
                  style={{
                    fontSize: "0.76rem",
                    fontWeight: 700,
                    padding: "0.2rem 0.6rem",
                    borderRadius: "999px",
                    background: isZeroClock(active.clock_at_end)
                      ? "rgba(148,163,184,0.16)"
                      : "rgba(245,158,11,0.22)",
                    color: isZeroClock(active.clock_at_end) ? "#E2E8F0" : "#FCD34D",
                    border: isZeroClock(active.clock_at_end)
                      ? "1px solid rgba(148,163,184,0.3)"
                      : "1px solid rgba(245,158,11,0.45)",
                  }}
                >
                  End Clock {active.clock_at_end} · {isZeroClock(active.clock_at_end) ? "Time Expired" : "Stopped Early"}
                </span>
              )}
              <button
                type="button"
                className="mini-btn"
                onClick={() => setShowAppearanceChips((v) => !v)}
                style={{ marginLeft: "auto", fontSize: "0.7rem", padding: "0.15rem 0.45rem", minHeight: "26px" }}
              >
                {showAppearanceChips ? "Hide Colors" : "Edit Colors"}
              </button>
            </div>

            {active.web_hint && (
              <div
                data-testid="annotate-web-hint"
                style={{
                  fontSize: "0.78rem",
                  lineHeight: 1.4,
                  padding: "0.5rem 0.65rem",
                  borderRadius: "8px",
                  background: "rgba(14,165,233,0.12)",
                  border: "1px solid rgba(56,189,248,0.3)",
                  color: "#BAE6FD",
                }}
              >
                <strong>Web Catalog:</strong> {active.web_hint}
              </div>
            )}

            <div
              style={{
                background: "rgba(255,255,255,0.03)",
                border: "1px solid rgba(255,255,255,0.09)",
                borderRadius: "8px",
                padding: "0.65rem",
              }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.35rem" }}>
                <span style={{ fontSize: "0.82rem", fontWeight: 700 }}>
                  A · {active.athlete_a_name || "Athlete A (Left)"}
                  {!showAppearanceChips && appA ? (
                    <span style={{ fontWeight: 400, color: "#94A3B8", marginLeft: "0.4rem", fontSize: "0.75rem" }}>
                      ({appA})
                    </span>
                  ) : null}
                </span>
                <button
                  type="button"
                  className="mini-btn"
                  onClick={swapAthletesAppearance}
                  data-testid="btn-swap-appearance"
                  style={{ fontSize: "0.7rem", padding: "0.15rem 0.45rem", minHeight: "26px" }}
                >
                  Swap Colors
                </button>
              </div>
              {showAppearanceChips && (
                <>
                  <input
                    type="text"
                    className="input-clean"
                    value={appA}
                    onChange={(e) => setAppA(e.target.value)}
                    placeholder="e.g. White Gi (Green/Yellow Belt), Black No-Gi (Ankle Band)"
                    style={{ width: "100%", fontSize: "0.78rem", marginBottom: "0.35rem" }}
                  />
                  <div style={{ display: "flex", flexWrap: "wrap", gap: "0.25rem", marginBottom: "0.5rem" }}>
                    {["White Gi", "Blue Gi", "Black Gi", "Black No-Gi", "White No-Gi", "+ Green/Yellow Belt", "+ Green/Yellow Ankle"].map((chip) => (
                      <button
                        key={`a-${chip}`}
                        type="button"
                        className="mini-btn"
                        style={{ fontSize: "0.68rem", padding: "0.18rem 0.42rem", minHeight: "28px" }}
                        onClick={() => applyAppearanceChip("A", chip)}
                      >
                        {chip}
                      </button>
                    ))}
                  </div>
                </>
              )}
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.4rem", flexWrap: "wrap" }}>
                <div>
                  <span style={{ fontSize: "0.7rem", color: "#94A3B8" }}>PTS </span>
                  <strong style={{ fontSize: "1.35rem", fontFamily: "monospace" }} data-testid="pts-a-val">{ptsA}</strong>
                  <span style={{ marginLeft: "0.4rem", display: "inline-flex", gap: "0.2rem" }}>
                    <button type="button" className="mini-btn" onClick={() => bumpScore("A", "pts", -1)}>-1</button>
                    <button type="button" className="mini-btn" onClick={() => bumpScore("A", "pts", 2)} data-testid="btn-a-plus2">+2</button>
                    <button type="button" className="mini-btn" onClick={() => bumpScore("A", "pts", 3)}>+3</button>
                    <button type="button" className="mini-btn" onClick={() => bumpScore("A", "pts", 4)}>+4</button>
                  </span>
                </div>
                <div style={{ display: "flex", gap: "0.6rem", alignItems: "center" }}>
                  <span>
                    <span style={{ fontSize: "0.7rem", color: "#94A3B8" }}>ADV </span>
                    <strong style={{ fontFamily: "monospace" }}>{advA}</strong>{" "}
                    <button type="button" className="mini-btn" onClick={() => bumpScore("A", "adv", -1)}>-</button>
                    <button type="button" className="mini-btn" onClick={() => bumpScore("A", "adv", 1)}>+</button>
                  </span>
                  <span>
                    <span style={{ fontSize: "0.7rem", color: "#94A3B8" }}>PEN </span>
                    <strong style={{ fontFamily: "monospace" }}>{penA}</strong>{" "}
                    <button type="button" className="mini-btn" onClick={() => bumpScore("A", "pen", -1)}>-</button>
                    <button type="button" className="mini-btn" onClick={() => bumpScore("A", "pen", 1)}>+</button>
                  </span>
                </div>
              </div>
            </div>

            <div
              style={{
                background: "rgba(255,255,255,0.03)",
                border: "1px solid rgba(255,255,255,0.09)",
                borderRadius: "8px",
                padding: "0.65rem",
              }}
            >
              <div style={{ fontSize: "0.82rem", fontWeight: 700, marginBottom: "0.35rem" }}>
                B · {active.athlete_b_name || "Athlete B (Right)"}
                {!showAppearanceChips && appB ? (
                  <span style={{ fontWeight: 400, color: "#94A3B8", marginLeft: "0.4rem", fontSize: "0.75rem" }}>
                    ({appB})
                  </span>
                ) : null}
              </div>
              {showAppearanceChips && (
                <>
                  <input
                    type="text"
                    className="input-clean"
                    value={appB}
                    onChange={(e) => setAppB(e.target.value)}
                    placeholder="e.g. White Gi, Blue Gi, Black No-Gi (Ankle Band)"
                    style={{ width: "100%", fontSize: "0.78rem", marginBottom: "0.35rem" }}
                  />
                  <div style={{ display: "flex", flexWrap: "wrap", gap: "0.25rem", marginBottom: "0.5rem" }}>
                    {["White Gi", "Blue Gi", "Black Gi", "Black No-Gi", "White No-Gi", "+ Green/Yellow Belt", "+ Green/Yellow Ankle"].map((chip) => (
                      <button
                        key={`b-${chip}`}
                        type="button"
                        className="mini-btn"
                        style={{ fontSize: "0.68rem", padding: "0.18rem 0.42rem", minHeight: "28px" }}
                        onClick={() => applyAppearanceChip("B", chip)}
                      >
                        {chip}
                      </button>
                    ))}
                  </div>
                </>
              )}
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.4rem", flexWrap: "wrap" }}>
                <div>
                  <span style={{ fontSize: "0.7rem", color: "#94A3B8" }}>PTS </span>
                  <strong style={{ fontSize: "1.35rem", fontFamily: "monospace" }} data-testid="pts-b-val">{ptsB}</strong>
                  <span style={{ marginLeft: "0.4rem", display: "inline-flex", gap: "0.2rem" }}>
                    <button type="button" className="mini-btn" onClick={() => bumpScore("B", "pts", -1)}>-1</button>
                    <button type="button" className="mini-btn" onClick={() => bumpScore("B", "pts", 2)}>+2</button>
                    <button type="button" className="mini-btn" onClick={() => bumpScore("B", "pts", 3)}>+3</button>
                    <button type="button" className="mini-btn" onClick={() => bumpScore("B", "pts", 4)}>+4</button>
                  </span>
                </div>
                <div style={{ display: "flex", gap: "0.6rem", alignItems: "center" }}>
                  <span>
                    <span style={{ fontSize: "0.7rem", color: "#94A3B8" }}>ADV </span>
                    <strong style={{ fontFamily: "monospace" }}>{advB}</strong>{" "}
                    <button type="button" className="mini-btn" onClick={() => bumpScore("B", "adv", -1)}>-</button>
                    <button type="button" className="mini-btn" onClick={() => bumpScore("B", "adv", 1)}>+</button>
                  </span>
                  <span>
                    <span style={{ fontSize: "0.7rem", color: "#94A3B8" }}>PEN </span>
                    <strong style={{ fontFamily: "monospace" }}>{penB}</strong>{" "}
                    <button type="button" className="mini-btn" onClick={() => bumpScore("B", "pen", -1)}>-</button>
                    <button type="button" className="mini-btn" onClick={() => bumpScore("B", "pen", 1)}>+</button>
                  </span>
                </div>
              </div>
            </div>

            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "0.5rem" }}>
              <div>
                <label style={{ fontSize: "0.72rem", color: "#94A3B8", display: "block", marginBottom: "0.2rem" }}>
                  Winner
                </label>
                <div style={{ display: "flex", gap: "0.35rem" }}>
                  {(["A", "B"] as const).map((w) => (
                    <button
                      key={w}
                      type="button"
                      className="mini-btn"
                      style={{
                        flex: 1,
                        background: winner === w ? "#2563EB" : "rgba(255,255,255,0.06)",
                        color: "#F8FAFC",
                        fontWeight: winner === w ? 700 : 400,
                      }}
                      onClick={() => setWinner(w)}
                    >
                      Athlete {w}
                    </button>
                  ))}
                </div>
              </div>
              <div>
                <label style={{ fontSize: "0.72rem", color: "#94A3B8", display: "block", marginBottom: "0.2rem" }}>
                  Win Method
                </label>
                <select
                  className="input-clean"
                  value={method}
                  onChange={(e) => setMethod(e.target.value)}
                  style={{ width: "100%", fontSize: "0.8rem" }}
                >
                  <option value="points">Points</option>
                  <option value="submission">Submission</option>
                  <option value="advantages">Advantages</option>
                  <option value="penalties">Penalties</option>
                  <option value="referee_decision">Referee Decision</option>
                  <option value="dq">Disqualification (DQ)</option>
                </select>
              </div>
            </div>

            <input
              type="text"
              className="input-clean"
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
              placeholder="Optional referee note (e.g. 'sweep at 2:10, triangle tap at 2:50')"
              style={{ width: "100%", fontSize: "0.78rem" }}
            />

            <div className="annotate-save-wrap">
              <button
                type="button"
                onClick={() => void handleSaveAndNext()}
                disabled={saving}
                data-testid="save-annotation-btn"
                style={{
                  width: "100%",
                  padding: "0.8rem 1rem",
                  borderRadius: "10px",
                  border: "none",
                  background: "#F8FAFC",
                  color: "#0B0E13",
                  fontWeight: 700,
                  fontSize: "0.95rem",
                  cursor: saving ? "wait" : "pointer",
                }}
              >
                {saving ? "Saving..." : "Confirm & Next ->"}
              </button>
            </div>
          </div>
        </div>
      )}
    </main>
  );
}
