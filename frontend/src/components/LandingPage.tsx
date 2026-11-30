import { useEffect, useRef, useState, type FormEvent, type MouseEvent, type RefObject } from "react";
import { api } from "../api";
import type { AuthUser } from "../types";

interface LandingPageProps {
  gisButtonRef: RefObject<HTMLDivElement>;
  authError: string | null;
  formatAuthGateError: (raw: string) => string;
  onNavigateLegal: (mode: "privacy" | "terms") => void;
  onDemoLogin?: () => void;
  demoLoginBusy?: boolean;
  onEmailOtpSuccess?: (token: string, user: AuthUser) => void;
  gisUnavailable?: boolean;
  appVersion?: string;
  buildSha?: string;
}

interface LandingMoment {
  id: string;
  videoSec: number;
  leftPct: number;
  tone: "adv" | "win" | "pen";
  label: string;
  shortTag: string;
  tagClass: string;
  title: string;
  clock: string;
  scoreA: [number, number, number];
  scoreB: [number, number, number];
}

const GITHUB_URL = "https://github.com/rollmetrics/rollmetrics";
const CLIP_DURATION_SEC = 34.0;
const CLIP_START_CLOCK_SEC = 81; // 01:21 at clip t=0.0s (source 617.0s..651.0s)

const LANDING_MOMENTS: LandingMoment[] = [
  {
    id: "terra-sweep",
    videoSec: 3.3,
    leftPct: 9.7,
    tone: "adv",
    label: "Caio Terra comes up from double guard (01:18)",
    shortTag: "SWEEP",
    tagClass: "adv",
    title: "Caio Terra comes up from double guard",
    clock: "01:18",
    scoreA: [4, 2, 2],
    scoreB: [4, 2, 2],
  },
  {
    id: "terra-lead-6-4",
    videoSec: 10.3,
    leftPct: 30.3,
    tone: "win",
    label: "Caio Terra takes 6-4 lead (01:11)",
    shortTag: "+2 PTS",
    tagClass: "win",
    title: "Terra stabilizes top for 6-4 lead",
    clock: "01:11",
    scoreA: [6, 2, 2],
    scoreB: [4, 2, 2],
  },
  {
    id: "malfacine-reversal",
    videoSec: 24.0,
    leftPct: 70.6,
    tone: "adv",
    label: "Malfacine single-leg wrestle-up sweep (00:57)",
    shortTag: "SWEEP",
    tagClass: "blue",
    title: "Malfacine single-leg wrestle-up sweep",
    clock: "00:57",
    scoreA: [6, 2, 2],
    scoreB: [4, 2, 2],
  },
  {
    id: "malfacine-tie-6-6",
    videoSec: 31.0,
    leftPct: 91.2,
    tone: "win",
    label: "Malfacine top control ties match 6-6 (00:50)",
    shortTag: "+2 PTS",
    tagClass: "win",
    title: "Malfacine top control ties match 6-6",
    clock: "00:50",
    scoreA: [6, 2, 2],
    scoreB: [6, 2, 2],
  },
];

function formatClockSec(totalSec: number): string {
  const clamped = Math.max(0, Math.round(totalSec));
  const m = Math.floor(clamped / 60);
  const s = clamped % 60;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

export function LandingPage({
  gisButtonRef,
  authError,
  formatAuthGateError,
  onNavigateLegal,
  onDemoLogin,
  demoLoginBusy,
  onEmailOtpSuccess,
  gisUnavailable,
  appVersion,
  buildSha,
}: LandingPageProps) {
  const previewCardRef = useRef<HTMLDivElement | null>(null);
  const previewVideoRef = useRef<HTMLVideoElement | null>(null);
  const [activeIdx, setActiveIdx] = useState(1);
  const [progressPct, setProgressPct] = useState(LANDING_MOMENTS[1].leftPct);
  const [liveClock, setLiveClock] = useState(LANDING_MOMENTS[1].clock);

  const [otpEmail, setOtpEmail] = useState("");
  const [otpCode, setOtpCode] = useState("");
  const [otpStep, setOtpStep] = useState<"email" | "code">("email");
  const [otpBusy, setOtpBusy] = useState(false);
  const [otpError, setOtpError] = useState("");
  const [otpInfo, setOtpInfo] = useState("");

  const activeMoment = LANDING_MOMENTS[activeIdx];

  useEffect(() => {
    const pausePreview = () => {
      const v = previewVideoRef.current;
      if (v && !v.paused && typeof v.pause === "function") {
        try {
          v.pause();
        } catch {
          // Ignore media pause errors
        }
      }
    };
    const mql =
      typeof window !== "undefined" && typeof window.matchMedia === "function"
        ? window.matchMedia("(prefers-reduced-motion: reduce)")
        : null;
    if (mql?.matches) {
      pausePreview();
    }
    const onMotionChange = (ev: MediaQueryListEvent) => {
      if (ev.matches) pausePreview();
    };
    mql?.addEventListener?.("change", onMotionChange);

    const onVisChange = () => {
      if (typeof document !== "undefined" && document.hidden) {
        pausePreview();
      }
    };
    if (typeof document !== "undefined") {
      document.addEventListener("visibilitychange", onVisChange);
    }

    let observer: IntersectionObserver | null = null;
    if (typeof IntersectionObserver !== "undefined" && previewCardRef.current) {
      observer = new IntersectionObserver(
        (entries) => {
          for (const entry of entries) {
            if (!entry.isIntersecting) {
              pausePreview();
            }
          }
        },
        { threshold: 0.15 },
      );
      observer.observe(previewCardRef.current);
    }

    return () => {
      mql?.removeEventListener?.("change", onMotionChange);
      if (typeof document !== "undefined") {
        document.removeEventListener("visibilitychange", onVisChange);
      }
      observer?.disconnect();
    };
  }, []);

  const handleSendOtp = async (e: FormEvent) => {
    e.preventDefault();
    const cleaned = otpEmail.trim();
    if (!cleaned) {
      setOtpError("Enter your email address.");
      return;
    }
    setOtpBusy(true);
    setOtpError("");
    setOtpInfo("");
    try {
      const res = await api.startEmailOtp(cleaned);
      setOtpStep("code");
      setOtpCode("");
      if (res.dev_code) {
        setOtpInfo(`Magic link sent to ${cleaned} (dev code: ${res.dev_code}).`);
      } else if (res.detail) {
        setOtpInfo(res.detail);
      } else {
        setOtpInfo(`Magic link sent to ${cleaned}. Click the link in your email or enter the 6-digit code below.`);
      }
    } catch (err) {
      setOtpError((err as Error)?.message || "Could not send login code.");
    } finally {
      setOtpBusy(false);
    }
  };

  const handleVerifyOtp = async (e: FormEvent) => {
    e.preventDefault();
    const cleanedEmail = otpEmail.trim();
    const cleanedCode = otpCode.trim();
    if (!cleanedCode) {
      setOtpError("Enter the 6-digit code from your email.");
      return;
    }
    setOtpBusy(true);
    setOtpError("");
    try {
      const res = await api.verifyEmailOtp(cleanedEmail, cleanedCode);
      onEmailOtpSuccess?.(res.token, res.user);
    } catch (err) {
      setOtpError((err as Error)?.message || "Invalid or expired login code.");
    } finally {
      setOtpBusy(false);
    }
  };

  const syncFromTime = (tRaw: number) => {
    const t = Math.max(0, Math.min(CLIP_DURATION_SEC, tRaw));
    setProgressPct(Math.round((t / CLIP_DURATION_SEC) * 1000) / 10);
    setLiveClock(formatClockSec(CLIP_START_CLOCK_SEC - Math.floor(t)));
    let matchedIdx = 0;
    for (let i = 0; i < LANDING_MOMENTS.length; i += 1) {
      if (t >= LANDING_MOMENTS[i].videoSec - 0.05) matchedIdx = i;
    }
    setActiveIdx(matchedIdx);
  };

  const selectMoment = (idx: number) => {
    const next = LANDING_MOMENTS[idx];
    setActiveIdx(idx);
    setProgressPct(next.leftPct);
    setLiveClock(next.clock);
    if (previewVideoRef.current) {
      previewVideoRef.current.currentTime = next.videoSec;
    }
  };

  const handleScrubberClick = (e: MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width <= 0) return;
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const seekSec = ratio * CLIP_DURATION_SEC;
    syncFromTime(seekSec);
    if (previewVideoRef.current) {
      previewVideoRef.current.currentTime = seekSec;
    }
  };

  const handleVideoLoadedMetadata = () => {
    const v = previewVideoRef.current;
    if (!v) return;
    if (v.readyState < 2 && v.currentTime === 0) {
      try {
        v.currentTime = 0.001;
      } catch {
        // Ignore seek errors before media range settles
      }
    }
  };

  const handleVideoTimeUpdate = () => {
    const v = previewVideoRef.current;
    if (!v) return;
    if (v.paused && (v.currentTime || 0) < 0.05) return;
    syncFromTime(v.currentTime || 0);
  };

  const handleTogglePreviewPlayback = () => {
    const v = previewVideoRef.current;
    if (!v || typeof v.play !== "function") return;
    if (v.paused) {
      v.muted = true;
      const p = v.play();
      if (p && typeof p.catch === "function") {
        void p.catch(() => {});
      }
    } else {
      v.pause();
    }
  };

  const resolvedVersion = appVersion || "0.1.0";

  return (
    <div className="landing-page" data-testid="cloud-signin-gate">
      <header className="landing-header">
        <div className="landing-header-inner">
          <div className="landing-brand">
            <img
              src="/logo-mark.svg"
              alt="RollMetrics mark"
              width={22}
              height={22}
              className="landing-brand-mark"
            />
            <span className="landing-brand-wordmark">RollMetrics</span>
          </div>
          <nav className="landing-header-nav" aria-label="Primary links">
            <a
              href={GITHUB_URL}
              target="_blank"
              rel="noreferrer"
              className="landing-nav-link"
              data-testid="landing-github-cta"
            >
              GitHub
            </a>
          </nav>
        </div>
      </header>

      <main className="landing-main">
        <section className="landing-hero" id="signin">
          <div className="landing-hero-copy">
            <h1 className="landing-h1">Break down jiu-jitsu matches.</h1>
            <p className="landing-lead">
              Automatic scoring, key moments, and study clips from any match video.
            </p>

            <div className="landing-auth-card">
              <div
                ref={gisButtonRef}
                data-testid="google-gis-slot"
                className={gisUnavailable ? "landing-gis-slot empty" : "landing-gis-slot"}
              />
              {gisUnavailable ? (
                <p className="landing-gis-fallback-note" data-testid="gis-unavailable-note">
                  Google Sign-In unavailable in this browser. Use Email Code below.
                </p>
              ) : (
                <div className="landing-auth-divider" aria-hidden="true">
                  <span>or email</span>
                </div>
              )}

              <div className="landing-email-otp" data-testid="email-otp-box">
                {otpStep === "email" ? (
                  <form className="landing-email-otp-row" onSubmit={(e) => void handleSendOtp(e)}>
                    <input
                      type="email"
                      className="input-clean landing-otp-input"
                      data-testid="email-otp-input"
                      aria-label="Email address"
                      placeholder="you@example.com"
                      autoComplete="email"
                      value={otpEmail}
                      onChange={(e) => setOtpEmail(e.target.value)}
                      disabled={otpBusy}
                    />
                    <button
                      type="submit"
                      className="landing-secondary-btn landing-otp-btn"
                      data-testid="email-otp-send-btn"
                      disabled={otpBusy}
                    >
                      {otpBusy ? "Sending..." : "Send Link"}
                    </button>
                  </form>
                ) : (
                  <form className="landing-email-otp-code-stack" onSubmit={(e) => void handleVerifyOtp(e)}>
                    <div className="landing-email-otp-row">
                      <input
                        type="text"
                        inputMode="numeric"
                        autoComplete="one-time-code"
                        maxLength={6}
                        className="input-clean landing-otp-code-input"
                        data-testid="email-otp-code-input"
                        aria-label="6-digit login code"
                        placeholder="6-digit code"
                        value={otpCode}
                        onChange={(e) => setOtpCode(e.target.value.replace(/\D/g, "").slice(0, 6))}
                        disabled={otpBusy}
                      />
                      <button
                        type="submit"
                        className="landing-secondary-btn landing-otp-btn"
                        data-testid="email-otp-verify-btn"
                        disabled={otpBusy}
                      >
                        {otpBusy ? "Verifying..." : "Verify"}
                      </button>
                    </div>
                    <button
                      type="button"
                      className="legal-link-btn landing-otp-change"
                      data-testid="email-otp-change-btn"
                      onClick={() => {
                        setOtpStep("email");
                        setOtpCode("");
                        setOtpError("");
                        setOtpInfo("");
                      }}
                    >
                      Change email
                    </button>
                  </form>
                )}
                {otpInfo && (
                  <div className="landing-otp-info" data-testid="email-otp-info">
                    {otpInfo}
                  </div>
                )}
                {otpError && (
                  <div className="auth-gate-error landing-inline-error" role="alert" data-testid="email-otp-error">
                    {otpError}
                  </div>
                )}
              </div>

              {onDemoLogin && (
                <div className="landing-demo-wrap">
                  <a
                    href="#demo"
                    className="landing-demo-btn"
                    data-testid="demo-sebastian-btn"
                    aria-disabled={demoLoginBusy ? "true" : undefined}
                    onClick={(e) => {
                      e.preventDefault();
                      if (!demoLoginBusy) onDemoLogin();
                    }}
                  >
                    {demoLoginBusy ? "Opening Demo..." : "Try Demo (Sebastian)"}
                  </a>
                </div>
              )}

              {authError && (
                <div className="auth-gate-error landing-inline-error" role="alert">
                  {formatAuthGateError(authError)}
                </div>
              )}
            </div>
          </div>

          <div
            ref={previewCardRef}
            className="landing-preview-card"
            role="region"
            aria-label="Sample match analysis output"
          >
            <div className="landing-preview-top">
              <span>Match Moments</span>
              <span>Worlds 2019 · Rooster QF</span>
            </div>

            <div className="landing-media-group">
              <div className="landing-video-preview" data-testid="landing-video-preview">
                <video
                  ref={previewVideoRef}
                  src="/landing-preview.mp4?v=2"
                  poster="/landing-preview-poster.jpg?v=2"
                  width={640}
                  height={360}
                  preload="metadata"
                  loop
                  muted
                  playsInline
                  onLoadedMetadata={handleVideoLoadedMetadata}
                  onTimeUpdate={handleVideoTimeUpdate}
                  onClick={handleTogglePreviewPlayback}
                  className="landing-video-thumb"
                  aria-label="Caio Terra vs Bruno Malfacine 2019 IBJJF Worlds clip"
                />
              </div>

              <div
                className="landing-scrubber"
                data-testid="landing-timeline"
                role="group"
                aria-label="Interactive match moment markers"
                onClick={handleScrubberClick}
              >
                <div
                  className="landing-scrubber-fill"
                  style={{ width: `${progressPct}%` }}
                />
                {LANDING_MOMENTS.map((m, idx) => (
                  <button
                    key={m.id}
                    type="button"
                    className={`landing-pin ${m.tone}${idx === activeIdx ? " active" : ""}`}
                    style={{ left: `${m.leftPct}%` }}
                    data-testid={`landing-pin-${idx}`}
                    aria-label={m.label}
                    aria-pressed={idx === activeIdx}
                    onClick={(e) => {
                      e.stopPropagation();
                      selectMoment(idx);
                    }}
                  />
                ))}
              </div>
            </div>

            <div className="landing-scoreboard" data-testid="landing-scoreboard">
              <div className="landing-score-side">
                <span className="landing-score-name">
                  <span className="landing-gi-dot white" role="img" aria-label="White Gi" />
                  Terra
                </span>
                <div className="landing-score-nums" data-testid="landing-score-a">
                  <span className="pts">{activeMoment.scoreA[0]}</span>
                  <span className="adv">{activeMoment.scoreA[1]}</span>
                  <span className="pen">{activeMoment.scoreA[2]}</span>
                </div>
              </div>
              <div className="landing-score-clock" data-testid="landing-score-clock">
                {liveClock}
              </div>
              <div className="landing-score-side right">
                <div className="landing-score-nums" data-testid="landing-score-b">
                  <span className="pts">{activeMoment.scoreB[0]}</span>
                  <span className="adv">{activeMoment.scoreB[1]}</span>
                  <span className="pen">{activeMoment.scoreB[2]}</span>
                </div>
                <span className="landing-score-name">
                  Malfacine
                  <span className="landing-gi-dot blue" role="img" aria-label="Blue Gi" />
                </span>
              </div>
            </div>

            <div className="landing-output-list" data-testid="landing-moments-list">
              {LANDING_MOMENTS.map((m, idx) => (
                <button
                  key={m.id}
                  type="button"
                  className={`landing-output-item interactive${idx === activeIdx ? " active" : ""}`}
                  data-testid={`landing-moment-${idx}`}
                  aria-pressed={idx === activeIdx}
                  onClick={() => selectMoment(idx)}
                >
                  <span className="landing-moment-time">{m.clock}</span>
                  <span className={`landing-output-tag ${m.tagClass}`}>
                    {m.shortTag}
                  </span>
                  <span className="landing-output-title">{m.title}</span>
                </button>
              ))}
            </div>
          </div>
        </section>
      </main>

      <footer className="landing-footer">
        <div className="landing-footer-inner">
          <span className="landing-footer-copy" data-testid="landing-footer-version">
            RollMetrics v{resolvedVersion}
            {buildSha ? ` · ${buildSha}` : ""}
          </span>
          <div className="legal-links-row" data-testid="signin-legal-links">
            <button
              type="button"
              className="legal-link-btn"
              onClick={() => onNavigateLegal("privacy")}
            >
              Privacy
            </button>
            <span>·</span>
            <button
              type="button"
              className="legal-link-btn"
              onClick={() => onNavigateLegal("terms")}
            >
              Terms
            </button>
          </div>
        </div>
      </footer>
    </div>
  );
}
