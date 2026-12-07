import { useEffect, useRef, useState } from "react";
import type { BeltRank, IdentityDiscoveryPayload, RulesetId } from "../types";

export interface IdentityConfirmValues {
  athlete_a_person: "person_1" | "person_2";
  athlete_a_name: string;
  athlete_b_name: string;
  uniform: "gi" | "nogi";
  belt: BeltRank;
  ruleset: RulesetId;
  title?: string;
  trim_start_sec?: number;
  trim_end_sec?: number;
  auto_proceeded?: boolean;
}

interface IdentityConfirmCardProps {
  discovery: IdentityDiscoveryPayload;
  defaultMyName: string;
  defaultOpponentName?: string;
  resolveAssetUrl: (path: string) => string;
  busy?: boolean;
  autoProceedSec?: number;
  onRediscover: (opts: {
    frame_sec?: number;
    point_a?: [number, number];
    point_b?: [number, number];
  }) => Promise<void>;
  onConfirm: (values: IdentityConfirmValues) => Promise<void>;
}

function fmtMmSs(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}:${String(rem).padStart(2, "0")}`;
}

function parseMmSs(raw: string): number | undefined {
  const clean = raw.trim();
  if (!clean) return undefined;
  if (clean.includes(":")) {
    const [mStr, sStr] = clean.split(":", 2);
    const m = Number(mStr);
    const s = Number(sStr);
    if (Number.isFinite(m) && Number.isFinite(s) && m >= 0 && s >= 0) {
      return m * 60 + s;
    }
    return undefined;
  }
  const num = Number(clean);
  return Number.isFinite(num) && num >= 0 ? num : undefined;
}

export function IdentityConfirmCard({
  discovery,
  defaultMyName,
  defaultOpponentName = "",
  resolveAssetUrl,
  busy = false,
  autoProceedSec = 45,
  onRediscover,
  onConfirm,
}: IdentityConfirmCardProps) {
  const [athleteAPerson, setAthleteAPerson] = useState<"person_1" | "person_2">("person_1");
  const [nameA, setNameA] = useState<string>(defaultMyName || "Athlete A");
  const [nameB, setNameB] = useState<string>(defaultOpponentName || "Opponent");
  const [uniform, setUniform] = useState<"gi" | "nogi">(discovery.detected_uniform || "gi");
  const [belt, setBelt] = useState<BeltRank>(discovery.detected_belt || "white");
  const [ruleset, setRuleset] = useState<RulesetId>("ibjjf_v6");
  const [tapMode, setTapMode] = useState<boolean>(false);
  const [tapPointA, setTapPointA] = useState<[number, number] | null>(null);
  const [rediscoverBusy, setRediscoverBusy] = useState<boolean>(false);
  const [frameCursor, setFrameCursor] = useState<number>(0);
  const [showTrim, setShowTrim] = useState<boolean>(false);
  const [trimStartStr, setTrimStartStr] = useState<string>("0:00");
  const [trimEndStr, setTrimEndStr] = useState<string>(fmtMmSs(discovery.video_duration_sec || 300));
  const [countdown, setCountdown] = useState<number | null>(
    discovery.multi_pair_detected || autoProceedSec <= 0 ? null : autoProceedSec,
  );
  const interactedRef = useRef<boolean>(false);
  const submittedRef = useRef<boolean>(false);

  const pauseCountdown = () => {
    interactedRef.current = true;
    setCountdown(null);
  };

  useEffect(() => {
    if (discovery.multi_pair_detected || autoProceedSec <= 0 || interactedRef.current) {
      setCountdown(null);
      return;
    }
    const timer = window.setInterval(() => {
      setCountdown((prev) => {
        if (prev === null || interactedRef.current) return null;
        if (prev <= 1) {
          window.clearInterval(timer);
          if (!submittedRef.current) {
            submittedRef.current = true;
            void onConfirm({
              athlete_a_person: athleteAPerson,
              athlete_a_name: nameA.trim() || "Athlete A",
              athlete_b_name: nameB.trim() || "Opponent",
              uniform,
              belt,
              ruleset,
              auto_proceeded: true,
            });
          }
          return 0;
        }
        return prev - 1;
      });
    }, 1000);
    return () => window.clearInterval(timer);
  }, [
    athleteAPerson,
    autoProceedSec,
    belt,
    discovery.multi_pair_detected,
    nameA,
    nameB,
    onConfirm,
    ruleset,
    uniform,
  ]);

  const handleTryAnotherFrame = async () => {
    pauseCountdown();
    const candidates = discovery.candidate_timestamps?.length
      ? discovery.candidate_timestamps
      : [3, 12, 24, 40, 60];
    const nextIdx = (frameCursor + 1) % candidates.length;
    setFrameCursor(nextIdx);
    setRediscoverBusy(true);
    try {
      await onRediscover({ frame_sec: candidates[nextIdx] });
    } finally {
      setRediscoverBusy(false);
    }
  };

  const handleKeyframeClick = async (e: React.MouseEvent<HTMLImageElement>) => {
    if (!tapMode || rediscoverBusy || busy) return;
    pauseCountdown();
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const x = Math.max(0.03, Math.min(0.97, (e.clientX - rect.left) / rect.width));
    const y = Math.max(0.03, Math.min(0.97, (e.clientY - rect.top) / rect.height));
    const pt: [number, number] = [Number(x.toFixed(3)), Number(y.toFixed(3))];
    if (!tapPointA) {
      setTapPointA(pt);
      return;
    }
    setRediscoverBusy(true);
    try {
      await onRediscover({ point_a: tapPointA, point_b: pt });
      setTapMode(false);
      setTapPointA(null);
      setAthleteAPerson("person_1");
    } finally {
      setRediscoverBusy(false);
    }
  };

  const handleSubmit = async () => {
    if (submittedRef.current || busy) return;
    pauseCountdown();
    submittedRef.current = true;
    const tStart = showTrim ? parseMmSs(trimStartStr) : undefined;
    const tEnd = showTrim ? parseMmSs(trimEndStr) : undefined;
    await onConfirm({
      athlete_a_person: athleteAPerson,
      athlete_a_name: nameA.trim() || "Athlete A",
      athlete_b_name: nameB.trim() || "Opponent",
      uniform,
      belt,
      ruleset,
      trim_start_sec: tStart,
      trim_end_sec: tEnd !== undefined && (tStart === undefined || tEnd > tStart) ? tEnd : undefined,
      auto_proceeded: false,
    });
  };

  const personCards: Array<{ key: "person_1" | "person_2"; badge: string; data: IdentityDiscoveryPayload["person_1"] }> = [
    { key: "person_1", badge: "1", data: discovery.person_1 },
    { key: "person_2", badge: "2", data: discovery.person_2 },
  ];

  const isLongVideo = (discovery.video_duration_sec || 0) > 360;

  return (
    <div className="identity-confirm-card" data-testid="identity-confirm-card">
      <div className="identity-confirm-head">
        <strong>Who&apos;s who in this video?</strong>
        {discovery.multi_pair_detected ? (
          <span className="identity-warn-pill" data-testid="multi-pair-warning">
            Multiple pairs detected ({discovery.num_pairs_visible}). Pick your match.
          </span>
        ) : countdown !== null ? (
          <span className="identity-timer-pill" data-testid="identity-auto-timer">
            Auto-starting in {countdown}s
          </span>
        ) : null}
      </div>

      <div className={`identity-keyframe-wrap ${tapMode ? "tap-active" : ""}`}>
        <img
          src={resolveAssetUrl(tapMode ? discovery.raw_keyframe_url : discovery.keyframe_url)}
          alt="Match keyframe"
          className="identity-keyframe-img"
          data-testid="identity-keyframe-img"
          onClick={(e) => void handleKeyframeClick(e)}
        />
        {tapMode && tapPointA && (
          <span
            className="identity-tap-pin"
            style={{ left: `${tapPointA[0] * 100}%`, top: `${tapPointA[1] * 100}%` }}
            aria-hidden="true"
          >
            A
          </span>
        )}
      </div>

      {tapMode && (
        <div className="identity-tap-hint" role="status">
          {tapPointA ? "Now tap Athlete B on the frame." : "Tap Athlete A on the frame."}
        </div>
      )}

      <div className="identity-keyframe-tools">
        <button
          type="button"
          className="mini-btn"
          data-testid="identity-try-frame-btn"
          disabled={rediscoverBusy || busy}
          onClick={() => void handleTryAnotherFrame()}
        >
          {rediscoverBusy ? "Updating..." : "Try another frame"}
        </button>
        <button
          type="button"
          className={`mini-btn ${tapMode ? "active" : ""}`}
          data-testid="identity-tap-mode-btn"
          disabled={rediscoverBusy || busy}
          onClick={() => {
            pauseCountdown();
            setTapMode((v) => !v);
            setTapPointA(null);
          }}
        >
          {tapMode ? "Cancel tap" : "Pick manually"}
        </button>
      </div>

      <div className="identity-portraits-grid">
        {personCards.map(({ key, badge, data }) => {
          const isMe = athleteAPerson === key;
          const markerSummary = [data.uniform_color, ...(data.distinctive_markers || []).slice(0, 2)]
            .filter(Boolean)
            .join(" · ");
          return (
            <div
              key={key}
              className={`identity-portrait-box ${isMe ? "is-athlete-a" : ""}`}
              data-testid={`identity-card-${key}`}
            >
              <div className="identity-portrait-frame">
                <img
                  src={resolveAssetUrl(data.crop_url)}
                  alt={`Athlete ${badge}`}
                  className="identity-portrait-img"
                />
                <span className={`identity-badge-num ${isMe ? "a" : "b"}`}>{isMe ? "A" : "B"}</span>
              </div>
              <button
                type="button"
                className={`mini-btn identity-me-btn ${isMe ? "active" : ""}`}
                data-testid={`identity-pick-${key}`}
                disabled={busy}
                onClick={() => {
                  pauseCountdown();
                  setAthleteAPerson(key);
                }}
              >
                {isMe ? "Athlete A (Me)" : "That's Me"}
              </button>
              <input
                className="input-clean identity-name-input"
                aria-label={isMe ? "Athlete A Name" : "Athlete B Name"}
                placeholder={isMe ? "Your name" : "Opponent name"}
                value={isMe ? nameA : nameB}
                onChange={(e) => {
                  pauseCountdown();
                  if (isMe) setNameA(e.target.value);
                  else setNameB(e.target.value);
                }}
              />
              {markerSummary && <span className="identity-marker-note">{markerSummary}</span>}
            </div>
          );
        })}
      </div>

      <div className="upload-select-row">
        <select
          aria-label="Confirmed Uniform"
          className="input-clean"
          value={uniform}
          onChange={(e) => {
            pauseCountdown();
            setUniform(e.target.value as "gi" | "nogi");
          }}
        >
          <option value="gi">Gi</option>
          <option value="nogi">No-Gi</option>
        </select>
        <select
          aria-label="Confirmed Belt"
          className="input-clean"
          value={belt}
          onChange={(e) => {
            pauseCountdown();
            setBelt(e.target.value as BeltRank);
          }}
        >
          <option value="white">White</option>
          <option value="blue">Blue</option>
          <option value="purple">Purple</option>
          <option value="brown">Brown</option>
          <option value="black">Black</option>
        </select>
        <select
          aria-label="Confirmed Ruleset"
          className="input-clean"
          value={ruleset}
          onChange={(e) => {
            pauseCountdown();
            setRuleset(e.target.value as RulesetId);
          }}
        >
          <option value="ibjjf_v6">IBJJF</option>
          <option value="adcc">ADCC</option>
          <option value="sparring">Sparring</option>
        </select>
      </div>

      {isLongVideo && (
        <div className="identity-trim-wrap">
          <button
            type="button"
            className="legal-link-btn"
            data-testid="identity-trim-toggle"
            onClick={() => {
              pauseCountdown();
              setShowTrim((v) => !v);
            }}
          >
            {showTrim ? "Hide round trim" : `Trim single round (${fmtMmSs(discovery.video_duration_sec)} video)`}
          </button>
          {showTrim && (
            <div className="identity-trim-row" data-testid="identity-trim-inputs">
              <label>
                <span>Start</span>
                <input
                  className="input-clean"
                  aria-label="Trim Start"
                  value={trimStartStr}
                  onChange={(e) => setTrimStartStr(e.target.value)}
                />
              </label>
              <label>
                <span>End</span>
                <input
                  className="input-clean"
                  aria-label="Trim End"
                  value={trimEndStr}
                  onChange={(e) => setTrimEndStr(e.target.value)}
                />
              </label>
            </div>
          )}
        </div>
      )}

      <button
        type="button"
        className="analyze-trigger-btn"
        data-testid="identity-confirm-submit-btn"
        disabled={busy || rediscoverBusy}
        style={{ justifyContent: "center", padding: "0.72rem" }}
        onClick={() => void handleSubmit()}
      >
        {busy ? "Starting analysis..." : "Analyze Match"}
      </button>
    </div>
  );
}
