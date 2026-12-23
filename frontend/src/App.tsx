import { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  api,
  clearBootstrapCache,
  getStoredToken,
  mapAdjudicatedSnapshotToMatch,
  readCachedBootstrap,
  setOnUnauthorizedHandler,
  setStoredToken,
  withAuthUrl,
  writeCachedBootstrap,
} from "./api";
import { EmbeddedReferenceVideo, parseReferenceMedia } from "./components/EmbeddedReferenceVideo";
import { IdentityConfirmCard, type IdentityConfirmValues } from "./components/IdentityConfirmCard";
import { LandingPage } from "./components/LandingPage";
import {
  acquireUploadWakeLock,
  computeUploadPct,
  createUploadSpeedTracker,
  formatUploadProgressLabel,
  putFileResumable,
} from "./upload";
import type {
  AcademyProfile,
  AdminOverviewResponse,
  AuthConfig,
  AuthUser,
  BeltRank,
  ConnectionTestResult,
  FilmStudySummary,
  HighlightReelJobResponse,
  IdentityDiscoveryPayload,
  LocalHardwareStatus,
  LocalVideoFile,
  MatchBucket,
  ModelProfile,
  PersonalCoachingSummary,
  RulesetId,
  ShowcaseEvent,
  ShowcaseMatch,
  SystemStatusResponse,
} from "./types";

declare global {
  interface Window {
    google?: {
      accounts?: {
        id?: {
          initialize: (cfg: {
            client_id: string;
            callback: (resp: { credential?: string }) => void;
          }) => void;
          renderButton: (el: HTMLElement, opts: Record<string, unknown>) => void;
          disableAutoSelect?: () => void;
        };
        oauth2?: {
          initTokenClient: (cfg: {
            client_id: string;
            scope: string;
            callback: (resp: { access_token?: string; error?: string; error_description?: string }) => void;
            error_callback?: (err: { type?: string; message?: string }) => void;
          }) => { requestAccessToken: (opts?: { prompt?: string }) => void };
        };
      };
    };
  }
}

const EMPTY_MATCH_PLACEHOLDER: ShowcaseMatch = {
  id: "",
  pill: "No Match Selected",
  title: "Upload or select a match to begin film study",
  belt: "white",
  belt_label: "IBJJF · Gi",
  regulation_sec: 300,
  video_duration_sec: 300,
  video_start_sec: 0,
  video_end_sec: 300,
  athlete_a: { name: "Athlete A", belt: "white", gi: "white" },
  athlete_b: { name: "Athlete B", belt: "white", gi: "blue" },
  winner: "A",
  win_label: "PTS",
  events: [],
};

function parseClockStr(clockStr: string): number | null {
  const parts = clockStr.trim().split(":");
  if (parts.length !== 2) return null;
  const m = Number(parts[0]);
  const s = Number(parts[1]);
  if (!Number.isFinite(m) || !Number.isFinite(s)) return null;
  return m * 60 + s;
}

function interpolateRemainingClock(currentTime: number, match: ShowcaseMatch): number {
  const anchors: Array<[number, number]> =
    match.clock_anchors && match.clock_anchors.length >= 2
      ? match.clock_anchors
      : (() => {
          const pts: Array<[number, number]> = [[match.video_start_sec, match.regulation_sec]];
          for (const ev of match.events) {
            const parsed = parseClockStr(ev.clock_str);
            if (parsed !== null && ev.video_sec > pts[pts.length - 1][0]) {
              pts.push([ev.video_sec, parsed]);
            }
          }
          if (pts.length === 1) {
            const dur = Math.max(0, match.video_end_sec - match.video_start_sec);
            pts.push([match.video_end_sec, Math.max(0, match.regulation_sec - dur)]);
          }
          return pts;
        })();

  if (currentTime <= anchors[0][0]) return anchors[0][1];
  const last = anchors[anchors.length - 1];
  if (currentTime >= last[0]) return last[1];

  let result = last[1];
  for (let i = 0; i < anchors.length - 1; i += 1) {
    const [t0, c0] = anchors[i];
    const [t1, c1] = anchors[i + 1];
    if (currentTime >= t0 && currentTime <= t1) {
      if (t1 <= t0) return c1;
      const ratio = (currentTime - t0) / (t1 - t0);
      result = Math.max(0, c0 + ratio * (c1 - c0));
      break;
    }
  }
  return result;
}

function formatCountdown(seconds: number): string {
  const clamped = Math.max(0, Math.round(seconds));
  const m = Math.floor(clamped / 60);
  const s = clamped % 60;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function shortAthleteLabel(fullName: string, isAthleteA: boolean): string {
  const parts = fullName.trim().split(/\s+/);
  if (parts.length === 0) return isAthleteA ? "Athlete A" : "Athlete B";
  const first = parts[0];
  if (first === "Caio" || first === "Vitor" || first === "Bruno") return first;
  return parts[parts.length - 1];
}

function formatCallPrefix(ev: ShowcaseEvent, actorLabel: string, isBoth: boolean): string {
  if (ev.call === "PEN #2 EACH") {
    return "2nd penalty each -> +1 Adv to opponent";
  }
  if (isBoth) {
    return "Simultaneous penalty (Both)";
  }
  if (ev.call.includes("DQ") || ev.call.includes("ILLEGAL")) {
    return `Disqualification on ${actorLabel}`;
  }
  if (ev.call.includes("PEN")) {
    return `Penalty on ${actorLabel}`;
  }
  if (ev.call.includes("PTS") || ev.call.includes("ADV")) {
    return `${ev.call} to ${actorLabel}`;
  }
  if (ev.call === "SUBMISSION" || ev.call === "DECISION" || ev.call.includes("GOLD")) {
    return `Won by ${actorLabel}`;
  }
  return actorLabel;
}

const PENALTY_STEPS = [
  { step: 1, label: "1 Warning" },
  { step: 2, label: "2 +1 Adv to opp" },
  { step: 3, label: "3 +2 Pts to opp" },
  { step: 4, label: "4 DQ" },
];

function getInitials(name: string): string {
  const tokens = name.trim().split(/\s+/).filter(Boolean);
  if (tokens.length === 0) return "KM";
  if (tokens.length === 1) return tokens[0].slice(0, 2).toUpperCase();
  return `${tokens[0][0]}${tokens[tokens.length - 1][0]}`.toUpperCase();
}

function BeltSwatch({ belt }: { belt: BeltRank }) {
  return (
    <span className={`belt-swatch ${belt}`} aria-hidden="true">
      <span className="belt-tip" />
    </span>
  );
}

const TITLE_MINOR_WORDS = new Set([
  "a", "an", "and", "as", "at", "by", "for", "from", "in", "into", "of", "on", "or", "the", "to", "with",
]);

function formatCurriculumTitle(raw: string): string {
  const trimmed = (raw || "").trim();
  if (!trimmed) return "";
  const stripped = trimmed
    .replace(/^CTA(?:\s+Online)?(?:\s*\([^)]*\))?\s*[:\-–]\s*/i, "")
    .trim();
  if (!stripped) return trimmed;
  const letters = stripped.replace(/[^A-Za-z]/g, "");
  const isAllCaps = letters.length >= 4 && letters === letters.toUpperCase();
  if (!isAllCaps) return stripped;
  return stripped
    .toLowerCase()
    .split(/\s+/)
    .map((word, idx) => {
      if (word === "bjj" || word === "ibjjf" || word === "dlr" || word === "rdlr" || word === "slx") {
        return word.toUpperCase();
      }
      if (idx > 0 && TITLE_MINOR_WORDS.has(word)) return word;
      return word.charAt(0).toUpperCase() + word.slice(1);
    })
    .join(" ");
}

function extractVideoStartSec(url?: string, explicitSec?: number): number | undefined {
  if (typeof explicitSec === "number" && explicitSec > 0) return Math.floor(explicitSec);
  if (!url || url.trim().toLowerCase().startsWith("local://")) return undefined;
  const m = url.match(/[?&#](?:t|start)=(\d+)/i);
  if (!m) return undefined;
  const val = Number.parseInt(m[1], 10);
  return Number.isFinite(val) && val > 0 ? val : undefined;
}

function formatVideoTimestamp(url?: string, explicitSec?: number): string {
  const sec = extractVideoStartSec(url, explicitSec);
  if (!sec || sec <= 0) return "";
  const hrs = Math.floor(sec / 3600);
  const mins = Math.floor((sec % 3600) / 60);
  const rem = sec % 60;
  if (hrs > 0) {
    return `${hrs}:${String(mins).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
  }
  return `${mins}:${String(rem).padStart(2, "0")}`;
}

function callToneClass(call: string): string {
  if (call.includes("PEN") || call.includes("DQ") || call.includes("ILLEGAL")) return "pen";
  if (call.includes("ADV")) return "adv";
  if (
    call.includes("SUBMISSION") ||
    call.includes("PTS") ||
    call.includes("DECISION") ||
    call.includes("GOLD")
  ) {
    return "win";
  }
  return "";
}

function mapLiveTimelineToEvents(timeline: Array<Record<string, unknown>>): ShowcaseEvent[] {
  let ptsA = 0;
  let advA = 0;
  let penA = 0;
  let ptsB = 0;
  let advB = 0;
  let penB = 0;

  return timeline.map((ev, idx) => {
    const actor = String(ev.actor || "A") === "B" ? "B" : "A";
    const addPts = Number(ev.awarded_points || 0);
    const addAdv = Number(ev.awarded_advantages || 0);
    const addPen = Number(ev.awarded_penalties || 0);
    const oppPts = Number(ev.opponent_bonus_points || 0);
    const oppAdv = Number(ev.opponent_bonus_advantages || 0);

    if (actor === "A") {
      ptsA += addPts;
      advA += addAdv;
      penA += addPen;
      ptsB += oppPts;
      advB += oppAdv;
    } else {
      ptsB += addPts;
      advB += addAdv;
      penB += addPen;
      ptsA += oppPts;
      advA += oppAdv;
    }

    const rawKind = String(ev.raw_kind || "exchange");
    const call =
      addPts > 0
        ? `+${addPts} PTS`
        : addAdv > 0
          ? `+${addAdv} ADV`
          : addPen > 0
            ? `+${addPen} PEN`
            : rawKind.replace(/_/g, " ").toUpperCase();
    const ts = Number(ev.timestamp_sec || 0);
    const recs = (ev.cta_recommendations as Array<Record<string, unknown>>) || [];

    return {
      id: String(ev.event_id || `live-${idx + 1}`),
      video_sec: ts,
      time_str: formatCountdown(ts),
      clock_str: String(ev.match_clock_str || formatCountdown(Math.max(0, 300 - ts))),
      actor,
      call,
      detail: String(ev.position_after || rawKind.replace(/_/g, " ")),
      rule: String(ev.rule_article || "IBJJF Art. 4"),
      cta_url: String(recs[0]?.source_url || "local://bjj-curricula/ibjjf-adult-gi"),
      pts_a: ptsA,
      adv_a: advA,
      pen_a: penA,
      pts_b: ptsB,
      adv_b: advB,
      pen_b: penB,
      control_3s: addPts > 0,
      is_finish: Boolean(ev.ended_match),
    };
  });
}

function compactWinBadge(winLabel: string): string {
  const upper = winLabel.trim().toUpperCase();
  if (upper.includes("SUB")) return "SUB";
  if (upper.includes("DQ")) return "DQ";
  if (upper.includes("DEC")) return "DEC";
  return "WIN";
}

function formatAuthGateError(raw: string): string {
  const lower = raw.toLowerCase();
  if (lower.includes("allowlist") || lower.includes("403") || lower.includes("outside the authorized")) {
    return "This account doesn't have access.";
  }
  if (lower.includes("session expired")) {
    return raw;
  }
  return "Sign-in failed. Please try again.";
}

const PLAYBACK_SPEEDS = [0.25, 0.5, 0.75, 1, 1.5] as const;

function slugifyName(name: string): string {
  return name
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-|-$/g, "");
}

function extractShareTokenFromPath(pathname: string): string {
  const m = pathname.match(/^\/(?:share|s)\/([^/]+)\/?$/);
  return m ? decodeURIComponent(m[1]) : "";
}

function extractMatchIdFromPath(pathname: string): string {
  const m = pathname.match(/^\/m\/([^/]+)\/?$/);
  return m ? decodeURIComponent(m[1]) : "";
}

const LazyHighlightReelModal = lazy(() =>
  import("./components/HighlightReelModal").then((m) => ({ default: m.HighlightReelModal })),
);
const LazyAnnotationStudioView = lazy(() =>
  import("./views/AnnotationStudioView").then((m) => ({ default: m.AnnotationStudioView })),
);
const LazyAdminCurriculaView = lazy(() =>
  import("./views/AdminCurriculaView").then((m) => ({ default: m.AdminCurriculaView })),
);
const LazyAppAdminView = lazy(() =>
  import("./views/AppAdminView").then((m) => ({ default: m.AppAdminView })),
);
const LazyAthleteProfileView = lazy(() => import("./views/AthleteProfileView"));

if (typeof window !== "undefined") {
  if (window.location.pathname === "/admin") {
    void import("./views/AppAdminView");
  } else if (window.location.pathname === "/annotate") {
    void import("./views/AnnotationStudioView");
  } else if (window.location.pathname === "/curricula") {
    void import("./views/AdminCurriculaView");
  } else if (window.location.pathname.startsWith("/athletes")) {
    void import("./views/AthleteProfileView");
  }
}

function buildClientFilmStudySummary(
  matches: ShowcaseMatch[],
  focusAthlete: string,
): FilmStudySummary | null {
  const target = focusAthlete.trim();
  if (!target) return null;
  const targetLower = target.toLowerCase();
  const selected: Array<{ match: ShowcaseMatch; side: "A" | "B" }> = [];

  for (const m of matches) {
    const nameA = (m.athlete_a?.name || "").trim();
    const nameB = (m.athlete_b?.name || "").trim();
    if (nameA.toLowerCase().includes(targetLower)) {
      selected.push({ match: m, side: "A" });
    } else if (nameB.toLowerCase().includes(targetLower)) {
      selected.push({ match: m, side: "B" });
    }
  }
  if (selected.length === 0) return null;

  const first = selected[0];
  const resolvedName =
    (first.side === "A" ? first.match.athlete_a.name : first.match.athlete_b.name) || target;

  let wins = 0;
  let losses = 0;
  let draws = 0;
  let ptsFor = 0;
  let ptsAgainst = 0;
  const patterns: string[] = [];
  const takeaways: string[] = [];
  const ctaLinks: Array<{ title: string; url: string; excerpt?: string; source_kind?: string }> = [];
  const seenUrls = new Set<string>();
  const matchIds: string[] = [];

  for (const { match: m, side } of selected) {
    matchIds.push(m.id);
    if (m.winner === side) {
      wins += 1;
    } else if (m.winner === "A" || m.winner === "B") {
      losses += 1;
    } else {
      draws += 1;
    }

    const evs = m.events || [];
    if (evs.length > 0) {
      const lastEv = evs[evs.length - 1];
      const pa = Number(lastEv.pts_a || 0);
      const pb = Number(lastEv.pts_b || 0);
      if (side === "A") {
        ptsFor += pa;
        ptsAgainst += pb;
      } else {
        ptsFor += pb;
        ptsAgainst += pa;
      }
    }
    for (const ev of evs) {
      if (ev.actor === side) {
        const detail = (ev.detail || "").trim();
        if (detail && !patterns.includes(detail) && patterns.length < 6) {
          patterns.push(detail);
        }
      }
    }

    const athAdvice = side === "A" ? m.coach_summary?.athlete_a : m.coach_summary?.athlete_b;
    for (const cue of athAdvice?.cues || []) {
      const c = cue.trim();
      if (c && !takeaways.includes(c) && takeaways.length < 3) {
        takeaways.push(c);
      }
    }
    for (const link of athAdvice?.cta_links || []) {
      if (link.url && !seenUrls.has(link.url) && ctaLinks.length < 3) {
        seenUrls.add(link.url);
        ctaLinks.push({
          title: link.label || "Curriculum Reference",
          url: link.url,
          excerpt: link.excerpt,
          source_kind: link.source_kind,
        });
      }
    }
    if (ctaLinks.length === 0) {
      for (const ev of evs) {
        if (ev.cta_url && !seenUrls.has(ev.cta_url) && ctaLinks.length < 3) {
          seenUrls.add(ev.cta_url);
          ctaLinks.push({
            title: ev.cta_info?.title || ev.detail || "Curriculum Reference",
            url: ev.cta_url,
            excerpt: ev.cta_info?.excerpt,
            source_kind: ev.cta_info?.source_kind,
          });
        }
      }
    }
  }

  const recordLabel = `${wins}-${losses}${draws ? `-${draws}` : ""}`;
  const summaryText = `${resolvedName}: ${selected.length} matches (${recordLabel}), ${ptsFor} points scored and ${ptsAgainst} points allowed across the selected film study bouts.`;

  return {
    focus_athlete: resolvedName,
    match_count: selected.length,
    record_label: recordLabel,
    combined_points_for: ptsFor,
    combined_points_against: ptsAgainst,
    summary_text: summaryText,
    a_game_patterns: patterns,
    coaching_takeaways: takeaways,
    cta_links: ctaLinks,
    match_ids: matchIds,
  };
}

export function App() {
  const initialBootCache = useMemo(() => readCachedBootstrap(), []);
  const [authConfig, setAuthConfig] = useState<AuthConfig | null>(() => {
    if (typeof window !== "undefined" && initialBootCache?.user?.email) {
      try {
        const raw = window.localStorage.getItem("rm_auth_config_cache_v1");
        if (raw) return JSON.parse(raw) as AuthConfig;
      } catch {
        // Ignore storage errors
      }
    }
    return null;
  });
  const [user, setUser] = useState<AuthUser | null>(() => initialBootCache?.user ?? null);
  const [authBooting, setAuthBooting] = useState<boolean>(() => {
    if (typeof window === "undefined") return false;
    if (initialBootCache?.user?.email) return false;
    const p = window.location.pathname;
    if (
      p === "/privacy" ||
      p === "/terms" ||
      p === "/rules/ibjjf-v6-1" ||
      Boolean(extractShareTokenFromPath(p))
    ) {
      return false;
    }
    return true;
  });
  const [authError, setAuthError] = useState<string>(() => {
    if (typeof window !== "undefined") {
      const params = new URLSearchParams(window.location.search);
      if (params.get("auth_error") === "magic_expired") {
        return "That sign-in link expired. Enter your email for a fresh link.";
      }
    }
    return "";
  });
  const [gisUnavailable, setGisUnavailable] = useState<boolean>(false);

  const [shareToken, setShareToken] = useState<string>(() =>
    typeof window !== "undefined" ? extractShareTokenFromPath(window.location.pathname) : "",
  );
  const [sharedMatch, setSharedMatch] = useState<ShowcaseMatch | null>(null);
  const [sharedAcademyName, setSharedAcademyName] = useState<string>("Academy Library");
  const [shareLoadError, setShareLoadError] = useState<string>("");
  const [shareCopiedMsg, setShareCopiedMsg] = useState<string>("");

  const [uploadModalOpen, setUploadModalOpen] = useState<boolean>(false);
  const [highlightReelOpen, setHighlightReelOpen] = useState<boolean>(false);
  const [readyReelsByMatch, setReadyReelsByMatch] = useState<
    Record<string, HighlightReelJobResponse>
  >({});
  const [inlineReelJob, setInlineReelJob] = useState<HighlightReelJobResponse | null>(null);
  const [inlineReelBusy, setInlineReelBusy] = useState<boolean>(false);
  const [inlineReelError, setInlineReelError] = useState<string>("");
  const inlineReelVideoRef = useRef<HTMLVideoElement | null>(null);
  const inlineReelPollRef = useRef<number | null>(null);
  const autoPlayInlineReelRef = useRef<boolean>(false);
  const [uploadTab, setUploadTab] = useState<"file" | "link" | "live">("file");
  const [profileNameInput, setProfileNameInput] = useState<string>("");
  const [profilePictureInput, setProfilePictureInput] = useState<string>("");
  const [profileBeltInput, setProfileBeltInput] = useState<BeltRank>("white");
  const [profileAcademyInput, setProfileAcademyInput] = useState<string>("");
  const [profileCoachInput, setProfileCoachInput] = useState<string>("");
  const [profileCurriculumInput, setProfileCurriculumInput] = useState<string>("osjj-roadmap");
  const [profileSaveMsg, setProfileSaveMsg] = useState<string>("");
  const [uploadUniform] = useState<"gi" | "nogi">("gi");
  const [uploadBelt] = useState<BeltRank>("white");
  const [uploadAthleteA] = useState<string>("");
  const [uploadAthleteB] = useState<string>("");
  const [uploadGiA] = useState<"white" | "blue" | "black">("white");
  const [uploadGiB] = useState<"white" | "blue" | "black">("blue");
  const [uploadTitle, setUploadTitle] = useState<string>("");
  const [uploadTrimStart, setUploadTrimStart] = useState<string>("");
  const [uploadTrimEnd, setUploadTrimEnd] = useState<string>("");
  const parseTrimTimeToSec = (raw: string): number | undefined => {
    const cleaned = raw.trim();
    if (!cleaned) return undefined;
    if (cleaned.includes(":")) {
      const parts = cleaned.split(":").map((p) => Number(p.trim()));
      if (parts.some((n) => !Number.isFinite(n) || n < 0)) return undefined;
      if (parts.length === 2) return parts[0] * 60 + parts[1];
      if (parts.length === 3) return parts[0] * 3600 + parts[1] * 60 + parts[2];
      return undefined;
    }
    const sec = Number(cleaned);
    return Number.isFinite(sec) && sec >= 0 ? sec : undefined;
  };
  const [uploadRuleset] = useState<RulesetId>("ibjjf_v6");
  const [liveRuleset, setLiveRuleset] = useState<RulesetId>("ibjjf_v6");
  const [driveUrlInput, setDriveUrlInput] = useState<string>("");
  const [uploadProgress, setUploadProgress] = useState<number>(0);
  const [uploadStageLabel, setUploadStageLabel] = useState<string>("");
  const [photosPickerUri, setPhotosPickerUri] = useState<string>("");
  const photosCancelRef = useRef<boolean>(false);
  const [pendingIdentityJob, setPendingIdentityJob] = useState<{
    jobId: string;
    discovery: IdentityDiscoveryPayload;
    defaultNameA?: string;
    defaultNameB?: string;
  } | null>(null);
  const [identityActionBusy, setIdentityActionBusy] = useState<boolean>(false);
  const [repickLoading, setRepickLoading] = useState<boolean>(false);
  const [pendingRemoveMatch, setPendingRemoveMatch] = useState<ShowcaseMatch | null>(null);
  const [removeBusy, setRemoveBusy] = useState<boolean>(false);
  const uploadDiagRef = useRef<{
    startedAt: number;
    fileName?: string;
    fileSizeBytes?: number;
    fileType?: string;
    uploadId?: string;
    uploadStrategy?: string;
    httpStatus?: number;
    responseSnippet?: string;
    errorName?: string;
    errorMessage?: string;
    errorStack?: string;
    breadcrumbs: string[];
  }>({ startedAt: 0, breadcrumbs: [] });

  const recordUploadBreadcrumb = (msg: string) => {
    const diag = uploadDiagRef.current;
    const elapsed = diag.startedAt ? ((Date.now() - diag.startedAt) / 1000).toFixed(1) : "0.0";
    diag.breadcrumbs = [...diag.breadcrumbs.slice(-11), `+${elapsed}s ${msg}`];
  };
  const [uploadError, setUploadError] = useState<string>("");
  const [uploadErrorId, setUploadErrorId] = useState<string>("");
  const [feedbackReportState, setFeedbackReportState] = useState<"idle" | "sending" | "sent" | "failed">("idle");
  const uploadMetaDirtyRef = useRef<boolean>(false);
  const uploadMetaRef = useRef({
    title: "",
    bucket: "my_matches" as MatchBucket,
    uniform: "gi" as "gi" | "nogi",
    belt: "white" as BeltRank,
    ruleset: "ibjjf_v6" as RulesetId,
    athleteA: "",
    athleteB: "",
    giA: "white" as "white" | "blue" | "black",
    giB: "blue" as "white" | "blue" | "black",
  });
  const ytIframeRef = useRef<HTMLIFrameElement | null>(null);
  const [lastShareToken, setLastShareToken] = useState<string>("");
  const [feedbackEventId, setFeedbackEventId] = useState<string | null>(null);
  const [feedbackNote, setFeedbackNote] = useState<string>("");
  const [feedbackBusy, setFeedbackBusy] = useState<boolean>(false);
  const [feedbackSavedId, setFeedbackSavedId] = useState<string | null>(null);

  const [matches, setMatches] = useState<ShowcaseMatch[]>(() => {
    if (initialBootCache?.matches && initialBootCache.matches.length > 0) {
      return initialBootCache.matches;
    }
    if (typeof window !== "undefined" && getStoredToken()) {
      try {
        const raw = window.sessionStorage.getItem("rm_matches_cache_v2");
        if (raw) {
          const parsed = JSON.parse(raw) as ShowcaseMatch[];
          if (Array.isArray(parsed) && parsed.length > 0) return parsed;
        }
      } catch {
        // Ignore storage parse errors
      }
    }
    return [];
  });
  const [activeMatchId, setActiveMatchId] = useState<string>(() => {
    const urlId = typeof window !== "undefined" ? extractMatchIdFromPath(window.location.pathname) : "";
    if (urlId) return urlId;
    if (initialBootCache?.default_match_id) return initialBootCache.default_match_id;
    return "";
  });
  const [currentTime, setCurrentTime] = useState<number>(0);
  const [videoDuration, setVideoDuration] = useState<number>(0);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [isMuted, setIsMuted] = useState<boolean>(false);
  const [playbackRate, setPlaybackRate] = useState<number>(1);
  const [momentLoopActive, setMomentLoopActive] = useState<boolean>(false);
  const [videoLoadedData, setVideoLoadedData] = useState<boolean>(false);
  const [directVideoFallbackIds, setDirectVideoFallbackIds] = useState<Record<string, boolean>>({});
  const prefetchedMatchIdsRef = useRef<Set<string>>(new Set());
  const [videoBuffering, setVideoBuffering] = useState<boolean>(false);
  const [videoError, setVideoError] = useState<boolean>(false);
  const [videoRetryKey, setVideoRetryKey] = useState<number>(0);
  const [seekPreviewUrl, setSeekPreviewUrl] = useState<string>("");
  const [hoveredEventId, setHoveredEventId] = useState<string | null>(null);
  const [selectedEventId, setSelectedEventId] = useState<string>("sf-4");
  const [rulePeekEventId, setRulePeekEventId] = useState<string | null>(null);
  const [ctaPeekEventId, setCtaPeekEventId] = useState<string | null>(null);
  const [ruleVideoOpenEventId, setRuleVideoOpenEventId] = useState<string | null>(null);
  const [coachOpenLinkKey, setCoachOpenLinkKey] = useState<string | null>(null);
  const [referenceModal, setReferenceModal] = useState<{
    title: string;
    subtitle?: string;
    excerpt?: string;
    url: string;
    startSec?: number;
  } | null>(null);
  const [profile, setProfile] = useState<ModelProfile>("local");

  const [settingsOpen, setSettingsOpen] = useState<boolean>(false);
  const [railTab, setRailTab] = useState<"moments" | "reel" | "coach">(() => {
    if (typeof window !== "undefined") {
      const tab = new URLSearchParams(window.location.search).get("tab");
      if (tab === "reel") return "reel";
    }
    return "moments";
  });
  const [demoLoginBusy, setDemoLoginBusy] = useState<boolean>(false);
  const [previewAsUser, setPreviewAsUser] = useState<boolean>(false);
  const [viewMode, setViewMode] = useState<
    "player" | "home" | "athletes" | "admin" | "annotate" | "curricula" | "privacy" | "terms" | "rulebook"
  >(() => {
    if (typeof window === "undefined") return "player";
    const p = window.location.pathname;
    if (p === "/me" || p === "/home") return "home";
    if (p === "/athletes" || p.startsWith("/athletes/")) return "athletes";
    if (p === "/admin") return "admin";
    if (p === "/annotate") return "annotate";
    if (p === "/curricula") return "curricula";
    if (p === "/privacy") return "privacy";
    if (p === "/terms") return "terms";
    if (p === "/rules/ibjjf-v6-1") return "rulebook";
    return "player";
  });
  const [rulebookArticle, setRulebookArticle] = useState<string>(() =>
    typeof window !== "undefined" ? new URLSearchParams(window.location.search).get("article") || "" : "",
  );
  const [rulebookArticles, setRulebookArticles] = useState<
    Array<{ id: string; article: string; title: string; text: string; source_url: string }>
  >([]);
  const [railWidth, setRailWidth] = useState<number>(() => {
    try {
      const saved = Number(localStorage.getItem("rollmetrics_rail_width"));
      if (Number.isFinite(saved) && saved >= 320 && saved <= 680) return saved;
    } catch {
      // Ignore storage errors
    }
    return 420;
  });
  const [filmStudyAthlete, setFilmStudyAthlete] = useState<string>("");
  const [adminOverview, setAdminOverview] = useState<AdminOverviewResponse | null>(null);
  const [adminLoading] = useState<boolean>(false);
  const [uploadBucket, setUploadBucket] = useState<MatchBucket>("my_matches");
  const [personalSummary, setPersonalSummary] = useState<PersonalCoachingSummary | null>(
    () => initialBootCache?.personal_summary ?? null,
  );
  const [sysStatus, setSysStatus] = useState<SystemStatusResponse | null>(null);
  const [ollamaUrlInput, setOllamaUrlInput] = useState<string>("http://127.0.0.1:11434");
  const [ollamaModelInput, setOllamaModelInput] = useState<string>("gemma4:e2b-it-q4_K_M");
  const [geminiKeyInput, setGeminiKeyInput] = useState<string>("");
  const [localTestRes, setLocalTestRes] = useState<ConnectionTestResult | null>(null);
  const [cloudTestRes, setCloudTestRes] = useState<ConnectionTestResult | null>(null);
  const [testingTarget, setTestingTarget] = useState<"local" | "cloud" | null>(null);
  const [configSavedMsg, setConfigSavedMsg] = useState<string>("");
  const [academy, setAcademy] = useState<AcademyProfile | null>(() => {
    const me = initialBootCache?.user;
    if (!me?.email) return null;
    const resolvedCurr =
      me.academy_id === "osjj-roadmap"
        ? "osjj-roadmap"
        : me.academy_id === "cta" || me.is_admin === true
          ? "cta"
          : "osjj-roadmap";
    return {
      academy_id: resolvedCurr,
      academy_name:
        me.academy_name ||
        (resolvedCurr === "cta" ? "Private Academy Curriculum" : "Open Source Curriculum"),
    };
  });
  const [localHardware, setLocalHardware] = useState<LocalHardwareStatus | null>(null);
  const [localFolderInput, setLocalFolderInput] = useState<string>("~/Videos/BJJ");
  const [localVideos, setLocalVideos] = useState<LocalVideoFile[]>([]);
  const [localNotesFolderInput, setLocalNotesFolderInput] = useState<string>("");
  const [localDesktopBusy, setLocalDesktopBusy] = useState<boolean>(false);
  const [localDesktopMsg, setLocalDesktopMsg] = useState<string>("");

  const [urlInput, setUrlInput] = useState<string>("");
  const [ingestBusy, setIngestBusy] = useState<boolean>(false);
  const [liveCameraActive, setLiveCameraActive] = useState<boolean>(false);
  const [liveSimActive, setLiveSimActive] = useState<boolean>(false);
  const [liveSimBlobUrl, setLiveSimBlobUrl] = useState<string | null>(null);
  const [simMatchId, setSimMatchId] = useState<string>("mc9_semifinal");
  const [liveScore, setLiveScore] = useState<{
    ptsA: number;
    advA: number;
    penA: number;
    ptsB: number;
    advB: number;
    penB: number;
    stabKind: string | null;
    stabHeldSec: number;
    finished: boolean;
  }>({
    ptsA: 0,
    advA: 0,
    penA: 0,
    ptsB: 0,
    advB: 0,
    penB: 0,
    stabKind: null,
    stabHeldSec: 0,
    finished: false,
  });
  const [liveEvents, setLiveEvents] = useState<ShowcaseEvent[]>([]);
  const [liveTelemetry, setLiveTelemetry] = useState<{
    latencyMs: number | null;
    modelId: string;
    framesSent: number;
    position: string;
    positionCategory: string;
    cvCascadeActive: boolean;
  }>({
    latencyMs: null,
    modelId: "",
    framesSent: 0,
    position: "Standing",
    positionCategory: "neutral",
    cvCascadeActive: false,
  });

  const videoFrameRef = useRef<HTMLDivElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const scrubberRailRef = useRef<HTMLDivElement | null>(null);
  const scrubbingRef = useRef<boolean>(false);
  const liveStreamRef = useRef<MediaStream | null>(null);
  const liveWsRef = useRef<WebSocket | null>(null);
  const liveLoopTimerRef = useRef<number | null>(null);
  const liveInFlightRef = useRef<boolean>(false);
  const liveInFlightSinceRef = useRef<number>(0);
  const liveLastSentRef = useRef<number>(0);
  const liveCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const gisButtonRef = useRef<HTMLDivElement | null>(null);
  const gisInitializedClientRef = useRef<string>("");
  const bootStartedRef = useRef<boolean>(false);

  const loadWorkspace = useCallback(async (knownUser?: AuthUser | null) => {
    try {
      const boot = await api.getBootstrap(knownUser);
      const me = boot.user;
      setUser(me);
      setProfileNameInput(me.name || "");
      setProfilePictureInput(me.picture || "");
      setProfileBeltInput((me.belt as BeltRank) || "white");
      setProfileAcademyInput(me.academy || (me.teams?.[0] ?? ""));
      setProfileCoachInput(me.coach || "");
      const resolvedCurr =
        me.academy_id === "osjj-roadmap"
          ? "osjj-roadmap"
          : me.academy_id === "cta" || me.is_admin === true
            ? "cta"
            : "osjj-roadmap";
      setProfileCurriculumInput(resolvedCurr);
      setAcademy({
        academy_id: resolvedCurr,
        academy_name:
          me.academy_name ||
          (resolvedCurr === "cta" ? "Private Academy Curriculum" : "IBJJF Gi Curriculum"),
      });
      setMatches(boot.matches);
      if (typeof window !== "undefined" && getStoredToken()) {
        try {
          if (boot.matches.length > 0) {
            window.sessionStorage.setItem("rm_matches_cache_v2", JSON.stringify(boot.matches));
          } else {
            window.sessionStorage.removeItem("rm_matches_cache_v2");
          }
        } catch {
          // Ignore storage quota errors
        }
      }
      if (boot.matches.length > 0) {
        const urlMatchId =
          typeof window !== "undefined" ? extractMatchIdFromPath(window.location.pathname) : "";
        const defId =
          urlMatchId && boot.matches.some((m) => m.id === urlMatchId)
            ? urlMatchId
            : boot.default_match_id || boot.matches[0].id;
        setActiveMatchId(defId);
        const defMatch = boot.matches.find((m) => m.id === defId) || boot.matches[0];
        if (defMatch.events.length > 0) {
          setSelectedEventId(defMatch.events[defMatch.events.length - 1].id);
        }
      } else {
        setActiveMatchId("");
        setSelectedEventId("");
        setViewMode((prev) => (prev === "player" ? "home" : prev));
      }
      if (boot.personal_summary !== undefined) {
        setPersonalSummary(boot.personal_summary);
      } else {
        api
          .getPersonalCoachingSummary()
          .then((gp) => {
            setPersonalSummary(gp);
            writeCachedBootstrap({
              user: me,
              default_match_id: boot.default_match_id,
              matches: boot.matches,
              personal_summary: gp,
            });
          })
          .catch(() => {});
      }
      setAuthError("");
    } catch (err) {
      const msg = (err as Error)?.message || "";
      const lower = msg.toLowerCase();
      const isAuthFailure =
        lower.includes("401") ||
        lower.includes("403") ||
        lower.includes("unauthorized") ||
        lower.includes("allowlist") ||
        lower.includes("outside the authorized") ||
        lower.includes("forbidden") ||
        lower.includes("expired") ||
        lower.includes("invalid");
      if (isAuthFailure) {
        setStoredToken("");
        setUser(null);
      }
      setAuthError(msg);
    } finally {
      setAuthBooting(false);
    }
  }, []);

  useEffect(() => {
    setOnUnauthorizedHandler(() => {
      setStoredToken("");
      setUser(null);
      setAuthBooting(false);
      setAuthError("Session expired. Please sign in again.");
    });
    return () => {
      setOnUnauthorizedHandler(null);
    };
  }, []);

  const navigateViewMode = useCallback(
    (
      next: "player" | "home" | "athletes" | "admin" | "annotate" | "curricula" | "privacy" | "terms",
      matchIdOverride?: string,
    ) => {
      setViewMode(next);
      if (next === "athletes") {
        void api.trackFunnelEvent("athletes_view");
      }
      if (typeof window !== "undefined" && typeof window.history?.pushState === "function") {
        const targetPath =
          next === "home"
            ? "/me"
            : next === "athletes"
              ? matchIdOverride
                ? `/athletes/${encodeURIComponent(matchIdOverride)}`
                : "/athletes"
              : next === "admin"
                ? "/admin"
                : next === "annotate"
                  ? "/annotate"
                  : next === "curricula"
                    ? "/curricula"
                    : next === "privacy"
                      ? "/privacy"
                      : next === "terms"
                        ? "/terms"
                        : next === "player" && matchIdOverride
                          ? `/m/${encodeURIComponent(matchIdOverride)}`
                          : "/";
        if (window.location.pathname !== targetPath) {
          window.history.pushState({ viewMode: next, matchId: matchIdOverride }, "", targetPath);
        }
      }
    },
    [],
  );

  useEffect(() => {
    if (bootStartedRef.current) return;
    const isPublicStaticView =
      Boolean(shareToken) ||
      viewMode === "privacy" ||
      viewMode === "terms" ||
      viewMode === "rulebook";
    if (isPublicStaticView) {
      setAuthBooting(false);
      return;
    }
    bootStartedRef.current = true;

    const redirectLandingToMe = () => {
      if (typeof window === "undefined") return;
      const p = window.location.pathname;
      if (p === "/" || p === "/home" || p === "/me") {
        setViewMode("home");
        if (p !== "/me" && typeof window.history?.replaceState === "function") {
          window.history.replaceState({ viewMode: "home" }, "", "/me");
        }
      }
    };

    const storedToken = getStoredToken();
    if (storedToken) {
      redirectLandingToMe();
      void loadWorkspace();
    }

    api
      .getAuthConfig()
      .then(async (cfg) => {
        setAuthConfig(cfg);
        setProfile(cfg.default_profile || "local");
        if (typeof window !== "undefined") {
          try {
            window.localStorage.setItem("rm_auth_config_cache_v1", JSON.stringify(cfg));
          } catch {
            // Ignore storage errors
          }
        }
        if (storedToken) {
          return;
        }
        if (!cfg.auth_required) {
          setAuthBooting(false);
          void loadWorkspace();
          return;
        }
        if (cfg.has_session === false) {
          setAuthBooting(false);
          return;
        }
        const me = await api.probeSession().catch(() => null);
        if (me?.email) {
          setUser(me);
          redirectLandingToMe();
          setAuthBooting(false);
          void loadWorkspace(me);
        } else {
          setAuthBooting(false);
        }
      })
      .catch((err) => {
        setAuthConfig({
          environment: "local",
          google_client_id: "",
          allow_local_dev_bypass: true,
          auth_required: false,
          public_url: typeof window !== "undefined" ? window.location.origin : "http://127.0.0.1:8090",
          default_profile: "local",
        });
        setAuthBooting(false);
        setAuthError((err as Error).message);
      });
  }, [loadWorkspace, shareToken, viewMode]);

  const isLandingVisible =
    !shareToken &&
    viewMode !== "privacy" &&
    viewMode !== "terms" &&
    viewMode !== "rulebook" &&
    Boolean(authConfig?.auth_required) &&
    !user &&
    !authBooting;

  useEffect(() => {
    if (!isLandingVisible || !authConfig?.google_client_id) return;
    let cancelled = false;
    let attempts = 0;

    const tryMountGis = (): boolean => {
      if (cancelled || !window.google?.accounts?.id || !gisButtonRef.current) return false;
      setGisUnavailable(false);
      if (gisInitializedClientRef.current !== authConfig.google_client_id) {
        window.google.accounts.id.initialize({
          client_id: authConfig.google_client_id,
          callback: (resp) => {
            if (resp.credential) {
              const rawCred = resp.credential;
              const postLoginMode =
                window.location.pathname === "/annotate"
                  ? "annotate"
                  : window.location.pathname === "/curricula"
                    ? "curricula"
                    : window.location.pathname === "/admin"
                      ? "admin"
                      : "home";
              api
                .exchangeGoogleToken(rawCred)
                .then((res) => {
                  setStoredToken(res.token || rawCred);
                  if (res.user) setUser(res.user);
                  navigateViewMode(postLoginMode);
                  void loadWorkspace(res.user);
                })
                .catch(() => {
                  setStoredToken(rawCred);
                  navigateViewMode(postLoginMode);
                  void loadWorkspace();
                });
            }
          },
        });
        gisInitializedClientRef.current = authConfig.google_client_id;
      }
      if (gisButtonRef.current.childElementCount === 0) {
        const slotWidth = Math.min(
          360,
          Math.max(220, Math.floor((gisButtonRef.current.clientWidth || 348) - 2)),
        );
        window.google.accounts.id.renderButton(gisButtonRef.current, {
          theme: "outline",
          size: "large",
          shape: "rectangular",
          width: slotWidth,
        });
      }
      return true;
    };

    if (tryMountGis()) return;

    if (typeof document !== "undefined" && !window.google?.accounts?.id) {
      const existing = document.querySelector<HTMLScriptElement>(
        'script[src="https://accounts.google.com/gsi/client"]',
      );
      if (!existing) {
        const script = document.createElement("script");
        script.src = "https://accounts.google.com/gsi/client";
        script.async = true;
        script.defer = true;
        script.onload = () => {
          tryMountGis();
        };
        script.onerror = () => {
          if (!cancelled) setGisUnavailable(true);
        };
        document.head.appendChild(script);
      } else {
        existing.addEventListener(
          "load",
          () => {
            tryMountGis();
          },
          { once: true },
        );
      }
    }

    const timer = window.setInterval(() => {
      attempts += 1;
      const mounted = tryMountGis();
      if (mounted || attempts >= 25) {
        window.clearInterval(timer);
        if (!mounted && !cancelled && !window.google?.accounts?.id) {
          setGisUnavailable(true);
        }
      }
    }, 150);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [authConfig, isLandingVisible, loadWorkspace, navigateViewMode]);

  useEffect(() => {
    if (!shareToken) {
      setSharedMatch(null);
      setShareLoadError("");
      return;
    }
    let cancelled = false;
    api
      .getSharedMatch(shareToken)
      .then((res) => {
        if (cancelled) return;
        setSharedMatch(res.match);
        setSharedAcademyName(res.academy_name || "Academy Library");
        if (res.match.events.length > 0) {
          setSelectedEventId(res.match.events[0].id);
        }
        if (!res.match.highlight_reel) {
          setRailTab((prev) => (prev === "reel" ? "moments" : prev));
        }
        setShareLoadError("");
      })
      .catch((err) => {
        if (!cancelled) setShareLoadError((err as Error).message || "Shared match not found.");
      });
    return () => {
      cancelled = true;
    };
  }, [shareToken]);

  useEffect(() => {
    const onPopState = () => {
      const p = window.location.pathname;
      const nextShare = extractShareTokenFromPath(p);
      setShareToken(nextShare);
      if (nextShare) return;
      const nextMatchId = extractMatchIdFromPath(p);
      if (nextMatchId) {
        setActiveMatchId(nextMatchId);
        setViewMode("player");
        return;
      }
      setSettingsOpen(false);
      if (p === "/me" || p === "/home") {
        setViewMode("home");
      } else if (p === "/admin") {
        setViewMode("admin");
      } else if (p === "/annotate") {
        setViewMode("annotate");
      } else if (p === "/curricula") {
        setViewMode("curricula");
      } else if (p === "/privacy") {
        setViewMode("privacy");
      } else if (p === "/terms") {
        setViewMode("terms");
      } else {
        setViewMode((prev) =>
          prev === "home" ||
          prev === "admin" ||
          prev === "annotate" ||
          prev === "curricula" ||
          prev === "privacy" ||
          prev === "terms"
            ? "player"
            : prev,
        );
      }
    };
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, []);

  useEffect(() => {
    if (viewMode !== "admin" || !user) return;
    let cancelled = false;
    api
      .getAdminOverview()
      .then((data) => {
        if (!cancelled) setAdminOverview(data);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [viewMode, user]);

  const filmStudyMatches = useMemo(
    () => matches.filter((m) => m.bucket !== "my_matches"),
    [matches],
  );

  const filmStudySummary = useMemo(
    () => buildClientFilmStudySummary(filmStudyMatches, filmStudyAthlete),
    [filmStudyAthlete, filmStudyMatches],
  );

  const filmStudyAthletes = useMemo(() => {
    const counts = new Map<string, number>();
    for (const m of filmStudyMatches) {
      const primary = m.athlete_a.name.trim();
      if (primary) {
        counts.set(primary, (counts.get(primary) || 0) + 1);
      }
    }
    return Array.from(counts.entries())
      .map(([name, count]) => ({ name, count }))
      .sort((a, b) => b.count - a.count || a.name.localeCompare(b.name));
  }, [filmStudyMatches]);

  const filteredFilmStudyMatches = useMemo(() => {
    if (!filmStudyAthlete) return filmStudyMatches;
    return filmStudyMatches.filter(
      (m) => m.athlete_a.name === filmStudyAthlete || m.athlete_b.name === filmStudyAthlete,
    );
  }, [filmStudyAthlete, filmStudyMatches]);

  const activeMatch = useMemo(
    () =>
      shareToken && sharedMatch
        ? sharedMatch
        : matches.find((m) => m.id === activeMatchId) || matches[0] || EMPTY_MATCH_PLACEHOLDER,
    [activeMatchId, matches, shareToken, sharedMatch],
  );

  const labelA = useMemo(() => shortAthleteLabel(activeMatch.athlete_a.name, true), [activeMatch]);
  const labelB = useMemo(() => shortAthleteLabel(activeMatch.athlete_b.name, false), [activeMatch]);

  // Derive live IBJJF scoreboard state synchronized with video.currentTime
  const syncedState = useMemo(() => {
    const passed = activeMatch.events.filter((ev) => currentTime >= ev.video_sec - 0.25);
    const latestPassed = passed.length > 0 ? passed[passed.length - 1] : null;
    const remainingSec = interpolateRemainingClock(currentTime, activeMatch);

    const stabilizingNow = activeMatch.events.some(
      (ev) => ev.control_3s && currentTime >= ev.video_sec - 3.0 && currentTime <= ev.video_sec + 1.5,
    );

    return {
      ptsA: latestPassed ? latestPassed.pts_a : 0,
      advA: latestPassed ? latestPassed.adv_a : 0,
      penA: latestPassed ? latestPassed.pen_a : 0,
      ptsB: latestPassed ? latestPassed.pts_b : 0,
      advB: latestPassed ? latestPassed.adv_b : 0,
      penB: latestPassed ? latestPassed.pen_b : 0,
      finished: Boolean(latestPassed?.is_finish),
      clock: latestPassed?.is_finish ? latestPassed.clock_str : formatCountdown(remainingSec),
      stabilizingNow,
      activeByTimeId: latestPassed?.id || null,
    };
  }, [activeMatch, currentTime]);

  const highlightedEventId = syncedState.activeByTimeId || selectedEventId || activeMatch.events[0]?.id || "";

  const effectiveDuration =
    videoDuration > 0 ? videoDuration : Math.max(1, activeMatch.video_duration_sec);

  const activeHighlightReel =
    readyReelsByMatch[activeMatch.id] || activeMatch.highlight_reel || null;

  const clearInlineReelPoll = useCallback(() => {
    if (inlineReelPollRef.current !== null) {
      window.clearTimeout(inlineReelPollRef.current);
      inlineReelPollRef.current = null;
    }
  }, []);

  useEffect(() => {
    clearInlineReelPoll();
    setInlineReelJob(null);
    setInlineReelBusy(false);
    setInlineReelError("");
    autoPlayInlineReelRef.current = false;
  }, [activeMatch.id, clearInlineReelPoll]);

  useEffect(() => () => clearInlineReelPoll(), [clearInlineReelPoll]);

  useEffect(() => {
    if (railTab !== "reel") {
      inlineReelVideoRef.current?.pause();
      return;
    }
    videoRef.current?.pause();
    if (autoPlayInlineReelRef.current && inlineReelVideoRef.current) {
      autoPlayInlineReelRef.current = false;
      const playPromise = inlineReelVideoRef.current.play();
      if (playPromise && typeof playPromise.catch === "function") {
        void playPromise.catch(() => {});
      }
    }
  }, [railTab, activeHighlightReel?.url]);

  const openInlineReel = useCallback((autoplay = false) => {
    videoRef.current?.pause();
    autoPlayInlineReelRef.current = autoplay;
    setRailTab("reel");
  }, []);

  const pollInlineReelJob = useCallback(
    (jobId: string, matchId: string) => {
      clearInlineReelPoll();
      inlineReelPollRef.current = window.setTimeout(async () => {
        try {
          const next = await api.getHighlightReelJob(jobId);
          setInlineReelJob(next);
          if (next.status === "queued" || next.status === "rendering") {
            pollInlineReelJob(jobId, matchId);
          } else if (next.status === "completed" && next.url) {
            setReadyReelsByMatch((prev) => ({ ...prev, [matchId]: next }));
            setInlineReelJob(null);
          } else if (next.status === "failed") {
            setInlineReelError(next.error || "Highlight reel render failed.");
            setInlineReelJob(null);
          }
        } catch (err) {
          setInlineReelError((err as Error)?.message || "Could not check highlight reel progress.");
          setInlineReelJob(null);
        }
      }, 900);
    },
    [clearInlineReelPoll],
  );

  const handleQuickMakeInlineReel = useCallback(async () => {
    if (!activeMatch?.id || shareToken) return;
    clearInlineReelPoll();
    setInlineReelBusy(true);
    setInlineReelError("");
    setInlineReelJob(null);
    try {
      const created = await api.createHighlightReel({
        match_id: activeMatch.id,
        video_path: activeMatch.video_path,
        aspect_ratio: "9:16",
        athlete_filter: "both",
        smart_crop: true,
        keep_audio: true,
        show_overlays: false,
        show_watermark: true,
        music_track: "boom_bap",
        include_all: false,
      });
      if (created.status === "completed" && created.url) {
        setReadyReelsByMatch((prev) => ({ ...prev, [activeMatch.id]: created }));
      } else if (created.status === "queued" || created.status === "rendering") {
        setInlineReelJob(created);
        pollInlineReelJob(created.job_id, activeMatch.id);
      } else if (created.status === "failed") {
        setInlineReelError(created.error || "Highlight reel render failed.");
      }
    } catch (err) {
      setInlineReelError((err as Error)?.message || "Could not make highlight reel.");
    } finally {
      setInlineReelBusy(false);
    }
  }, [activeMatch, clearInlineReelPoll, pollInlineReelJob, shareToken]);

  const togglePlayPause = useCallback(() => {
    const v = videoRef.current;
    if (!v) return;
    if (v.paused) {
      inlineReelVideoRef.current?.pause();
      const playPromise = v.play();
      if (playPromise && typeof playPromise.catch === "function") {
        void playPromise.catch(() => {
          v.muted = true;
          setIsMuted(true);
          const retry = v.play();
          if (retry && typeof retry.catch === "function") {
            void retry.catch(() => {});
          }
        });
      }
    } else {
      v.pause();
    }
  }, []);

  const toggleMute = () => {
    const v = videoRef.current;
    if (!v) return;
    v.muted = !v.muted;
    setIsMuted(v.muted);
  };

  const toggleFullscreen = () => {
    const frame = videoFrameRef.current;
    const v = videoRef.current as
      | (HTMLVideoElement & {
          webkitEnterFullscreen?: () => void;
          webkitRequestFullscreen?: () => Promise<void> | void;
        })
      | null;
    if (document.fullscreenElement) {
      void document.exitFullscreen?.();
      return;
    }
    if (v && typeof v.webkitEnterFullscreen === "function") {
      v.webkitEnterFullscreen();
      return;
    }
    if (frame && typeof frame.requestFullscreen === "function") {
      void frame.requestFullscreen();
      return;
    }
    if (v && typeof v.webkitRequestFullscreen === "function") {
      void v.webkitRequestFullscreen();
    }
  };

  const cyclePlaybackRate = useCallback(() => {
    setPlaybackRate((prev) => {
      const idx = PLAYBACK_SPEEDS.indexOf(prev as (typeof PLAYBACK_SPEEDS)[number]);
      const next = PLAYBACK_SPEEDS[(idx + 1) % PLAYBACK_SPEEDS.length];
      if (videoRef.current) {
        videoRef.current.playbackRate = next;
      }
      return next;
    });
  }, []);

  const seekByDelta = useCallback(
    (deltaSec: number) => {
      if (liveCameraActive) return;
      const v = videoRef.current;
      const base = v ? v.currentTime || 0 : currentTime;
      const nextSec = Math.max(0, Math.min(effectiveDuration, base + deltaSec));
      setCurrentTime(nextSec);
      if (v) {
        v.currentTime = nextSec;
      }
    },
    [currentTime, effectiveDuration, liveCameraActive],
  );

  const getKeyframeUrl = useCallback(
    (matchId: string, sec: number) => {
      const quantized = (Math.round(Math.max(0, sec) * 2) / 2).toFixed(1);
      if (shareToken) return "";
      return withAuthUrl(`/api/matches/${encodeURIComponent(matchId)}/keyframe?t=${quantized}`);
    },
    [shareToken],
  );

  // Warm DNS/TLS to Google Cloud Storage once logged in with signed direct video URLs.
  useEffect(() => {
    if (typeof document === "undefined" || !user?.email) return;
    if (!matches.some((m) => Boolean(m.direct_video_url))) return;
    if (document.querySelector('link[rel="preconnect"][href="https://storage.googleapis.com"]')) return;
    const link = document.createElement("link");
    link.rel = "preconnect";
    link.href = "https://storage.googleapis.com";
    link.crossOrigin = "anonymous";
    document.head.appendChild(link);
  }, [user?.email, matches]);

  // Prefetch the initial 512 KiB video range + first moment keyframe on match-card hover/press.
  const prefetchMatchMedia = useCallback(
    (match: ShowcaseMatch) => {
      if (typeof window === "undefined" || shareToken || !match?.id) return;
      if (prefetchedMatchIdsRef.current.has(match.id)) return;
      prefetchedMatchIdsRef.current.add(match.id);
      const isDirect = Boolean(match.direct_video_url) && !directVideoFallbackIds[match.id];
      const targetUrl = isDirect
        ? (match.direct_video_url as string)
        : match.video_url
          ? withAuthUrl(match.video_url)
          : withAuthUrl(`/api/matches/${encodeURIComponent(match.id)}/video`);
      void fetch(targetUrl, {
        headers: { Range: "bytes=0-524287" },
        mode: isDirect ? "cors" : "same-origin",
      }).catch(() => {});
      if (match.events?.[0] && typeof Image !== "undefined") {
        const kf = getKeyframeUrl(match.id, match.events[0].video_sec);
        if (kf) {
          const img = new Image();
          img.decoding = "async";
          img.src = kf;
        }
      }
    },
    [directVideoFallbackIds, getKeyframeUrl, shareToken],
  );

  useEffect(() => {
    setVideoLoadedData(false);
  }, [activeMatch?.id]);

  // Sequentially warm moment keyframes for the active match after the active video
  // reaches readyState >= 2 (loadeddata) plus an idle delay so video startup has
  // uncontested network bandwidth.
  useEffect(() => {
    setSeekPreviewUrl("");
    if (
      viewMode !== "player" ||
      !videoLoadedData ||
      !authConfig ||
      (authConfig.auth_required && !user) ||
      shareToken ||
      liveCameraActive ||
      liveSimActive ||
      !activeMatch?.id
    ) {
      return;
    }
    const targets = activeMatch.events
      .slice(0, 12)
      .map((ev) => getKeyframeUrl(activeMatch.id, ev.video_sec))
      .filter(Boolean);
    if (targets.length === 0) return;

    let cancelled = false;
    const startTimer = window.setTimeout(() => {
      const loadNext = (idx: number) => {
        if (cancelled || idx >= targets.length) return;
        const img = new Image();
        img.decoding = "async";
        img.onload = () => loadNext(idx + 1);
        img.onerror = () => loadNext(idx + 1);
        img.src = targets[idx];
      };
      loadNext(0);
    }, 1200);

    return () => {
      cancelled = true;
      window.clearTimeout(startTimer);
    };
  }, [
    activeMatch?.id,
    activeMatch?.events,
    authConfig,
    getKeyframeUrl,
    liveCameraActive,
    liveSimActive,
    shareToken,
    user,
    videoLoadedData,
    viewMode,
  ]);

  const handleSeekToEvent = useCallback(
    (ev: ShowcaseEvent) => {
      setSelectedEventId(ev.id);
      setCurrentTime(ev.video_sec);
      if (videoRef.current && !liveCameraActive) {
        const kfUrl = activeMatch?.id ? getKeyframeUrl(activeMatch.id, ev.video_sec) : "";
        if (kfUrl && !liveSimBlobUrl) {
          setSeekPreviewUrl(kfUrl);
        }
        videoRef.current.currentTime = ev.video_sec;
      } else if (ytIframeRef.current?.contentWindow && !liveCameraActive) {
        ytIframeRef.current.contentWindow.postMessage(
          JSON.stringify({ event: "command", func: "seekTo", args: [ev.video_sec, true] }),
          "*",
        );
      }
      if (typeof window !== "undefined" && window.innerWidth <= 960) {
        videoRef.current?.scrollIntoView?.({ behavior: "smooth", block: "nearest" });
      }
    },
    [activeMatch?.id, getKeyframeUrl, liveCameraActive, liveSimBlobUrl],
  );

  const displayedEventsForKeys = liveSimActive ? liveEvents : activeMatch.events;
  const activeMomentIndexForKeys =
    displayedEventsForKeys.length === 0
      ? -1
      : Math.max(
          0,
          displayedEventsForKeys.findIndex((ev) => ev.id === (selectedEventId || highlightedEventId)),
        );

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName?.toLowerCase();
      if (tag === "input" || tag === "textarea" || tag === "select") return;
      if (e.code === "Space") {
        if (tag === "button") return;
        e.preventDefault();
        togglePlayPause();
        return;
      }
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        seekByDelta(-5);
        return;
      }
      if (e.key === "ArrowRight") {
        e.preventDefault();
        seekByDelta(5);
        return;
      }
      if (e.key === ",") {
        e.preventDefault();
        seekByDelta(-0.04);
        return;
      }
      if (e.key === ".") {
        e.preventDefault();
        seekByDelta(0.04);
        return;
      }
      if (e.key === "[" || e.key === "]") {
        if (displayedEventsForKeys.length === 0) return;
        e.preventDefault();
        const delta = e.key === "[" ? -1 : 1;
        const base = activeMomentIndexForKeys >= 0 ? activeMomentIndexForKeys : 0;
        const nextIdx = (base + delta + displayedEventsForKeys.length) % displayedEventsForKeys.length;
        handleSeekToEvent(displayedEventsForKeys[nextIdx]);
        return;
      }
      if (e.key === "l" || e.key === "L") {
        e.preventDefault();
        setMomentLoopActive((prev) => !prev);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [
    activeMomentIndexForKeys,
    displayedEventsForKeys,
    handleSeekToEvent,
    seekByDelta,
    togglePlayPause,
  ]);

  useEffect(() => {
    if (viewMode !== "rulebook" || !rulebookArticle || rulebookArticles.length === 0) return;
    const timer = window.setTimeout(() => {
      const el = document.querySelector("[data-testid='rulebook-article-highlighted']");
      if (el && typeof el.scrollIntoView === "function") {
        el.scrollIntoView({ behavior: "smooth", block: "center" });
      }
    }, 60);
    return () => window.clearTimeout(timer);
  }, [viewMode, rulebookArticle, rulebookArticles.length]);

  const stopLiveSession = useCallback(() => {
    if (liveLoopTimerRef.current !== null) {
      window.clearInterval(liveLoopTimerRef.current);
      liveLoopTimerRef.current = null;
    }
    if (liveWsRef.current) {
      try {
        liveWsRef.current.close();
      } catch {
        // Ignore close errors
      }
      liveWsRef.current = null;
    }
    if (liveStreamRef.current) {
      liveStreamRef.current.getTracks().forEach((t) => t.stop());
      liveStreamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
      if (!videoRef.current.paused) {
        try {
          videoRef.current.pause();
        } catch {
          // Ignore test environment pause
        }
      }
    }
    if (liveSimBlobUrl) {
      URL.revokeObjectURL(liveSimBlobUrl);
      setLiveSimBlobUrl(null);
    }
    liveInFlightRef.current = false;
    setLiveCameraActive(false);
    setLiveSimActive(false);
  }, [liveSimBlobUrl]);

  useEffect(() => {
    return () => {
      if (liveLoopTimerRef.current !== null) window.clearInterval(liveLoopTimerRef.current);
      liveWsRef.current?.close();
    };
  }, []);

  const handleSelectMatch = (matchId: string) => {
    if (liveCameraActive || liveSimActive) {
      stopLiveSession();
    }
    navigateViewMode("player", matchId);
    setActiveMatchId(matchId);
    setSimMatchId(matchId);
    setCurrentTime(0);
    setVideoDuration(0);
    setVideoLoadedData(false);
    setIsPlaying(false);
    setVideoBuffering(false);
    setVideoError(false);
    setHoveredEventId(null);
    setRulePeekEventId(null);
    const target = matches.find((m) => m.id === matchId);
    if (target && target.events.length > 0) {
      setSelectedEventId(target.events[0].id);
    }
  };

  const seekScrubberAtClientX = (clientX: number) => {
    const rail = scrubberRailRef.current;
    if (!rail || liveCameraActive) return;
    const rect = rail.getBoundingClientRect();
    if (rect.width <= 0) return;
    const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    const nextSec = ratio * effectiveDuration;
    setCurrentTime(nextSec);
    if (videoRef.current) {
      videoRef.current.currentTime = nextSec;
    }
  };

  const closeSettings = useCallback(() => {
    setSettingsOpen(false);
  }, []);

  const handleOpenSettings = async () => {
    setSettingsOpen(true);
    setConfigSavedMsg("");
    try {
      const st = await api.getSystemStatus();
      setSysStatus(st);
      setProfile(authConfig?.environment === "cloud" ? "cloud" : st.active_profile || profile);
      if (st.ollama_base_url) setOllamaUrlInput(st.ollama_base_url);
      const recModel = st.providers?.recommended_local_model || st.models?.ollama_vision_model;
      if (recModel) setOllamaModelInput(recModel);
    } catch {
      // Keep local defaults if offline
    }
    if (authConfig?.environment !== "cloud") {
      api
        .getLocalHardware()
        .then((hw) => setLocalHardware(hw))
        .catch(() => {});
    }
  };

  const handleScanLocalFolder = async () => {
    if (!localFolderInput.trim()) return;
    setLocalDesktopBusy(true);
    setLocalDesktopMsg("");
    try {
      const res = await api.scanLocalFolder(localFolderInput.trim());
      setLocalVideos(res.videos || []);
      setLocalDesktopMsg(`Found ${res.count} local video${res.count === 1 ? "" : "s"}.`);
    } catch (err) {
      setLocalDesktopMsg((err as Error).message || "Folder scan failed.");
    } finally {
      setLocalDesktopBusy(false);
    }
  };

  const handleAnalyzeLocalFile = async (vid: LocalVideoFile) => {
    setLocalDesktopBusy(true);
    setLocalDesktopMsg(`Analyzing ${vid.filename} offline...`);
    try {
      const res = await api.analyzeLocalVideo({
        video_path: vid.path,
        title: vid.filename.replace(/\.[^.]+$/, ""),
        bucket: "my_matches",
      });
      setMatches((prev) => [res.match, ...prev]);
      setActiveMatchId(res.match.id);
      setSettingsOpen(false);
      navigateViewMode("player");
    } catch (err) {
      setLocalDesktopMsg((err as Error).message || "Offline analysis failed.");
    } finally {
      setLocalDesktopBusy(false);
    }
  };

  const handleImportLocalAcademyFolder = async () => {
    if (!localNotesFolderInput.trim()) return;
    setLocalDesktopBusy(true);
    setLocalDesktopMsg("");
    try {
      const res = await api.importLocalAcademyFolder({
        folder_path: localNotesFolderInput.trim(),
        academy_id: academy?.academy_id,
        academy_name: academy?.academy_name,
      });
      setLocalDesktopMsg(`Imported ${res.imported_count} note(s) into ${res.academy_name}.`);
      setLocalNotesFolderInput("");
    } catch (err) {
      setLocalDesktopMsg((err as Error).message || "Folder import failed.");
    } finally {
      setLocalDesktopBusy(false);
    }
  };

  const handleSaveConfig = async (nextProfile?: ModelProfile) => {
    const chosen = nextProfile || profile;
    setProfile(chosen);
    try {
      const saved = await api.saveSystemConfig({
        profile: chosen,
        ollama_base_url: ollamaUrlInput,
        ollama_vision_model: ollamaModelInput,
        gemini_api_key: geminiKeyInput.trim() || undefined,
      });
      setProfile(saved.active_profile);
      setGeminiKeyInput("");
      setConfigSavedMsg(`Saved (${saved.active_profile === "local" ? "Local Ollama" : "Cloud Gemini 4"} active).`);
      const st = await api.getSystemStatus();
      setSysStatus(st);
    } catch (err) {
      setConfigSavedMsg((err as Error).message);
    }
  };

  const handleTestConnection = async (target: "local" | "cloud") => {
    setTestingTarget(target);
    try {
      const res = await api.testConnection({
        target,
        ollama_base_url: ollamaUrlInput,
        ollama_vision_model: ollamaModelInput,
        gemini_api_key: geminiKeyInput.trim() || undefined,
      });
      if (target === "local") {
        setLocalTestRes(res);
        if (res.model) setOllamaModelInput(res.model);
      } else {
        setCloudTestRes(res);
      }
    } finally {
      setTestingTarget(null);
    }
  };

  const autoDemoTriggeredRef = useRef<boolean>(false);

  const handleDemoLogin = async (targetView: "player" | "home" = "home") => {
    setDemoLoginBusy(true);
    setAuthError("");
    try {
      const res = await api.demoLogin();
      if (res.token) {
        setStoredToken(res.token);
      }
      setUser(res.user);
      setPreviewAsUser(false);
      await loadWorkspace(res.user);
      navigateViewMode(targetView);
    } catch (err) {
      setAuthError((err as Error).message || "Demo sign-in failed.");
    } finally {
      setDemoLoginBusy(false);
    }
  };

  useEffect(() => {
    if (typeof window === "undefined") return;
    if (shareToken || user || authBooting || !authConfig?.auth_required) return;
    if (autoDemoTriggeredRef.current || demoLoginBusy) return;
    const p = window.location.pathname;
    const params = new URLSearchParams(window.location.search);
    const wantsPublicDemo =
      p === "/demo" ||
      p === "/m/malfacine_terra_2019" ||
      params.get("demo") === "1";
    if (wantsPublicDemo) {
      autoDemoTriggeredRef.current = true;
      void api.trackFunnelEvent("demo_view");
      void handleDemoLogin("player");
    }
  }, [authBooting, authConfig?.auth_required, demoLoginBusy, shareToken, user]);

  const handleShareMatch = async () => {
    try {
      const res = await api.createShareLink(activeMatch.id);
      setLastShareToken(res.token);
      const origin = typeof window !== "undefined" ? window.location.origin : "";
      const baseShareUrl = origin.startsWith("http") ? `${origin}${res.share_path}` : res.share_url;
      const urlToCopy = railTab === "reel" ? `${baseShareUrl}?tab=reel` : baseShareUrl;
      await navigator.clipboard?.writeText?.(urlToCopy).catch(() => {});
      setShareCopiedMsg("Link copied");
      window.setTimeout(() => setShareCopiedMsg(""), 2500);
    } catch {
      setShareCopiedMsg("Share failed");
      window.setTimeout(() => setShareCopiedMsg(""), 2500);
    }
  };

  const handleRevokeShare = async () => {
    if (!lastShareToken) return;
    try {
      await api.revokeShareLink(lastShareToken);
      setLastShareToken("");
      setShareCopiedMsg("Share revoked");
      window.setTimeout(() => setShareCopiedMsg(""), 2500);
    } catch {
      setShareCopiedMsg("Revoke failed");
      window.setTimeout(() => setShareCopiedMsg(""), 2500);
    }
  };

  const handleDeleteMatch = async (matchId: string) => {
    try {
      await api.deleteMatch(matchId);
      clearBootstrapCache();
      setMatches((prev) => {
        const remaining = prev.filter((m) => m.id !== matchId);
        if (activeMatchId === matchId) {
          setActiveMatchId(remaining[0]?.id || "");
        }
        return remaining;
      });
    } catch {
      // Ignore delete error if match cannot be removed
    }
  };

  const handleMoveMatchBucket = async (matchId: string, targetBucket: MatchBucket) => {
    try {
      await api.updateMatchBucket(matchId, targetBucket);
      clearBootstrapCache();
      setMatches((prev) =>
        prev.map((m) =>
          m.id === matchId
            ? {
                ...m,
                bucket: targetBucket,
                owner_email: targetBucket === "my_matches" ? user?.email || m.owner_email || "" : m.owner_email || "",
              }
            : m,
        ),
      );
    } catch {
      // Ignore move error if unauthorized
    }
  };

  const handleSubmitMomentFeedback = async (eventId: string) => {
    const trimmed = feedbackNote.trim();
    if (!trimmed) return;
    setFeedbackBusy(true);
    try {
      await api.submitMomentFeedback(activeMatch.id, eventId, trimmed);
    } catch {
      // Confirm locally even if offline
    } finally {
      setFeedbackBusy(false);
      setFeedbackEventId(null);
      setFeedbackNote("");
      setFeedbackSavedId(eventId);
    }
  };

  uploadMetaRef.current = {
    title: uploadTitle,
    bucket: uploadBucket,
    uniform: uploadUniform,
    belt: uploadBelt,
    ruleset: uploadRuleset,
    athleteA: uploadAthleteA,
    athleteB: uploadAthleteB,
    giA: uploadGiA,
    giB: uploadGiB,
  };

  const applyPendingUploadMetadata = async (match: ShowcaseMatch): Promise<ShowcaseMatch> => {
    if (!uploadMetaDirtyRef.current) return match;
    const latest = uploadMetaRef.current;
    const patch = {
      title: latest.title.trim() || undefined,
      bucket: latest.bucket,
      uniform: latest.uniform,
      belt: latest.belt,
      ruleset: latest.ruleset,
      athlete_a_name: latest.athleteA.trim() || undefined,
      athlete_b_name: latest.athleteB.trim() || undefined,
      athlete_a_gi: latest.giA,
      athlete_b_gi: latest.giB,
    };
    try {
      const updated = await api.updateMatchMetadata(match.id, patch);
      if (updated?.match) return updated.match;
    } catch {
      // Fallback to local state patch if match is not persisted server-side
    }
    const uniformLabel = latest.uniform === "nogi" ? "No-Gi" : "Gi";
    const nextTitle = latest.title.trim() || match.title;
    return {
      ...match,
      title: nextTitle,
      pill: nextTitle.slice(0, 48),
      bucket: latest.bucket,
      belt: latest.belt,
      belt_label: `${latest.belt.charAt(0).toUpperCase()}${latest.belt.slice(1)} Belt · ${uniformLabel}`,
      athlete_a: {
        ...match.athlete_a,
        name: latest.athleteA.trim() || match.athlete_a.name,
        belt: latest.belt,
        gi: latest.giA,
      },
      athlete_b: {
        ...match.athlete_b,
        name: latest.athleteB.trim() || match.athlete_b.name,
        belt: latest.belt,
        gi: latest.giB,
      },
    };
  };

  const putFileWithProgress = (
    url: string,
    headers: Record<string, string>,
    file: File,
  ): Promise<void> => {
    const isTestEnv = (import.meta as unknown as { env?: { MODE?: string } }).env?.MODE === "test";
    const forceXhrInTest = Boolean(
      typeof window !== "undefined" &&
        (window as unknown as { __RM_USE_XHR_IN_TEST__?: boolean }).__RM_USE_XHR_IN_TEST__,
    );
    if ((isTestEnv && !forceXhrInTest) || typeof XMLHttpRequest === "undefined") {
      return fetch(url, { method: "PUT", headers, body: file }).then((resp) => {
        if (!resp.ok) throw new Error(`Direct upload failed (${resp.status})`);
      });
    }
    return new Promise<void>((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      const speed = createUploadSpeedTracker();
      xhr.open("PUT", url, true);
      Object.entries(headers || {}).forEach(([k, v]) => {
        if (k && v) xhr.setRequestHeader(k, v);
      });
      xhr.upload.onprogress = (ev) => {
        if (!ev.lengthComputable || ev.total <= 0) return;
        const now = Date.now();
        speed.record(ev.loaded, now);
        const pct = computeUploadPct(ev.loaded, ev.total, false);
        const etaSec = speed.estimateRemainingSec(ev.loaded, ev.total, now);
        setUploadProgress(pct);
        setUploadStageLabel(formatUploadProgressLabel(ev.loaded, ev.total, pct, etaSec));
      };
      xhr.onload = () => {
        uploadDiagRef.current.httpStatus = xhr.status;
        uploadDiagRef.current.responseSnippet = (xhr.responseText || "").slice(0, 300);
        if (xhr.status >= 200 && xhr.status < 300) {
          recordUploadBreadcrumb(`xhr.onload status=${xhr.status}`);
          setUploadProgress(100);
          resolve();
        } else {
          recordUploadBreadcrumb(`xhr.onload failed status=${xhr.status}`);
          reject(new Error(`Direct upload failed (${xhr.status})`));
        }
      };
      xhr.onerror = () => {
        uploadDiagRef.current.httpStatus = xhr.status;
        recordUploadBreadcrumb(
          `xhr.onerror status=${xhr.status} readyState=${xhr.readyState} online=${navigator.onLine} vis=${document.visibilityState}`,
        );
        reject(new Error("Upload interrupted (network or screen lock). Keep the screen open while uploading."));
      };
      xhr.onabort = () => {
        recordUploadBreadcrumb("xhr.onabort");
        reject(new Error("Upload aborted."));
      };
      recordUploadBreadcrumb(`xhr.send start (${(file.size / (1024 * 1024)).toFixed(1)} MB)`);
      xhr.send(file);
    });
  };

  const handleDirectUploadFile = async (file: File | null) => {
    if (!file) return;
    uploadMetaDirtyRef.current = false;
    uploadDiagRef.current = {
      startedAt: Date.now(),
      fileName: file.name,
      fileSizeBytes: file.size,
      fileType: file.type || "unknown",
      breadcrumbs: [],
    };
    recordUploadBreadcrumb(`file selected: ${file.name} (${file.type || "unknown"}, ${file.size}B)`);
    setIngestBusy(true);
    setUploadError("");
    setUploadErrorId("");
    setFeedbackReportState("idle");
    setUploadProgress(0);
    setUploadStageLabel("Preparing upload...");
    const releaseWakeLock = acquireUploadWakeLock(recordUploadBreadcrumb);
    try {
      const athA = uploadAthleteA.trim() || user?.name || "Athlete A";
      const athB = uploadAthleteB.trim() || "Opponent";
      const trimStartSec = parseTrimTimeToSec(uploadTrimStart);
      const trimEndSec = parseTrimTimeToSec(uploadTrimEnd);
      void api.trackFunnelEvent("match_uploaded");
      if (trimStartSec !== undefined || trimEndSec !== undefined) {
        void api.trackFunnelEvent("upload_trim_used");
      }
      const init = await api.initUpload({
        filename: file.name,
        content_type: file.type || "video/mp4",
        size_bytes: file.size,
        bucket: uploadBucket,
        uniform: uploadUniform,
        belt: uploadBelt,
        athlete_a_name: athA,
        athlete_b_name: athB,
        athlete_a_gi: uploadGiA,
        athlete_b_gi: uploadGiB,
        title: uploadTitle.trim() || file.name.replace(/\.[^.]+$/, ""),
        ruleset: uploadRuleset,
        ...(trimStartSec !== undefined ? { trim_start_sec: trimStartSec } : {}),
        ...(trimEndSec !== undefined && (trimStartSec === undefined || trimEndSec > trimStartSec)
          ? { trim_end_sec: trimEndSec }
          : {}),
      });
      uploadDiagRef.current.uploadId = init.upload_id;
      uploadDiagRef.current.uploadStrategy = init.upload_strategy;
      recordUploadBreadcrumb(`initUpload ok id=${init.upload_id} strategy=${init.upload_strategy}`);
      setUploadProgress(0);
      setUploadStageLabel(formatUploadProgressLabel(0, file.size, 0, null));
      let newMatch: ShowcaseMatch;
      if (init.upload_strategy === "gcs_resumable" || init.upload_strategy === "gcs_signed_put") {
        if (init.upload_strategy === "gcs_resumable") {
          await putFileResumable({
            url: init.upload_url,
            headers: init.headers,
            file,
            chunkSizeBytes: init.chunk_size_bytes,
            onProgress: ({ loaded, total, pct, etaSec }) => {
              setUploadProgress(pct);
              setUploadStageLabel(formatUploadProgressLabel(loaded, total, pct, etaSec));
            },
            onStatus: (_state, msg) => {
              setUploadStageLabel(msg);
            },
            onBreadcrumb: recordUploadBreadcrumb,
            onHttpStatus: (status, snippet) => {
              uploadDiagRef.current.httpStatus = status;
              if (snippet) uploadDiagRef.current.responseSnippet = snippet;
            },
          });
        } else {
          await putFileWithProgress(init.upload_url, init.headers, file);
        }
        setUploadProgress(0);
        setUploadStageLabel("Analyzing match...");
        const latest = uploadMetaRef.current;
        const completePayload = uploadMetaDirtyRef.current
          ? {
              upload_id: init.upload_id,
              profile,
              async_mode: true,
              pause_for_identity: true,
              title: latest.title.trim() || undefined,
              bucket: latest.bucket,
              uniform: latest.uniform,
              belt: latest.belt,
              ruleset: latest.ruleset,
              athlete_a_name: latest.athleteA.trim() || undefined,
              athlete_b_name: latest.athleteB.trim() || undefined,
              athlete_a_gi: latest.giA,
              athlete_b_gi: latest.giB,
            }
          : { upload_id: init.upload_id, profile, async_mode: true, pause_for_identity: true };
        const done = await api.completeUpload(completePayload);
        if (done.match) {
          newMatch = done.match;
        } else if (done.job_id) {
          const jobResult = await pollAsyncJob(done.job_id, "Analyzing match");
          if (jobResult.awaitingIdentity && jobResult.discovery) {
            setPendingIdentityJob({ jobId: done.job_id, discovery: jobResult.discovery });
            return;
          }
          if (!jobResult.match) {
            throw new Error("Match analysis completed without match data.");
          }
          newMatch = jobResult.match;
        } else {
          throw new Error("Upload completion did not return a match.");
        }
      } else {
        const divisionJson = JSON.stringify({
          ruleset: uploadRuleset,
          uniform: uploadUniform,
          belt: uploadBelt,
          athlete_a_name: athA,
          athlete_b_name: athB,
        });
        const res = await api.analyzeUpload(file, profile, divisionJson);
        newMatch = {
          ...mapAdjudicatedSnapshotToMatch(res, uploadTitle.trim() || file.name.replace(/\.[^.]+$/, "")),
          bucket: uploadBucket,
          owner_email: uploadBucket === "my_matches" ? user?.email || "" : "",
        };
      }
      newMatch = await applyPendingUploadMetadata(newMatch);
      setUploadProgress(100);
      clearBootstrapCache();
      setMatches((prev) => [newMatch, ...prev]);
      setActiveMatchId(newMatch.id);
      navigateViewMode("player");
      setUploadModalOpen(false);
      setUploadTitle("");
    } catch (err) {
      const typed = err as Error & { errorId?: string };
      uploadDiagRef.current.errorName = typed?.name || "Error";
      uploadDiagRef.current.errorMessage = typed?.message || String(err);
      uploadDiagRef.current.errorStack = (typed?.stack || "").slice(0, 800);
      recordUploadBreadcrumb(`catch: ${typed?.name || "Error"}: ${typed?.message || String(err)}`);
      setUploadError(typed.message || "Upload failed.");
      setUploadErrorId(typed.errorId || "");
      setFeedbackReportState("idle");
    } finally {
      releaseWakeLock();
      setIngestBusy(false);
      setUploadProgress(0);
    }
  };

  const handleGoogleDriveImport = async () => {
    if (!driveUrlInput.trim()) return;
    uploadMetaDirtyRef.current = false;
    setIngestBusy(true);
    setUploadError("");
    setUploadErrorId("");
    setFeedbackReportState("idle");
    setUploadProgress(35);
    try {
      const athA = uploadAthleteA.trim() || user?.name || "Athlete A";
      const athB = uploadAthleteB.trim() || "Opponent";
      const trimStartSec = parseTrimTimeToSec(uploadTrimStart);
      const trimEndSec = parseTrimTimeToSec(uploadTrimEnd);
      const done = await api.uploadGoogleDrive({
        drive_url: driveUrlInput.trim(),
        title: uploadTitle.trim() || `${athA} vs. ${athB}`,
        bucket: uploadBucket,
        uniform: uploadUniform,
        belt: uploadBelt,
        athlete_a_name: athA,
        athlete_b_name: athB,
        athlete_a_gi: uploadGiA,
        athlete_b_gi: uploadGiB,
        profile,
        ruleset: uploadRuleset,
        ...(trimStartSec !== undefined ? { trim_start_sec: trimStartSec } : {}),
        ...(trimEndSec !== undefined && (trimStartSec === undefined || trimEndSec > trimStartSec)
          ? { trim_end_sec: trimEndSec }
          : {}),
      });
      const finalMatch = await applyPendingUploadMetadata(done.match);
      setUploadProgress(100);
      clearBootstrapCache();
      setMatches((prev) => [finalMatch, ...prev]);
      setActiveMatchId(finalMatch.id);
      navigateViewMode("player");
      setUploadModalOpen(false);
      setDriveUrlInput("");
      setUploadTitle("");
      setUploadTrimStart("");
      setUploadTrimEnd("");
    } catch (err) {
      const typed = err as Error & { errorId?: string };
      setUploadError(typed.message || "Google Drive import failed.");
      setUploadErrorId(typed.errorId || "");
      setFeedbackReportState("idle");
    } finally {
      setIngestBusy(false);
      setUploadProgress(0);
    }
  };

  const pollAsyncJob = async (
    jobId: string,
    fallbackPrefix: string,
  ): Promise<{
    match?: ShowcaseMatch | null;
    result?: Record<string, unknown> | null;
    awaitingIdentity?: boolean;
    discovery?: IdentityDiscoveryPayload | null;
  }> => {
    let transientErrors = 0;
    while (true) {
      await new Promise((r) => window.setTimeout(r, 900));
      if (typeof document !== "undefined" && document.visibilityState === "hidden") {
        await new Promise<void>((resolve) => {
          const onVis = () => {
            if (document.visibilityState === "visible") {
              document.removeEventListener("visibilitychange", onVis);
              resolve();
            }
          };
          document.addEventListener("visibilitychange", onVis);
        });
        transientErrors = 0;
      }
      try {
        const next = await api.getUploadJob(jobId);
        transientErrors = 0;
        if (next.status === "failed") {
          const termErr = new Error(next.error || "Match analysis failed.") as Error & { terminal?: boolean };
          termErr.terminal = true;
          throw termErr;
        }
        if (next.status === "awaiting_identity" && next.discovery) {
          return { awaitingIdentity: true, discovery: next.discovery };
        }
        if (typeof next.progress === "number") {
          const jobPct = Math.max(0, Math.min(99, Math.round(next.progress)));
          setUploadProgress(jobPct);
          setUploadStageLabel(next.stage ? `${next.stage} (${jobPct}%)` : `${fallbackPrefix} (${jobPct}%)...`);
        }
        if (next.status === "completed") {
          return { match: next.match, result: next.result };
        }
      } catch (err) {
        const typed = err as Error & { status?: number; terminal?: boolean };
        if (typed.terminal || (typeof typed.status === "number" && typed.status >= 400 && typed.status < 500)) {
          throw err;
        }
        transientErrors += 1;
        if (transientErrors > 10) {
          throw err;
        }
      }
    }
  };

  const handleConfirmPendingIdentity = async (values: IdentityConfirmValues) => {
    if (!pendingIdentityJob) return;
    const jobId = pendingIdentityJob.jobId;
    setIdentityActionBusy(true);
    setIngestBusy(true);
    setUploadError("");
    setUploadProgress(50);
    setUploadStageLabel("Analyzing grappling timeline...");
    try {
      await api.confirmUploadIdentity(jobId, values);
      setPendingIdentityJob(null);
      const jobRes = await pollAsyncJob(jobId, "Analyzing match");
      if (!jobRes.match) {
        throw new Error("Match analysis completed without match data.");
      }
      const finalMatch = jobRes.match;
      setUploadProgress(100);
      clearBootstrapCache();
      setMatches((prev) => [finalMatch, ...prev.filter((m) => m.id !== finalMatch.id)]);
      setActiveMatchId(finalMatch.id);
      navigateViewMode("player");
      setUploadModalOpen(false);
    } catch (err) {
      const typed = err as Error & { errorId?: string };
      setUploadError(typed?.message || "Could not complete athlete confirmation.");
      setUploadErrorId(typed?.errorId || "");
    } finally {
      setIdentityActionBusy(false);
      setIngestBusy(false);
      setUploadProgress(0);
    }
  };

  const handleSwapMatchAthletes = async (
    mode: "whole_match" | "from_timestamp" | "confirm_only",
    fromSec = 0,
  ) => {
    if (!activeMatch?.id || shareToken || isDemoUser) return;
    setIdentityActionBusy(true);
    try {
      const res = await api.swapMatchAthletes(activeMatch.id, {
        mode,
        from_timestamp_sec: fromSec,
        confirm_identity: true,
      });
      if (res.match) {
        clearBootstrapCache();
        setMatches((prev) => prev.map((m) => (m.id === res.match.id ? res.match : m)));
      }
    } catch {
      // Ignore swap error on built-in showcase matches
    } finally {
      setIdentityActionBusy(false);
    }
  };

  const handleRepickActiveMatchIdentity = async () => {
    if (!activeMatch?.id || shareToken || isDemoUser) return;
    setIdentityActionBusy(true);
    setRepickLoading(true);
    setPendingIdentityJob(null);
    setUploadError("");
    setUploadModalOpen(true);
    try {
      const res = await api.repickMatchIdentity(activeMatch.id);
      if (res.job_id && res.discovery) {
        setPendingIdentityJob({
          jobId: res.job_id,
          discovery: res.discovery,
          defaultNameA: activeMatch.athlete_a?.name || user?.name || "Athlete A",
          defaultNameB: activeMatch.athlete_b?.name || "Opponent",
        });
      } else {
        setUploadError("Could not detect athletes in this match video.");
      }
    } catch (err) {
      const typed = err as Error;
      setUploadError(typed?.message || "Could not open athlete picker for this match.");
    } finally {
      setRepickLoading(false);
      setIdentityActionBusy(false);
    }
  };

  const requestGooglePhotosAccessToken = (clientId: string): Promise<string> => {
    const ensureGsi = async (): Promise<void> => {
      if (window.google?.accounts?.oauth2?.initTokenClient) return;
      await new Promise<void>((resolve, reject) => {
        const existing = document.querySelector('script[src*="accounts.google.com/gsi/client"]');
        if (existing) {
          existing.addEventListener("load", () => resolve(), { once: true });
          window.setTimeout(() => resolve(), 1500);
          return;
        }
        const script = document.createElement("script");
        script.src = "https://accounts.google.com/gsi/client";
        script.async = true;
        script.defer = true;
        script.onload = () => resolve();
        script.onerror = () => reject(new Error("Could not load Google sign-in script."));
        document.head.appendChild(script);
      });
    };

    return ensureGsi().then(
      () =>
        new Promise<string>((resolve, reject) => {
          const oauth2 = window.google?.accounts?.oauth2;
          if (!oauth2?.initTokenClient) {
            reject(new Error("Google Photos sign-in is not available in this browser."));
            return;
          }
          const client = oauth2.initTokenClient({
            client_id: clientId,
            scope: "https://www.googleapis.com/auth/photospicker.mediaitems.readonly",
            callback: (resp) => {
              if (resp?.access_token) {
                resolve(resp.access_token);
              } else {
                reject(new Error(resp?.error_description || resp?.error || "Google Photos permission was not granted."));
              }
            },
            error_callback: (err) => {
              reject(new Error(err?.message || "Google Photos sign-in was cancelled."));
            },
          });
          client.requestAccessToken();
        }),
    );
  };

  const handleGooglePhotosImport = async () => {
    const clientId = authConfig?.google_client_id?.trim() || "";
    if (!clientId) {
      setUploadError("Google Photos import is not configured on this server.");
      return;
    }
    photosCancelRef.current = false;
    uploadMetaDirtyRef.current = false;
    setIngestBusy(true);
    setUploadError("");
    setUploadErrorId("");
    setFeedbackReportState("idle");
    setUploadProgress(0);
    setUploadStageLabel("Connecting to Google Photos...");
    setPhotosPickerUri("");
    const releaseWakeLock = acquireUploadWakeLock(recordUploadBreadcrumb);
    try {
      const accessToken = await requestGooglePhotosAccessToken(clientId);
      const session = await api.createGooglePhotosSession(accessToken);
      if (!session.session_id || !session.picker_uri) {
        throw new Error("Google Photos did not return a picker session.");
      }
      setPhotosPickerUri(session.picker_uri);
      setUploadStageLabel("Select a video in Google Photos, then return here.");
      window.open(session.picker_uri, "_blank", "noopener,noreferrer");

      const deadline = Date.now() + 10 * 60 * 1000;
      let pickedItem: { id: string; type: string; filename: string; mime_type: string; base_url: string } | null = null;
      while (!photosCancelRef.current && Date.now() < deadline) {
        await new Promise<void>((resolve) => {
          const timer = window.setTimeout(() => {
            document.removeEventListener("visibilitychange", onVis);
            resolve();
          }, 2500);
          const onVis = () => {
            if (document.visibilityState === "visible") {
              window.clearTimeout(timer);
              document.removeEventListener("visibilitychange", onVis);
              resolve();
            }
          };
          document.addEventListener("visibilitychange", onVis);
        });
        if (photosCancelRef.current) return;
        const poll = await api.pollGooglePhotosSession(session.session_id, accessToken);
        if (poll.media_items_set && poll.item?.base_url) {
          pickedItem = poll.item;
          break;
        }
      }
      setPhotosPickerUri("");
      if (photosCancelRef.current) return;
      if (!pickedItem) {
        throw new Error("Timed out waiting for a video selection in Google Photos.");
      }
      setUploadStageLabel(`Importing ${pickedItem.filename} from Google Photos...`);
      setUploadProgress(5);
      const started = await api.importGooglePhotosVideo({
        access_token: accessToken,
        base_url: pickedItem.base_url,
        filename: pickedItem.filename,
        mime_type: pickedItem.mime_type,
        bucket: uploadBucket,
        profile,
        async_mode: true,
        pause_for_identity: true,
      });
      let newMatch: ShowcaseMatch | null | undefined = started.match;
      if (!newMatch && started.job_id) {
        const jobRes = await pollAsyncJob(started.job_id, "Importing from Google Photos");
        if (jobRes.awaitingIdentity && jobRes.discovery) {
          setPendingIdentityJob({ jobId: started.job_id, discovery: jobRes.discovery });
          return;
        }
        newMatch = jobRes.match;
      }
      if (!newMatch) {
        throw new Error("Google Photos import completed without match data.");
      }
      setUploadProgress(100);
      clearBootstrapCache();
      setMatches((prev) => [newMatch!, ...prev]);
      setActiveMatchId(newMatch.id);
      navigateViewMode("player");
      setUploadModalOpen(false);
    } catch (err) {
      const typed = err as Error & { errorId?: string };
      setUploadError(typed?.message || "Google Photos import failed.");
      setUploadErrorId(typed?.errorId || "");
      setFeedbackReportState("idle");
    } finally {
      releaseWakeLock();
      setPhotosPickerUri("");
      setIngestBusy(false);
      setUploadProgress(0);
    }
  };

  const handleAnalyzeUrl = async () => {
    if (!urlInput.trim()) return;
    uploadMetaDirtyRef.current = false;
    setIngestBusy(true);
    setUploadError("");
    setUploadErrorId("");
    setFeedbackReportState("idle");
    setUploadProgress(0);
    setUploadStageLabel("Importing video...");
    const releaseWakeLock = acquireUploadWakeLock(recordUploadBreadcrumb);
    try {
      let res = await api.analyzeUrl(urlInput.trim(), profile, {
        bucket: uploadBucket,
        async_mode: true,
      });
      if (typeof res.job_id === "string" && !res.match && (res.status === "queued" || res.status === "analyzing")) {
        const jobResult = await pollAsyncJob(res.job_id, "Importing video");
        res = jobResult.match
          ? { match: jobResult.match }
          : (jobResult.result || {});
      }
      const serverMatch = res.match as ShowcaseMatch | undefined;
      let customMatch: ShowcaseMatch = serverMatch && serverMatch.id
        ? serverMatch
        : {
            ...mapAdjudicatedSnapshotToMatch(res, "Analyzed Clip"),
            bucket: uploadBucket,
            owner_email: uploadBucket === "my_matches" ? user?.email || "" : "",
          };
      customMatch = await applyPendingUploadMetadata(customMatch);
      setUploadProgress(100);
      clearBootstrapCache();
      setMatches((prev) => [customMatch, ...prev]);
      setActiveMatchId(customMatch.id);
      navigateViewMode("player");
      setUrlInput("");
      setDriveUrlInput("");
      setUploadTitle("");
      setUploadModalOpen(false);
    } catch (err) {
      const typed = err as Error & { errorId?: string };
      setUploadError(typed?.message || "URL analysis failed.");
      setUploadErrorId(typed?.errorId || "");
      setFeedbackReportState("idle");
    } finally {
      releaseWakeLock();
      setIngestBusy(false);
      setUploadProgress(0);
    }
  };

  const handleShareUploadFeedback = async () => {
    setFeedbackReportState("sending");
    try {
      const diag = uploadDiagRef.current;
      const navConn = (typeof navigator !== "undefined"
        ? (navigator as Navigator & { connection?: { effectiveType?: string; downlink?: number; rtt?: number } }).connection
        : undefined);
      await api.submitBugReport({
        error_id: uploadErrorId,
        user_message: uploadError,
        context: {
          action: uploadTab,
          bucket: uploadBucket,
          ruleset: uploadRuleset,
          source_url: (urlInput || driveUrlInput).trim(),
          profile,
          page_url: typeof window !== "undefined" ? window.location.href : "",
          user_agent: typeof navigator !== "undefined" ? navigator.userAgent : "",
          viewport: typeof window !== "undefined" ? `${window.innerWidth}x${window.innerHeight}` : "",
          online: typeof navigator !== "undefined" ? navigator.onLine : true,
          visibility: typeof document !== "undefined" ? document.visibilityState : "",
          connection: navConn
            ? { effectiveType: navConn.effectiveType, downlink: navConn.downlink, rtt: navConn.rtt }
            : undefined,
          file_name: diag.fileName || "",
          file_size_mb: diag.fileSizeBytes ? Number((diag.fileSizeBytes / (1024 * 1024)).toFixed(2)) : undefined,
          file_type: diag.fileType || "",
          upload_id: diag.uploadId || "",
          upload_strategy: diag.uploadStrategy || "",
          upload_progress_pct: uploadProgress,
          upload_stage: uploadStageLabel,
          http_status: diag.httpStatus,
          response_snippet: diag.responseSnippet || "",
          error_name: diag.errorName || "",
          error_stack: diag.errorStack || "",
          breadcrumbs: diag.breadcrumbs,
        },
      });
      setFeedbackReportState("sent");
    } catch {
      setFeedbackReportState("failed");
    }
  };

  const handleProfilePictureFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file || !file.type.startsWith("image/")) return;
    const reader = new FileReader();
    reader.onload = () => {
      const dataUrl = typeof reader.result === "string" ? reader.result : "";
      if (!dataUrl) return;
      const img = new Image();
      img.onload = () => {
        try {
          const size = 128;
          const canvas = document.createElement("canvas");
          canvas.width = size;
          canvas.height = size;
          const ctx = canvas.getContext("2d");
          if (!ctx) {
            setProfilePictureInput(dataUrl);
            return;
          }
          const side = Math.min(img.width, img.height);
          const sx = (img.width - side) / 2;
          const sy = (img.height - side) / 2;
          ctx.drawImage(img, sx, sy, side, side, 0, 0, size, size);
          setProfilePictureInput(canvas.toDataURL("image/jpeg", 0.85));
        } catch {
          setProfilePictureInput(dataUrl);
        }
      };
      img.onerror = () => setProfilePictureInput(dataUrl);
      img.src = dataUrl;
    };
    reader.readAsDataURL(file);
  };

  const handleSaveAthleteProfile = async () => {
    try {
      const acadName =
        profileCurriculumInput === "cta" ? "Private Academy Curriculum" : "IBJJF Gi Curriculum";
      const updated = await api.updateMyProfile({
        name: profileNameInput.trim() || user?.name || "Athlete",
        picture: profilePictureInput.trim(),
        belt: profileBeltInput,
        academy: profileAcademyInput.trim(),
        coach: profileCoachInput.trim(),
        academy_id: profileCurriculumInput,
        academy_name: acadName,
      });
      clearBootstrapCache();
      setUser((prev) => ({ ...(prev || updated), ...updated }));
      setAcademy({ academy_id: profileCurriculumInput, academy_name: acadName });
      await api
        .updateMyAcademy({ academy_id: profileCurriculumInput, academy_name: acadName })
        .catch(() => {});
      void api
        .getMatches()
        .then((cat) => {
          if (cat.matches.length > 0) {
            setMatches(cat.matches);
            try {
              window.sessionStorage.setItem("rm_matches_cache_v2", JSON.stringify(cat.matches));
            } catch {
              // Ignore storage quota errors
            }
          }
        })
        .catch(() => {});
      void api
        .getPersonalCoachingSummary()
        .then((gp) => setPersonalSummary(gp))
        .catch(() => {});
      setProfileSaveMsg("Profile saved.");
    } catch {
      setProfileSaveMsg("Could not save profile.");
    }
  };

  useEffect(() => {
    if (liveCameraActive && viewMode === "player" && videoRef.current && liveStreamRef.current) {
      videoRef.current.srcObject = liveStreamRef.current;
      Promise.resolve(videoRef.current.play()).catch(() => {});
    }
  }, [liveCameraActive, viewMode]);

  const startLiveSim = (targetMatchId: string, localFile?: File | null) => {
    stopLiveSession();
    navigateViewMode("player");
    setUploadModalOpen(false);
    const chosen = matches.find((m) => m.id === targetMatchId) || activeMatch;
    if (!localFile) {
      setActiveMatchId(chosen.id);
    }
    if (localFile) {
      const blobUrl = URL.createObjectURL(localFile);
      setLiveSimBlobUrl(blobUrl);
    } else {
      setLiveSimBlobUrl(null);
    }

    setLiveSimActive(true);
    setLiveCameraActive(false);
    setCurrentTime(0);
    setLiveEvents([]);
    setLiveScore({
      ptsA: 0,
      advA: 0,
      penA: 0,
      ptsB: 0,
      advB: 0,
      penB: 0,
      stabKind: null,
      stabHeldSec: 0,
      finished: false,
    });
    setLiveTelemetry({
      latencyMs: null,
      modelId: profile === "cloud" ? "gemma-4-26b-a4b-it" : ollamaModelInput,
      framesSent: 0,
      position: "Standing",
      positionCategory: "neutral",
      cvCascadeActive: false,
    });

    const wsProto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsPath = withAuthUrl("/ws/live");
    const ws = new WebSocket(`${wsProto}//${window.location.host}${wsPath}`);
    liveWsRef.current = ws;
    liveInFlightRef.current = false;
    liveLastSentRef.current = 0;

    ws.onopen = () => {
      const isNogi = chosen.belt_label.toLowerCase().includes("no-gi");
      const isMaster = chosen.belt_label.toLowerCase().includes("master");
      ws.send(
        JSON.stringify({
          type: "init",
          profile,
          division: {
            ruleset: liveRuleset,
            uniform: liveRuleset === "adcc" || isNogi ? "nogi" : "gi",
            belt: chosen.belt,
            age_division: isMaster ? "master" : "adult",
            duration_sec: chosen.regulation_sec,
            athlete_a_name: chosen.athlete_a.name,
            athlete_b_name: chosen.athlete_b.name,
            locked_athlete: "A",
          },
        }),
      );
    };

    ws.onmessage = (event) => {
      liveInFlightRef.current = false;
      try {
        const msg = JSON.parse(String(event.data || "{}")) as Record<string, unknown>;
        if (msg.type === "pong") return;
        if (msg.type === "error") {
          setLiveTelemetry((prev) => ({
            ...prev,
            position: `Error: ${String(msg.detail || "Live session error")}`,
          }));
          return;
        }
        const sb = (msg.scoreboard as Record<string, unknown>) || msg;
        const a = (sb.athlete_a as Record<string, unknown>) || {};
        const b = (sb.athlete_b as Record<string, unknown>) || {};
        const stab = (msg.active_stabilization as Record<string, unknown> | null) || null;
        const timeline = (sb.timeline as Array<Record<string, unknown>>) || [];

        setLiveScore({
          ptsA: Number(a.points || 0),
          advA: Number(a.advantages || 0),
          penA: Number(a.penalties || 0),
          ptsB: Number(b.points || 0),
          advB: Number(b.advantages || 0),
          penB: Number(b.penalties || 0),
          stabKind: stab ? String(stab.kind || "") : null,
          stabHeldSec: stab ? Number(stab.held_sec || 0) : 0,
          finished: Boolean(sb.ended),
        });
        setLiveEvents(mapLiveTimelineToEvents(timeline));
        setLiveTelemetry((prev) => ({
          latencyMs:
            typeof msg.latency_ms === "number"
              ? msg.latency_ms
              : prev.latencyMs,
          modelId: String(msg.model_id || msg.model_used || prev.modelId || ""),
          framesSent: prev.framesSent,
          position: String(
            msg.position_label || sb.current_position || prev.position || "Standing",
          ),
          positionCategory: String(
            msg.position_category || prev.positionCategory || "neutral",
          ),
          cvCascadeActive:
            typeof msg.cv_cascade_active === "boolean"
              ? msg.cv_cascade_active
              : prev.cvCascadeActive,
        }));
      } catch {
        // Ignore malformed WS payloads
      }
    };

    ws.onerror = () => {
      liveInFlightRef.current = false;
      setLiveTelemetry((prev) => ({ ...prev, position: "Live connection error" }));
    };

    ws.onclose = () => {
      liveInFlightRef.current = false;
    };

    window.setTimeout(() => {
      const v = videoRef.current;
      if (v) {
        v.currentTime = 0;
        v.playbackRate = 1.0;
        void Promise.resolve(v.play?.()).catch(() => {});
      }
    }, 80);

    const captureAndSend = () => {
      const activeWs = liveWsRef.current;
      const v = videoRef.current;
      if (!activeWs || activeWs.readyState !== WebSocket.OPEN || !v) return;
      if (v.readyState > 0 && v.readyState < 2) return;
      const now = Date.now();
      // Minimum 1.5s spacing + strict in-flight backpressure (15s timeout for Gemma 4 vision) (#107, #270)
      if (now - liveLastSentRef.current < 1500) return;
      if (liveInFlightRef.current && now - liveInFlightSinceRef.current < 15000) return;

      let canvas = liveCanvasRef.current;
      if (!canvas) {
        canvas = document.createElement("canvas");
        canvas.width = 640;
        canvas.height = 360;
        liveCanvasRef.current = canvas;
      }
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      try {
        ctx.drawImage(v, 0, 0, canvas.width, canvas.height);
        const dataUrl = canvas.toDataURL("image/jpeg", 0.72);
        const b64 = dataUrl.includes(",") ? dataUrl.split(",", 2)[1] : dataUrl;
        liveInFlightRef.current = true;
        liveInFlightSinceRef.current = now;
        liveLastSentRef.current = now;
        setLiveTelemetry((prev) => ({ ...prev, framesSent: prev.framesSent + 1 }));
        activeWs.send(
          JSON.stringify({
            type: "frame",
            image_b64: b64,
            elapsed_sec: Number((v.currentTime || 0).toFixed(2)),
          }),
        );
      } catch {
        // Ignore canvas draw errors before first frame decodes
      }
    };

    liveLoopTimerRef.current = window.setInterval(captureAndSend, 500);
  };

  const handleStartLiveCamera = async () => {
    stopLiveSession();
    navigateViewMode("player");
    setUploadModalOpen(false);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 } });
      liveStreamRef.current = stream;
      setLiveCameraActive(true);
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await Promise.resolve(videoRef.current.play()).catch(() => {});
      }
    } catch {
      setUploadModalOpen(false);
    }
  };

  const handleSignOut = () => {
    if (videoRef.current && !videoRef.current.paused) {
      try {
        videoRef.current.pause();
      } catch {
        // Ignore unimplemented media pause in headless test environments
      }
    }
    void api.logout().catch(() => {});
    setStoredToken("");
    clearBootstrapCache();
    if (typeof window !== "undefined") {
      try {
        window.localStorage.removeItem("rm_auth_config_cache_v1");
      } catch {
        // Ignore storage errors
      }
    }
    setUser(null);
    setPersonalSummary(null);
    setAuthBooting(false);
    setSettingsOpen(false);
    setUploadModalOpen(false);
    setAuthError("");
    setViewMode("player");
    if (typeof window !== "undefined" && typeof window.history?.replaceState === "function") {
      window.history.replaceState({}, "", "/");
    }
    window.google?.accounts?.id?.disableAutoSelect?.();
  };

  useEffect(() => {
    if (viewMode !== "rulebook" || rulebookArticles.length > 0) return;
    api
      .getIbjjfRulebook()
      .then((res) => setRulebookArticles(res.articles || []))
      .catch(() => {});
  }, [viewMode, rulebookArticles.length]);

  const openRulebookArticle = (article: string) => {
    const clean = (article || "").replace(/^IBJJF\s*/i, "").replace(/^Art\.?\s*/i, "").trim();
    setRulebookArticle(clean);
    setViewMode("rulebook");
    if (typeof window !== "undefined") {
      const url = clean ? `/rules/ibjjf-v6-1?article=${encodeURIComponent(clean)}` : "/rules/ibjjf-v6-1";
      window.history.pushState({}, "", url);
    }
  };

  if (viewMode === "rulebook") {
    const targetNorm = rulebookArticle.toLowerCase();
    return (
      <div className="app-shell legal-shell">
        <main className="legal-page" data-testid="rulebook-page">
          <div className="legal-header">
            <button
              type="button"
              className="legal-brand"
              onClick={() => navigateViewMode("player")}
            >
              <img src="/logo-mark.svg" alt="RollMetrics mark" style={{ width: 24, height: 24 }} />
              <span>RollMetrics</span>
            </button>
            <button
              type="button"
              className="mini-btn"
              data-testid="rulebook-back-btn"
              onClick={() => navigateViewMode("player")}
            >
              ← Back to Match
            </button>
          </div>
          <article className="legal-body">
            <h1>IBJJF Rulebook v6.1</h1>
            <p className="legal-updated">
              Official IBJJF rules reference{rulebookArticle ? ` · Art. ${rulebookArticle}` : ""}
            </p>
            {rulebookArticles.map((art) => {
              const isMatch =
                Boolean(targetNorm) &&
                (art.article.toLowerCase().includes(targetNorm) ||
                  art.title.toLowerCase().includes(targetNorm));
              return (
                <section
                  key={art.id}
                  className={`rulebook-article ${isMatch ? "highlighted" : ""}`}
                  data-testid={isMatch ? "rulebook-article-highlighted" : "rulebook-article"}
                >
                  <div className="rulebook-article-code">{art.article}</div>
                  <h2 style={{ fontSize: "1rem", margin: "0 0 0.35rem" }}>{art.title}</h2>
                  <p style={{ margin: 0 }}>{art.text}</p>
                </section>
              );
            })}
            {rulebookArticles.length === 0 && (
              <p>Loading rulebook...</p>
            )}
          </article>
        </main>
      </div>
    );
  }

  if (viewMode === "privacy" || viewMode === "terms") {
    const isPrivacy = viewMode === "privacy";
    return (
      <div className="app-shell legal-shell">
        <main className="legal-page" data-testid={isPrivacy ? "privacy-page" : "terms-page"}>
          <div className="legal-header">
            <button
              type="button"
              className="legal-brand"
              onClick={() => navigateViewMode("player")}
            >
              <img src="/logo-mark.svg" alt="RollMetrics mark" style={{ width: 24, height: 24 }} />
              <span>RollMetrics</span>
            </button>
            <button
              type="button"
              className="mini-btn"
              data-testid="legal-back-btn"
              onClick={() => navigateViewMode("player")}
            >
              ← Back
            </button>
          </div>
          {isPrivacy ? (
            <article className="legal-body">
              <h1>Privacy Policy</h1>
              <p className="legal-updated">Effective 2026</p>
              <p>
                We collect only the basic account details needed to sign you in and the match videos
                or coaching notes you choose to upload.
              </p>
              <p>
                We use your uploads solely to generate match scoring and coaching summaries for your
                account.
              </p>
              <p>
                Your private uploads remain scoped to your account, we never sell your data, and you
                can request export or deletion of your account and videos at any time by emailing{" "}
                <a href="mailto:privacy@rollmetrics.ca" style={{ color: "#93c5fd" }}>
                  privacy@rollmetrics.ca
                </a>
                .
              </p>
            </article>
          ) : (
            <article className="legal-body">
              <h1>Terms of Service</h1>
              <p className="legal-updated">Effective 2026</p>
              <p>
                RollMetrics is an educational Jiu-Jitsu film-study and scoring tool. Automated
                rulings and coaching summaries are informational only and do not replace official
                referees, coaches, or medical judgment.
              </p>
              <p>
                Only upload videos you have permission to share. You retain ownership of all videos
                and notes you upload.
              </p>
              <p>The service is provided as-is without warranties of any kind.</p>
            </article>
          )}
          <footer className="legal-footer">
            <button
              type="button"
              className={`legal-link-btn ${isPrivacy ? "active" : ""}`}
              aria-current={isPrivacy ? "page" : undefined}
              onClick={() => navigateViewMode("privacy")}
            >
              Privacy
            </button>
            <span>·</span>
            <button
              type="button"
              className={`legal-link-btn ${!isPrivacy ? "active" : ""}`}
              aria-current={!isPrivacy ? "page" : undefined}
              onClick={() => navigateViewMode("terms")}
            >
              Terms
            </button>
          </footer>
        </main>
      </div>
    );
  }

  if (shareToken && !sharedMatch) {
    return (
      <div className="app-shell">
        <div className="auth-gate" data-testid="share-loading-gate">
          <img src="/logo-mark.svg" alt="RollMetrics mark" className="auth-gate-mark" />
          <div className="auth-gate-wordmark">RollMetrics</div>
          <p className="auth-gate-subtitle">
            {shareLoadError || "Loading shared match breakdown..."}
          </p>
          {shareLoadError && (
            <button
              type="button"
              className="mini-btn"
              onClick={() => {
                setShareToken("");
                navigateViewMode("player");
              }}
            >
              Open RollMetrics
            </button>
          )}
        </div>
      </div>
    );
  }

  if (!shareToken && (!authConfig || (authBooting && authConfig.auth_required !== false && !user))) {
    return (
      <div className="app-shell">
        <div className="auth-boot" aria-label="Loading RollMetrics">
          <img src="/logo-mark.svg" alt="RollMetrics mark" style={{ width: 44, height: 44 }} />
        </div>
      </div>
    );
  }

  if (!shareToken && authConfig?.auth_required && !user) {
    return (
      <LandingPage
        gisButtonRef={gisButtonRef}
        authError={authError}
        formatAuthGateError={formatAuthGateError}
        onNavigateLegal={navigateViewMode}
        onDemoLogin={() => void handleDemoLogin()}
        demoLoginBusy={demoLoginBusy}
        gisUnavailable={gisUnavailable}
        appVersion={authConfig.app_version}
        buildSha={authConfig.build_sha}
        onEmailOtpSuccess={(token, authedUser) => {
          if (token) setStoredToken(token);
          setUser(authedUser);
          setAuthBooting(false);
          setAuthError("");
          const postOtpMode =
            typeof window !== "undefined" && window.location.pathname === "/annotate"
              ? "annotate"
              : typeof window !== "undefined" && window.location.pathname === "/curricula"
                ? "curricula"
                : typeof window !== "undefined" && window.location.pathname === "/admin"
                  ? "admin"
                  : "home";
          navigateViewMode(postOtpMode);
          void loadWorkspace(authedUser);
        }}
      />
    );
  }

  const activeYoutubeMedia =
    !liveCameraActive && !liveSimBlobUrl && activeMatch.video_url
      ? parseReferenceMedia(activeMatch.video_url)
      : null;
  const activeYoutubeEmbedUrl =
    activeYoutubeMedia?.kind === "youtube" && activeYoutubeMedia.embedUrl
      ? `${activeYoutubeMedia.embedUrl}&enablejsapi=1&playsinline=1${typeof window !== "undefined" && window.location?.origin ? `&origin=${encodeURIComponent(window.location.origin)}` : ""}`
      : "";

  const fallbackProxyVideoSrc = activeMatch.video_url
    ? shareToken
      ? activeMatch.video_url
      : withAuthUrl(activeMatch.video_url)
    : withAuthUrl(`/api/matches/${activeMatch.id}/video`);
  const useDirectVideo =
    !liveSimBlobUrl &&
    !shareToken &&
    Boolean(activeMatch.direct_video_url) &&
    !directVideoFallbackIds[activeMatch.id];
  const videoSrc = liveSimBlobUrl
    ? liveSimBlobUrl
    : useDirectVideo
      ? (activeMatch.direct_video_url as string)
      : fallbackProxyVideoSrc;

  const posterSrc =
    liveCameraActive || liveSimBlobUrl
      ? undefined
      : activeMatch.poster_url
        ? activeMatch.poster_url
        : activeMatch.video_url
          ? undefined
          : withAuthUrl(`/api/matches/${activeMatch.id}/poster`);

  const displayedEvents = liveSimActive ? liveEvents : activeMatch.events;
  const activeMomentIndex =
    displayedEvents.length === 0
      ? -1
      : Math.max(
          0,
          displayedEvents.findIndex((ev) => ev.id === (selectedEventId || highlightedEventId)),
        );

  const activeCoachSummary = activeMatch.coach_summary || {
    overview: `${activeMatch.athlete_a.name} vs. ${activeMatch.athlete_b.name} (${activeMatch.belt_label}).`,
    athlete_a: {
      name: activeMatch.athlete_a.name,
      gi: activeMatch.athlete_a.gi,
      cues: [
        "Establish first grip before pulling guard or shooting.",
        "Hold scoring positions for a full 3.0 seconds before chaining attacks.",
      ],
      cta_links: [
        {
          label: "IBJJF Gi Guard & Control Fundamentals",
          url: "local://bjj-curricula/ibjjf-adult-gi",
        },
      ],
    },
    athlete_b: {
      name: activeMatch.athlete_b.name,
      gi: activeMatch.athlete_b.gi,
      cues: [
        "Protect inside elbow space early to prevent opponent stabilization.",
        "Stay active in neutral exchanges to avoid stalling penalties.",
      ],
      cta_links: [
        {
          label: "IBJJF Gi Posture & Defense Fundamentals",
          url: "local://bjj-curricula/ibjjf-adult-gi",
        },
      ],
    },
  };

  const handleStepMoment = (delta: -1 | 1) => {
    if (displayedEvents.length === 0) return;
    const base = activeMomentIndex >= 0 ? activeMomentIndex : 0;
    const nextIdx = (base + delta + displayedEvents.length) % displayedEvents.length;
    handleSeekToEvent(displayedEvents[nextIdx]);
  };
  const displayScore = liveSimActive
    ? {
        ptsA: liveScore.ptsA,
        advA: liveScore.advA,
        penA: liveScore.penA,
        ptsB: liveScore.ptsB,
        advB: liveScore.advB,
        penB: liveScore.penB,
        finished: liveScore.finished,
        clock: formatCountdown(Math.max(0, activeMatch.regulation_sec - currentTime)),
        stabilizingNow: Boolean(liveScore.stabKind),
        stabLabel: liveScore.stabKind
          ? `3.0s CONTROL · ${liveScore.stabHeldSec.toFixed(1)}s`
          : "3.0s CONTROL",
      }
    : {
        ...syncedState,
        stabLabel: "3.0s CONTROL",
      };

  const rawAcademyLabel = shareToken ? sharedAcademyName : academy?.academy_name || "IBJJF Gi Curriculum";
  const isOpenSourceLabel =
    previewAsUser ||
    (academy?.academy_id !== "cta" &&
      (rawAcademyLabel === "Open Source Jiu-Jitsu & Roadmap" ||
        rawAcademyLabel === "Open Source Curriculum" ||
        rawAcademyLabel === "Open Source IBJJF Curriculum" ||
        rawAcademyLabel === "Adult IBJJF Gi Curriculum" ||
        rawAcademyLabel === "Academy Library"));
  const academyLabel = isOpenSourceLabel ? "IBJJF Gi Curriculum" : rawAcademyLabel;
  const academyShortLabel =
    academyLabel === "Private Academy Curriculum" ? "Private Curriculum" : academyLabel;
  const academyLinkLabel = academyLabel === "Private Academy Curriculum" ? "Private Academy" : academyLabel;
  const isDemoUser = user?.role === "demo" || user?.auth_mode === "demo_session";

  const progressPct = Math.min(
    100,
    Math.max(0, (currentTime / effectiveDuration) * 100),
  );
  const positionSegments = activeMatch?.position_segments || [];
  const activePositionSegment = positionSegments.find(
    (seg) => currentTime >= seg.t_start && currentTime < seg.t_end,
  ) ?? (positionSegments.length > 0 && currentTime >= positionSegments[positionSegments.length - 1].t_start
    ? positionSegments[positionSegments.length - 1]
    : null);

  return (
    <div className="app-shell">
      {/* 48px Quiet Header: 1) Kamon Lock + RollMetrics  2) Match Pills  3) Belt Chip + Mode Dot */}
      <header className="topbar">
        <button
          type="button"
          className="brand-lockup"
          data-testid="brand-home-btn"
          aria-label="RollMetrics Overview Home"
          onClick={() => {
            if (shareToken) {
              setShareToken("");
              navigateViewMode("player");
            } else {
              navigateViewMode(viewMode === "home" ? "player" : "home");
            }
          }}
        >
          <img src="/logo-mark.svg" alt="RollMetrics Kamon Lock" />
          <span className="brand-wordmark">RollMetrics</span>
        </button>

        {shareToken ? (
          <div className="match-selector-bar" data-testid="shared-breakdown-banner">
            <span className="shared-pill">Shared Breakdown · {activeMatch.pill}</span>
          </div>
        ) : (
        <div className="match-selector-bar">
          <div className="match-select-wrap">
            <select
              aria-label="Match Selector"
              className="match-select"
              value={activeMatch.id}
              onChange={(e) => handleSelectMatch(e.target.value)}
            >
              {matches.length === 0 && (
                <option value="" disabled>
                  No matches yet
                </option>
              )}
              {matches.some((m) => m.bucket === "my_matches") && (
                <optgroup label="My Matches">
                  {matches
                    .filter((m) => m.bucket === "my_matches")
                    .map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.pill}
                      </option>
                    ))}
                </optgroup>
              )}
              <optgroup label="Film Study">
                {matches
                  .filter((m) => m.bucket !== "my_matches")
                  .map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.pill}
                    </option>
                  ))}
              </optgroup>
            </select>
            <span className="match-select-chevron" aria-hidden="true">
              <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round">
                <polyline points="6 9 12 15 18 9" />
              </svg>
            </span>
          </div>
          {liveSimActive || liveCameraActive ? (
            <div className="live-controls-bar">
              <span className="live-sim-badge" data-testid="live-sim-badge">
                <span className="live-dot" aria-hidden="true" />
                {liveSimActive ? "LIVE SIM" : "LIVE CAM"}
              </span>
              <button
                type="button"
                className="stop-live-btn"
                data-testid="stop-live-btn"
                onClick={stopLiveSession}
              >
                Stop Live
              </button>
            </div>
          ) : (
            <>
              <button
                type="button"
                className="analyze-trigger-btn topbar-add-icon-btn"
                aria-label="Analyze or Live Camera"
                title="Add Match"
                data-testid="topbar-add-match-btn"
                onClick={() => {
                  setSimMatchId(activeMatch.id);
                  setUploadTab("file");
                  setUploadError("");
                  setUploadModalOpen(true);
                }}
              >
                <span className="analyze-plus" aria-hidden="true">
                  +
                </span>
              </button>
            </>
          )}
        </div>
        )}

        <div className="topbar-right">
          {shareToken ? (
            <button
              type="button"
              className="mini-btn"
              data-testid="share-open-app-btn"
              onClick={() => {
                setShareToken("");
                navigateViewMode("player");
              }}
            >
              Open App
            </button>
          ) : (
            <>
              <button
                type="button"
                className="user-trigger-btn"
                data-testid="user-profile"
                aria-label="Open Connection and Account Settings"
                onClick={() => void handleOpenSettings()}
              >
                {user?.picture ? (
                  <img src={user.picture} alt={user.name} className="user-avatar" />
                ) : (
                  <span className="user-avatar" aria-hidden="true">
                    {getInitials(user?.name || "Athlete")}
                  </span>
                )}
                <span className="user-name">{user?.name || "Athlete"}</span>
                <span className="settings-gear" aria-hidden="true">
                  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <circle cx="12" cy="12" r="3" />
                    <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33h.08a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51h.08a1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82v.08a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z" />
                  </svg>
                </span>
              </button>
              {(authConfig?.auth_required || user?.auth_mode === "google_id_token") && (
                <button
                  type="button"
                  className="analyze-trigger-btn topbar-signout-btn"
                  data-testid="topbar-signout"
                  onClick={handleSignOut}
                >
                  Sign Out
                </button>
              )}
            </>
          )}
        </div>
      </header>

      {!shareToken && viewMode === "athletes" ? (
        <Suspense fallback={<div className="athlete-profiles-empty">Loading athlete profiles...</div>}>
          <LazyAthleteProfileView
            initialSlug={
              typeof window !== "undefined" && window.location.pathname.startsWith("/athletes/")
                ? decodeURIComponent(window.location.pathname.slice("/athletes/".length))
                : ""
            }
            onSelectMatch={(matchId) => {
              setActiveMatchId(matchId);
              navigateViewMode("player", matchId);
            }}
            onBackHome={() => navigateViewMode("home")}
          />
        </Suspense>
      ) : !shareToken && viewMode === "home" ? (
        <main className="overview-home" data-testid="overview-home">
          {(() => {
            const myMatches = matches.filter((m) => m.bucket === "my_matches");
            const visiblePriorities = (personalSummary?.top_cta_priorities || []).slice(0, 3);
            const watchedCount = personalSummary?.watched_count ?? 0;
            const recordShort = personalSummary?.record
              ? `${personalSummary.record.wins}-${personalSummary.record.losses}`
              : `${myMatches.length}`;
            const subsCount = personalSummary?.record?.subs ?? 0;
            const ptsPair = personalSummary
              ? `${personalSummary.points_scored}-${personalSummary.points_allowed}`
              : "0-0";
            const resolvePoster = (m: ShowcaseMatch) =>
              m.poster_url
                ? m.poster_url
                : withAuthUrl(`/api/matches/${m.id}/poster`);
            const trackStudyVideoWatch = (url: string, title: string) => {
              const curriculumOpt = new URLSearchParams(window.location.search).get("curriculum") || "";
              void api
                .recordWatchedVideo(
                  url,
                  title,
                  curriculumOpt ? { curriculum: curriculumOpt } : undefined,
                )
                .then((res) => {
                  if (res?.personal_summary) {
                    setPersonalSummary(res.personal_summary);
                  }
                })
                .catch(() => {});
            };

            return (
              <>
                <section className="athlete-telemetry-bar" data-testid="athlete-profile-strip">
                  <div className="athlete-telemetry-id">
                    {user?.picture ? (
                      <img src={user.picture} alt={user.name} className="telemetry-avatar" />
                    ) : (
                      <span className="telemetry-avatar" aria-hidden="true">
                        {getInitials(user?.name || "Athlete")}
                      </span>
                    )}
                    <div className="athlete-telemetry-name-wrap">
                      <strong className="athlete-telemetry-name">{user?.name || "Athlete"}</strong>
                      <div className="athlete-telemetry-sub">
                        <BeltSwatch belt={(user?.belt as BeltRank) || "white"} />
                        <span>{user?.academy || user?.teams?.[0] || "Independent"}</span>
                        <button
                          type="button"
                          className="telemetry-edit-btn"
                          data-testid="edit-profile-from-home-btn"
                          aria-label="Edit Profile"
                          onClick={() => void handleOpenSettings()}
                        >
                          Edit
                        </button>
                        <button
                          type="button"
                          className="telemetry-edit-btn"
                          data-testid="open-athletes-from-home-btn"
                          aria-label="Athlete Profiles"
                          onClick={() => navigateViewMode("athletes")}
                        >
                          Athletes
                        </button>
                      </div>
                    </div>
                  </div>
                  <div className="athlete-telemetry-kpis" data-testid="longitudinal-progress-strip">
                    <div className="telemetry-kpi">
                      <span className="telemetry-kpi-val">{recordShort}</span>
                      <span className="telemetry-kpi-label">RECORD</span>
                    </div>
                    <div className="telemetry-kpi">
                      <span className="telemetry-kpi-val">{subsCount}</span>
                      <span className="telemetry-kpi-label">SUBS</span>
                    </div>
                    <div className="telemetry-kpi">
                      <span className="telemetry-kpi-val">{ptsPair}</span>
                      <span className="telemetry-kpi-label">PTS</span>
                    </div>
                  </div>
                </section>

                {visiblePriorities.length > 0 && (
                  <section className="watch-next-section" data-testid="watch-next-section">
                    <div className="overview-library-head">
                      <h2>Watch Next</h2>
                      {watchedCount > 0 && (
                        <span className="watch-next-meta" data-testid="watch-next-count">
                          {watchedCount} watched
                        </span>
                      )}
                    </div>
                    <div className="study-video-list">
                      {visiblePriorities.map((item, idx) => {
                        const ts = formatVideoTimestamp(item.url);
                        const cleanTitle = formatCurriculumTitle(item.title);
                        return (
                          <button
                            key={item.url + item.title}
                            type="button"
                            className="study-video-row"
                            data-testid={`watch-next-video-btn-${idx}`}
                            onClick={() => {
                              setReferenceModal({
                                title: cleanTitle,
                                subtitle: item.source_kind === "text" ? "IBJJF Gi Curriculum" : item.cue,
                                excerpt: item.source_kind === "text" ? item.cue : undefined,
                                url: item.url,
                              });
                              trackStudyVideoWatch(item.url, cleanTitle);
                            }}
                          >
                            <span className="study-row-play" aria-hidden="true">
                              {item.source_kind === "text" ? "§" : "▶"}
                            </span>
                            <span className="study-row-title">{cleanTitle}</span>
                            {item.watched && <span className="study-row-watched">Watched</span>}
                            {ts ? (
                              <span className="study-row-ts">{ts}</span>
                            ) : (
                              <span className="study-row-chevron" aria-hidden="true">›</span>
                            )}
                          </button>
                        );
                      })}
                    </div>
                  </section>
                )}

                <section className="overview-library" data-testid="home-my-matches">
                  <div className="overview-library-head">
                    <h2>My Matches</h2>
                    {!isDemoUser && (
                      <button
                        type="button"
                        className="mini-btn home-add-btn"
                        data-testid="open-upload-modal-btn"
                        onClick={() => {
                          setUploadBucket("my_matches");
                          setUploadTab("file");
                          setSimMatchId(activeMatch.id);
                          setUploadError("");
                          setUploadModalOpen(true);
                        }}
                      >
                        + Add Match
                      </button>
                    )}
                  </div>
                  <div className="match-poster-grid">
                    {myMatches.length === 0 ? (
                      <div className="empty-library-note" data-testid="empty-my-matches" style={{ color: "var(--text-secondary)", fontSize: "0.86rem", padding: "0.6rem 0" }}>
                        No matches yet. Add a match video to start your library.
                      </div>
                    ) : (
                      myMatches.map((m, mIdx) => (
                        <div
                          key={m.id}
                          className="match-library-card match-poster-card"
                          data-testid={`home-match-${m.id}`}
                          onMouseEnter={() => prefetchMatchMedia(m)}
                          onPointerDown={() => prefetchMatchMedia(m)}
                          onClick={() => handleSelectMatch(m.id)}
                        >
                          <button
                            type="button"
                            className="match-poster-open-btn"
                            onClick={(e) => {
                              e.stopPropagation();
                              handleSelectMatch(m.id);
                            }}
                          >
                            <div className="match-poster-frame">
                              <img
                                src={resolvePoster(m)}
                                alt={m.pill}
                                className="match-poster-img"
                                loading={mIdx < 3 ? "eager" : "lazy"}
                                onError={(e) => {
                                  const img = e.currentTarget as HTMLImageElement;
                                  img.style.display = "none";
                                  img.parentElement?.classList.add("no-poster");
                                }}
                              />
                              <span className="poster-win-badge">{compactWinBadge(m.win_label)}</span>
                              <span className={`poster-belt-stripe ${m.belt}`} aria-hidden="true" />
                            </div>
                          </button>
                          <div className="match-poster-foot">
                            <span className="match-poster-title">{m.pill}</span>
                            {!isDemoUser && (
                              <div className="match-poster-actions">
                                <button
                                  type="button"
                                  className="match-card-action-btn"
                                  data-testid={`move-match-${m.id}`}
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    void handleMoveMatchBucket(m.id, "film_study");
                                  }}
                                >
                                  → Film Study
                                </button>
                                <button
                                  type="button"
                                  aria-label={`Remove ${m.pill}`}
                                  title="Remove match"
                                  className="match-card-action-btn match-card-trash-btn danger"
                                  data-testid={`delete-match-${m.id}`}
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    setPendingRemoveMatch(m);
                                  }}
                                >
                                  <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                                    <polyline points="3 6 5 6 21 6" />
                                    <path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6" />
                                    <path d="M10 11v6" />
                                    <path d="M14 11v6" />
                                    <path d="M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2" />
                                  </svg>
                                </button>
                              </div>
                            )}
                          </div>
                        </div>
                      ))
                    )}
                  </div>
                </section>

                <section className="overview-library" data-testid="home-film-study">
                  <div className="overview-library-head">
                    <div style={{ display: "flex", alignItems: "center", gap: "0.65rem", flexWrap: "wrap" }}>
                      <h2>Film Study</h2>
                      {!isDemoUser && (
                        <button
                          type="button"
                          className="mini-btn home-add-btn"
                          data-testid="add-film-study-btn"
                          onClick={() => {
                            setUploadBucket("film_study");
                            setUploadTab("file");
                            setSimMatchId(activeMatch.id);
                            setUploadError("");
                            setUploadModalOpen(true);
                          }}
                        >
                          + Add Study
                        </button>
                      )}
                    </div>
                    <div className="film-study-filters" role="group" aria-label="Filter Film Study by athlete">
                      <button
                        type="button"
                        data-testid="film-study-filter-all"
                        className={`filter-chip ${filmStudyAthlete === "" ? "active" : ""}`}
                        onClick={() => setFilmStudyAthlete("")}
                      >
                        All ({filmStudyMatches.length})
                      </button>
                      {filmStudyAthletes.map((a) => (
                        <button
                          key={a.name}
                          type="button"
                          data-testid={`film-study-filter-${slugifyName(a.name)}`}
                          className={`filter-chip ${filmStudyAthlete === a.name ? "active" : ""}`}
                          onClick={() => setFilmStudyAthlete(a.name)}
                        >
                          {a.name} ({a.count})
                        </button>
                      ))}
                    </div>
                  </div>

                  {filmStudyAthlete && filmStudySummary && (
                    <div className="scouting-card compact-scouting-card" data-testid="film-study-scouting-card">
                      <div className="overview-library-head">
                        <strong className="scouting-athlete-title">
                          {filmStudySummary.focus_athlete}
                        </strong>
                        <div className="gameplan-stats">
                          <span className="win-pill">{filmStudySummary.record_label}</span>
                          <span className="gameplan-stat-muted">
                            {filmStudySummary.combined_points_for}-{filmStudySummary.combined_points_against} pts
                          </span>
                        </div>
                      </div>
                      {filmStudySummary.cta_links.length > 0 && (
                        <div className="study-video-list">
                          {filmStudySummary.cta_links.slice(0, 3).map((item, idx) => {
                            const ts = formatVideoTimestamp(item.url);
                            const cleanTitle = formatCurriculumTitle(item.title);
                            return (
                              <button
                                key={item.url + item.title}
                                type="button"
                                className="study-video-row"
                                data-testid={`scouting-video-btn-${idx}`}
                                onClick={() => {
                                  setReferenceModal({
                                    title: cleanTitle,
                                    subtitle: filmStudySummary.focus_athlete,
                                    excerpt: item.excerpt,
                                    url: item.url,
                                  });
                                  trackStudyVideoWatch(item.url, cleanTitle);
                                }}
                              >
                                <span className="study-row-play" aria-hidden="true">
                                  {item.source_kind === "text" ? "§" : "▶"}
                                </span>
                                <span className="study-row-title">{cleanTitle}</span>
                                {ts && <span className="study-row-ts">{ts}</span>}
                              </button>
                            );
                          })}
                        </div>
                      )}
                    </div>
                  )}

                  <div className="match-poster-grid">
                    {filteredFilmStudyMatches.length === 0 ? (
                      <div className="empty-library-note" data-testid="empty-film-study" style={{ color: "var(--text-secondary)", fontSize: "0.86rem", padding: "0.6rem 0" }}>
                        No film study matches yet. Add a clip to start your study library.
                      </div>
                    ) : (
                      filteredFilmStudyMatches.map((m, mIdx) => (
                        <div
                          key={m.id}
                          className="match-library-card match-poster-card"
                          data-testid={`home-match-${m.id}`}
                          onMouseEnter={() => prefetchMatchMedia(m)}
                          onPointerDown={() => prefetchMatchMedia(m)}
                          onClick={() => handleSelectMatch(m.id)}
                        >
                          <button
                            type="button"
                            className="match-poster-open-btn"
                            onClick={(e) => {
                              e.stopPropagation();
                              handleSelectMatch(m.id);
                            }}
                          >
                            <div className="match-poster-frame">
                              <img
                                src={resolvePoster(m)}
                                alt={m.pill}
                                className="match-poster-img"
                                loading={mIdx < 3 ? "eager" : "lazy"}
                                onError={(e) => {
                                  const img = e.currentTarget as HTMLImageElement;
                                  img.style.display = "none";
                                  img.parentElement?.classList.add("no-poster");
                                }}
                              />
                              <span className="poster-win-badge">{compactWinBadge(m.win_label)}</span>
                              <span className={`poster-belt-stripe ${m.belt}`} aria-hidden="true" />
                            </div>
                          </button>
                          <div className="match-poster-foot">
                            <span className="match-poster-title">{m.pill}</span>
                            {!isDemoUser && (
                              <div className="match-poster-actions">
                                <button
                                  type="button"
                                  className="match-card-action-btn"
                                  data-testid={`move-match-${m.id}`}
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    void handleMoveMatchBucket(m.id, "my_matches");
                                  }}
                                >
                                  → My Matches
                                </button>
                                <button
                                  type="button"
                                  aria-label={`Remove ${m.pill}`}
                                  title="Remove match"
                                  className="match-card-action-btn match-card-trash-btn danger"
                                  data-testid={`delete-match-${m.id}`}
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    setPendingRemoveMatch(m);
                                  }}
                                >
                                  <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                                    <polyline points="3 6 5 6 21 6" />
                                    <path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6" />
                                    <path d="M10 11v6" />
                                    <path d="M14 11v6" />
                                    <path d="M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2" />
                                  </svg>
                                </button>
                              </div>
                            )}
                          </div>
                        </div>
                      ))
                    )}
                  </div>
                </section>
              </>
            );
          })()}
          <footer
            data-testid="build-stamp-home"
            className="overview-footer-row"
          >
            <span>RollMetrics</span>
            <span className="legal-links-row" data-testid="home-legal-links">
              <a
                href="https://github.com/rollmetrics/rollmetrics/issues"
                target="_blank"
                rel="noreferrer"
                className="legal-link-btn"
                data-testid="home-github-issues-link"
                style={{ textDecoration: "none" }}
              >
                GitHub · Report an Issue
              </a>
              <span>·</span>
              <button
                type="button"
                className="legal-link-btn"
                onClick={() => navigateViewMode("privacy")}
              >
                Privacy
              </button>
              <span>·</span>
              <button
                type="button"
                className="legal-link-btn"
                onClick={() => navigateViewMode("terms")}
              >
                Terms
              </button>
            </span>
          </footer>
        </main>
      ) : !shareToken && viewMode === "annotate" ? (
        <Suspense fallback={<main className="admin-dashboard admin-suspense-shell" aria-busy="true" />}>
          <LazyAnnotationStudioView onBack={() => navigateViewMode("player")} />
        </Suspense>
      ) : !shareToken && viewMode === "curricula" ? (
        <Suspense fallback={<main className="admin-dashboard admin-suspense-shell" aria-busy="true" />}>
          <LazyAdminCurriculaView onBack={() => navigateViewMode("admin")} />
        </Suspense>
      ) : !shareToken && viewMode === "admin" ? (
        <Suspense fallback={<main className="admin-dashboard admin-suspense-shell" aria-busy="true" />}>
          <LazyAppAdminView
            adminOverview={adminOverview}
            adminLoading={adminLoading}
            authConfig={authConfig}
            onOpenCurricula={() => navigateViewMode("curricula")}
            onBackToApp={() => navigateViewMode("player")}
          />
        </Suspense>
      ) : (
        /* Single-Screen Stage: 100dvh Zero-Scroll Desktop Fit with Resizable Moments Panel */
        <main
          className="arena-stage resizable-stage"
          style={{ ["--rail-width" as string]: `${railWidth}px` }}
        >
        <section className="video-column" aria-label="Match Video and Scoreboard">
          {/* Single-Row Swiss Broadcast Scoreboard Strip above video */}
          <div className="scoreboard-strip scoreboard-broadcast-bar" aria-label="IBJJF Scoreboard">
            <div className="broadcast-side broadcast-side-a" data-testid="row-athlete-a">
              <div className="broadcast-athlete">
                {activeMatch.athlete_a.avatar_url ? (
                  <img
                    src={shareToken ? activeMatch.athlete_a.avatar_url : withAuthUrl(activeMatch.athlete_a.avatar_url)}
                    alt={activeMatch.athlete_a.name}
                    className="scoreboard-avatar"
                    data-testid="avatar-athlete-a"
                    onError={(e) => {
                      (e.currentTarget as HTMLImageElement).style.display = "none";
                    }}
                  />
                ) : (
                  <span
                    className={`gi-dot ${activeMatch.athlete_a.gi}`}
                    title={`${activeMatch.athlete_a.gi} gi`}
                  />
                )}
                <BeltSwatch belt={activeMatch.athlete_a.belt} />
                <span className="competitor-name">{activeMatch.athlete_a.name}</span>
                {displayScore.finished && activeMatch.winner === "A" && (
                  <span className="win-pill">{compactWinBadge(activeMatch.win_label)}</span>
                )}
              </div>
              <div className="broadcast-nums">
                <span className="bnum">
                  <span className="num-cell pts" data-testid="pts-a">{displayScore.ptsA}</span>
                  <span className="bnum-lbl">PTS</span>
                </span>
                <span className="bnum">
                  <span className="num-cell adv" data-testid="adv-a">{displayScore.advA}</span>
                  <span className="bnum-lbl">ADV</span>
                </span>
                <span className="bnum">
                  <span className="num-cell pen" data-testid="pen-a">{displayScore.penA}</span>
                  <span className="bnum-lbl">PEN</span>
                </span>
              </div>
            </div>

            <div className="broadcast-center">
              <span className="swiss-clock" data-testid="match-clock">
                {displayScore.clock}
              </span>
              <span className="broadcast-division" data-testid="scoreboard-division">
                {activeMatch.belt_label}
              </span>
              {displayScore.stabilizingNow && (
                <span className="control-pill">{displayScore.stabLabel}</span>
              )}
            </div>

            <div className="broadcast-side broadcast-side-b" data-testid="row-athlete-b">
              <div className="broadcast-nums">
                <span className="bnum">
                  <span className="num-cell pts" data-testid="pts-b">{displayScore.ptsB}</span>
                  <span className="bnum-lbl">PTS</span>
                </span>
                <span className="bnum">
                  <span className="num-cell adv" data-testid="adv-b">{displayScore.advB}</span>
                  <span className="bnum-lbl">ADV</span>
                </span>
                <span className="bnum">
                  <span className="num-cell pen" data-testid="pen-b">{displayScore.penB}</span>
                  <span className="bnum-lbl">PEN</span>
                </span>
              </div>
              <div className="broadcast-athlete broadcast-athlete-right">
                {displayScore.finished && activeMatch.winner === "B" && (
                  <span className="win-pill">{compactWinBadge(activeMatch.win_label)}</span>
                )}
                <span className="competitor-name">{activeMatch.athlete_b.name}</span>
                <BeltSwatch belt={activeMatch.athlete_b.belt} />
                {activeMatch.athlete_b.avatar_url ? (
                  <img
                    src={shareToken ? activeMatch.athlete_b.avatar_url : withAuthUrl(activeMatch.athlete_b.avatar_url)}
                    alt={activeMatch.athlete_b.name}
                    className="scoreboard-avatar"
                    data-testid="avatar-athlete-b"
                    onError={(e) => {
                      (e.currentTarget as HTMLImageElement).style.display = "none";
                    }}
                  />
                ) : (
                  <span
                    className={`gi-dot ${activeMatch.athlete_b.gi}`}
                    title={`${activeMatch.athlete_b.gi} gi`}
                  />
                )}
              </div>
            </div>
          </div>

          <div className="video-frame" ref={videoFrameRef}>
            {activeYoutubeEmbedUrl ? (
              <iframe
                ref={ytIframeRef}
                key={`yt-${activeMatch.id}`}
                src={activeYoutubeEmbedUrl}
                title={activeMatch.title || "Match video"}
                data-testid="match-youtube-player"
                referrerPolicy="strict-origin-when-cross-origin"
                allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
                allowFullScreen
                style={{ width: "100%", height: "100%", border: 0 }}
              />
            ) : (
            <video
              ref={videoRef}
              key={`${liveCameraActive ? "live-cam" : liveSimBlobUrl || activeMatch.id}-${useDirectVideo ? "gcs" : "proxy"}-${videoRetryKey}`}
              src={liveCameraActive ? undefined : videoSrc}
              crossOrigin={useDirectVideo ? "anonymous" : undefined}
              poster={posterSrc}
              playsInline
              {...({ "webkit-playsinline": "true" } as Record<string, string>)}
              preload="metadata"
              style={{ cursor: "pointer" }}
              onClick={togglePlayPause}
              onWaiting={() => setVideoBuffering(true)}
              onSeeked={() => {
                setVideoBuffering(false);
                setSeekPreviewUrl("");
              }}
              onLoadedData={() => {
                setVideoLoadedData(true);
                setVideoBuffering(false);
                setVideoError(false);
              }}
              onCanPlay={() => {
                setVideoLoadedData(true);
                setVideoBuffering(false);
                setVideoError(false);
                setSeekPreviewUrl("");
              }}
              onPlaying={() => {
                setIsPlaying(true);
                setVideoBuffering(false);
                setVideoError(false);
                setSeekPreviewUrl("");
              }}
              onPlay={() => {
                inlineReelVideoRef.current?.pause();
                setIsPlaying(true);
              }}
              onPause={() => {
                setIsPlaying(false);
                setVideoBuffering(false);
              }}
              onError={() => {
                if (useDirectVideo) {
                  setDirectVideoFallbackIds((prev) => ({ ...prev, [activeMatch.id]: true }));
                  setVideoRetryKey((k) => k + 1);
                  return;
                }
                setIsPlaying(false);
                setVideoBuffering(false);
                setVideoError(true);
              }}
              onLoadedMetadata={(e) => {
                e.currentTarget.playbackRate = playbackRate;
                if (Number.isFinite(e.currentTarget.duration) && e.currentTarget.duration > 0) {
                  setVideoDuration(e.currentTarget.duration);
                }
              }}
              onTimeUpdate={(e) => {
                const t = e.currentTarget.currentTime;
                if (momentLoopActive && activeMomentIndex >= 0 && displayedEvents[activeMomentIndex]) {
                  const anchor = displayedEvents[activeMomentIndex].video_sec;
                  const loopStart = Math.max(0, anchor - 3.0);
                  const loopEnd = anchor + 3.0;
                  if (t >= loopEnd) {
                    e.currentTarget.currentTime = loopStart;
                    setCurrentTime(loopStart);
                    return;
                  }
                }
                setCurrentTime(t);
              }}
            />
            )}
            {seekPreviewUrl && !videoError && !liveCameraActive && !activeYoutubeEmbedUrl && (
              <img
                src={seekPreviewUrl}
                alt="Moment keyframe preview"
                className="seek-keyframe-overlay"
                data-testid="seek-keyframe-overlay"
                onError={() => setSeekPreviewUrl("")}
              />
            )}
            {videoBuffering && !videoError && (
              <div className="video-buffering-spinner" aria-label="Buffering video" />
            )}
            {videoError && !liveCameraActive && (
              <div className="video-error-overlay" role="alert">
                <span>Video stream interrupted.</span>
                <button
                  type="button"
                  className="mini-btn"
                  onClick={() => {
                    setVideoError(false);
                    setVideoBuffering(true);
                    setVideoRetryKey((k) => k + 1);
                  }}
                >
                  Retry
                </button>
              </div>
            )}
            {!isPlaying && !liveCameraActive && !videoError && (
              <button
                type="button"
                className="video-play-overlay"
                aria-label="Start playback"
                onClick={togglePlayPause}
              >
                <svg width="26" height="26" viewBox="0 0 24 24" fill="currentColor">
                  <polygon points="7,4 20,12 7,20" />
                </svg>
              </button>
            )}
          </div>

          <div className="telemetry-dock">
            {/* 2-Row Pro Video Transport: Row 1 Full-Width Scrubber + Color Ticks, Row 2 Controls & Moment Stepper (#109) */}
            <div className="unified-transport" aria-label="Unified Video Transport">
              <div
                className="scrubber-hitbox"
                data-testid="scrubber-track"
                aria-label="Event Timeline Markers"
                onClick={(e) => {
                  if ((e.target as HTMLElement).closest(".scrubber-tick")) return;
                  seekScrubberAtClientX(e.clientX);
                }}
                onPointerDown={(e) => {
                  if ((e.target as HTMLElement).closest(".scrubber-tick")) return;
                  scrubbingRef.current = true;
                  e.currentTarget.setPointerCapture?.(e.pointerId);
                  seekScrubberAtClientX(e.clientX);
                }}
                onPointerMove={(e) => {
                  if (!scrubbingRef.current) return;
                  seekScrubberAtClientX(e.clientX);
                }}
                onPointerUp={(e) => {
                  if (!scrubbingRef.current) return;
                  scrubbingRef.current = false;
                  e.currentTarget.releasePointerCapture?.(e.pointerId);
                }}
              >
                <div className="scrubber-rail" ref={scrubberRailRef}>
                  {positionSegments.length > 0 && (
                    <div className="scrubber-position-band" data-testid="scrubber-position-band" aria-hidden="true">
                      {positionSegments.map((seg, idx) => {
                        const leftPct = Math.min(100, Math.max(0, (seg.t_start / effectiveDuration) * 100));
                        const rightPct = Math.min(100, Math.max(leftPct, (seg.t_end / effectiveDuration) * 100));
                        const widthPct = Math.max(0, rightPct - leftPct);
                        return (
                          <span
                            key={`${seg.state}-${seg.t_start}-${idx}`}
                            data-testid={`position-band-seg-${idx}`}
                            className={`position-band-seg pos-cat-${seg.category}`}
                            style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                            title={`${seg.label} (${formatCountdown(seg.t_start)} to ${formatCountdown(seg.t_end)})`}
                          />
                        );
                      })}
                    </div>
                  )}
                  <div className="scrubber-progress" style={{ width: `${progressPct}%` }} />
                  <span className="scrubber-playhead" style={{ left: `${progressPct}%` }} />
                  {displayedEvents.map((ev, idx) => {
                    const num = idx + 1;
                    const leftPct = Math.min(
                      99,
                      Math.max(1, (ev.video_sec / effectiveDuration) * 100),
                    );
                    const evActor = ev.call.includes("EACH")
                      ? "Both"
                      : ev.actor === "B"
                        ? labelB
                        : labelA;
                    const isHovered = hoveredEventId === ev.id;
                    const tone = callToneClass(ev.call) || "ctrl";
                    const edgeClass = leftPct < 22 ? "edge-left" : leftPct > 72 ? "edge-right" : "";
                    const tooltipText = `#${num} · ${evActor} · ${ev.call} · ${ev.detail}`;
                    return (
                      <div
                        key={ev.id}
                        className="scrubber-pin-wrap"
                        style={{ left: `${leftPct}%` }}
                        onMouseEnter={() => setHoveredEventId(ev.id)}
                        onMouseLeave={() => setHoveredEventId(null)}
                      >
                        {isHovered && (
                          <div className={`pin-tooltip ${edgeClass}`} role="tooltip">
                            {tooltipText}
                          </div>
                        )}
                        <button
                          type="button"
                          data-testid={`pin-${num}`}
                          className={`scrubber-tick tick-${tone} ${
                            highlightedEventId === ev.id ? "active" : ""
                          } ${isHovered ? "cross-hover" : ""}`}
                          aria-label={`Jump to #${num} ${evActor} ${ev.call}`}
                          onClick={(e) => {
                            e.stopPropagation();
                            setHoveredEventId(null);
                            handleSeekToEvent(ev);
                          }}
                        />
                      </div>
                    );
                  })}
                </div>
              </div>

              <div className="transport-controls-row">
                <div className="transport-left-group">
                  <button
                    type="button"
                    className="transport-btn"
                    aria-label={isPlaying ? "Pause video" : "Play video"}
                    onClick={togglePlayPause}
                  >
                    {isPlaying ? (
                      <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor">
                        <rect x="6" y="4" width="4" height="16" rx="1" />
                        <rect x="14" y="4" width="4" height="16" rx="1" />
                      </svg>
                    ) : (
                      <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor">
                        <polygon points="6,4 20,12 6,20" />
                      </svg>
                    )}
                  </button>

                  {displayedEvents.length > 0 && (
                    <div className="moment-stepper" data-testid="moment-stepper">
                      <button
                        type="button"
                        className="stepper-btn"
                        aria-label="Previous match moment"
                        onClick={() => handleStepMoment(-1)}
                      >
                        ‹
                      </button>
                      <span className="stepper-count">
                        {activeMomentIndex + 1} / {displayedEvents.length}
                      </span>
                      <button
                        type="button"
                        className="stepper-btn"
                        aria-label="Next match moment"
                        onClick={() => handleStepMoment(1)}
                      >
                        ›
                      </button>
                    </div>
                  )}
                  {activePositionSegment && (
                    <span
                      className={`active-position-pill pos-cat-${activePositionSegment.category}`}
                      data-testid="active-position-pill"
                      title={`Position: ${activePositionSegment.label}`}
                    >
                      <span className="active-position-dot" aria-hidden="true" />
                      <span className="active-position-text">{activePositionSegment.label}</span>
                    </span>
                  )}
                </div>

                <div className="transport-right-group">
                  {displayedEvents.length > 0 && (
                    <button
                      type="button"
                      className={`transport-speed-btn ${momentLoopActive ? "active-loop" : ""}`}
                      data-testid="moment-loop-btn"
                      aria-pressed={momentLoopActive}
                      aria-label="Loop active moment (6s window)"
                      title="Loop 6s around active moment (shortcut: L)"
                      onClick={() => {
                        setMomentLoopActive((prev) => {
                          const next = !prev;
                          if (next && videoRef.current && displayedEvents[activeMomentIndex]) {
                            const start = Math.max(0, displayedEvents[activeMomentIndex].video_sec - 3.0);
                            videoRef.current.currentTime = start;
                            setCurrentTime(start);
                          }
                          return next;
                        });
                      }}
                    >
                      Loop
                    </button>
                  )}
                  <button
                    type="button"
                    className="transport-speed-btn"
                    data-testid="playback-speed-btn"
                    aria-label={`Playback speed ${playbackRate}x`}
                    title="Cycle playback speed (0.25x, 0.5x, 0.75x, 1x, 1.5x)"
                    onClick={cyclePlaybackRate}
                  >
                    {playbackRate}x
                  </button>

                  <span className="transport-time" data-testid="transport-time">
                    {formatCountdown(currentTime)} / {formatCountdown(effectiveDuration)}
                  </span>

                  <button
                    type="button"
                    className="transport-btn"
                    aria-label={isMuted ? "Unmute video" : "Mute video"}
                    onClick={toggleMute}
                  >
                    {isMuted ? (
                      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                        <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
                        <line x1="23" y1="9" x2="17" y2="15" />
                        <line x1="17" y1="9" x2="23" y2="15" />
                      </svg>
                    ) : (
                      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                        <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
                        <path d="M15.54 8.46a5 5 0 0 1 0 7.07" />
                      </svg>
                    )}
                  </button>

                  <button
                    type="button"
                    className="transport-btn"
                    aria-label="Toggle fullscreen"
                    onClick={toggleFullscreen}
                  >
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                      <polyline points="15 3 21 3 21 9" />
                      <polyline points="9 21 3 21 3 15" />
                      <line x1="21" y1="3" x2="14" y2="10" />
                      <line x1="3" y1="21" x2="10" y2="14" />
                    </svg>
                  </button>
                </div>
              </div>
            </div>

            {liveSimActive && (
              <div className="live-telemetry-strip" data-testid="live-telemetry-strip">
                <span>
                  {liveTelemetry.latencyMs !== null && liveTelemetry.latencyMs > 4000
                    ? `Slow connection (${(liveTelemetry.latencyMs / 1000).toFixed(1)}s delay)`
                    : liveTelemetry.cvCascadeActive
                      ? "Live position tracking active"
                      : "Live scoring active"}
                </span>
                <span
                  className={`active-position-pill pos-cat-${liveTelemetry.positionCategory}`}
                  data-testid="live-position-pill"
                >
                  {liveTelemetry.position}
                </span>
              </div>
            )}
          </div>
        </section>

        <div
          className="rail-resize-handle"
          role="separator"
          aria-orientation="vertical"
          aria-label="Resize Moments panel"
          data-testid="rail-resize-handle"
          onPointerDown={(e) => {
            const startX = e.clientX;
            const startW = railWidth;
            const onMove = (mv: PointerEvent) => {
              const nextW = Math.min(680, Math.max(320, Math.round(startW + (startX - mv.clientX))));
              setRailWidth(nextW);
              try {
                localStorage.setItem("rollmetrics_rail_width", String(nextW));
              } catch {
                // Ignore storage errors
              }
            };
            const onUp = () => {
              window.removeEventListener("pointermove", onMove);
              window.removeEventListener("pointerup", onUp);
            };
            window.addEventListener("pointermove", onMove);
            window.addEventListener("pointerup", onUp);
          }}
        />

        {/* Right Column: Full-Height Moments | Reel | Coach Segmented Rail */}
        <aside className="event-rail" aria-label="Match Moments">
          <div className="rail-header" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.45rem" }}>
            <div style={{ display: "flex", alignItems: "center", gap: "0.4rem", minWidth: 0 }}>
              <div className="rail-seg-tabs" role="tablist" aria-label="Moments, Highlight Reel, and Coach Tabs">
                <button
                  type="button"
                  role="tab"
                  aria-selected={railTab === "moments"}
                  className={`rail-seg-tab ${railTab === "moments" ? "active" : ""}`}
                  data-testid="rail-tab-moments"
                  onClick={() => setRailTab("moments")}
                >
                  Moments ({displayedEvents.length})
                </button>
                {(Boolean(activeHighlightReel) || !shareToken) && (
                  <button
                    type="button"
                    role="tab"
                    aria-selected={railTab === "reel"}
                    className={`rail-seg-tab ${railTab === "reel" ? "active" : ""}`}
                    data-testid="rail-tab-reel"
                    onClick={() => openInlineReel(false)}
                  >
                    <span>Reel</span>
                    {activeHighlightReel && (
                      <span className="reel-ready-dot" aria-label="Highlight reel ready" />
                    )}
                  </button>
                )}
                <button
                  type="button"
                  role="tab"
                  aria-selected={railTab === "coach"}
                  aria-expanded={railTab === "coach"}
                  className={`rail-seg-tab ${railTab === "coach" ? "active" : ""}`}
                  data-testid="moments-coach-toggle"
                  onClick={() => setRailTab((prev) => (prev === "coach" ? "moments" : "coach"))}
                >
                  Coach
                </button>
              </div>
              {activeMatch.ruleset && activeMatch.ruleset !== "ibjjf_v6" && (
                <span className="gameplan-pos-pill" data-testid="match-ruleset-pill">
                  {activeMatch.ruleset === "adcc" ? "ADCC" : activeMatch.ruleset.toUpperCase()}
                </span>
              )}
            </div>
            {!shareToken && (
              <div style={{ display: "flex", gap: "0.35rem", alignItems: "center" }}>
                <button
                  type="button"
                  className="mini-btn"
                  data-testid="share-match-btn"
                  aria-label="Share Breakdown Link"
                  onClick={() => void handleShareMatch()}
                >
                  {shareCopiedMsg || "Share"}
                </button>
                {lastShareToken && (
                  <button
                    type="button"
                    className="mini-btn"
                    data-testid="revoke-share-btn"
                    onClick={() => void handleRevokeShare()}
                  >
                    Revoke
                  </button>
                )}
              </div>
            )}
          </div>
          <div className="rail-list">
            {activeMatch.identity_needs_confirm && !shareToken && !isDemoUser && (
              <div className="identity-player-banner" data-testid="identity-player-confirm-banner">
                <span>
                  Confirm athletes: <strong>{labelA}</strong> vs <strong>{labelB}</strong>
                </span>
                <div className="identity-player-banner-actions">
                  <button
                    type="button"
                    className="mini-btn"
                    data-testid="identity-confirm-ok-btn"
                    disabled={identityActionBusy}
                    onClick={() => void handleSwapMatchAthletes("confirm_only")}
                  >
                    Looks right
                  </button>
                  <button
                    type="button"
                    className="mini-btn"
                    data-testid="identity-quick-swap-btn"
                    disabled={identityActionBusy}
                    onClick={() => void handleSwapMatchAthletes("whole_match")}
                  >
                    Swap athletes
                  </button>
                </div>
              </div>
            )}
            {railTab === "coach" ? (
              <div className="coach-summary-panel" data-testid="coach-summary-panel" style={{ marginBottom: "0.65rem" }}>
                {!shareToken && !isDemoUser && (
                  <div className="coach-identity-tools" data-testid="coach-identity-tools">
                    <button
                      type="button"
                      className="mini-btn"
                      data-testid="swap-whole-match-btn"
                      disabled={identityActionBusy}
                      onClick={() => void handleSwapMatchAthletes("whole_match")}
                    >
                      Swap athletes
                    </button>
                    <button
                      type="button"
                      className="mini-btn"
                      data-testid="repick-identity-btn"
                      disabled={identityActionBusy}
                      onClick={() => void handleRepickActiveMatchIdentity()}
                    >
                      {repickLoading ? "Finding athletes..." : "Re-pick athletes"}
                    </button>
                  </div>
                )}
                <div className="coach-overview-block">
                  <div className="coach-section-label">Overview</div>
                  {activeMatch.transition_graph?.narrative_summary && (
                    <div
                      className="match-narrative-flow"
                      data-testid="match-narrative-flow"
                    >
                      {activeMatch.transition_graph.narrative_summary}
                    </div>
                  )}
                  {(activeMatch.position_summary?.time_by_position?.length ?? 0) > 0 && (
                    <div
                      className="position-breakdown-strip"
                      data-testid="position-breakdown-strip"
                      aria-label="Position time breakdown"
                    >
                      {activeMatch.position_summary!.time_by_position.slice(0, 4).map((share) => (
                        <button
                          key={share.state}
                          type="button"
                          className={`position-breakdown-chip pos-cat-${share.category}`}
                          data-testid={`position-chip-${share.state}`}
                          onClick={() => {
                            void api.trackFunnelEvent("position_chip_click", activeMatch.id);
                            const firstSeg = positionSegments.find((seg) => seg.state === share.state);
                            if (firstSeg) {
                              setCurrentTime(firstSeg.t_start);
                              if (videoRef.current) {
                                videoRef.current.currentTime = firstSeg.t_start;
                              }
                            }
                          }}
                        >
                          <span className="active-position-dot" aria-hidden="true" />
                          <span>{share.label}</span>
                          <span className="position-breakdown-pct">{Math.round(share.pct)}%</span>
                        </button>
                      ))}
                    </div>
                  )}
                  <p className="coach-overview-text">{activeCoachSummary.overview}</p>
                </div>
                {[activeCoachSummary.athlete_a, activeCoachSummary.athlete_b].map((athleteAdvice) => (
                  <div key={athleteAdvice.name} className="coach-athlete-card">
                    <div className="coach-athlete-head">
                      <span className={`gi-dot ${athleteAdvice.gi}`} />
                      <span className="coach-athlete-name">{athleteAdvice.name}</span>
                    </div>
                    <ul className="coach-cue-list">
                      {athleteAdvice.cues.map((cue) => (
                        <li key={cue}>{cue}</li>
                      ))}
                    </ul>
                    <div className="coach-links">
                      {athleteAdvice.cta_links.map((link, linkIdx) => {
                        const linkKey = `${athleteAdvice.name}:${link.url}:${link.label}`;
                        const isExpanded = coachOpenLinkKey === linkKey;
                        const ts = formatVideoTimestamp(link.url);
                        return (
                          <div key={linkKey} className="coach-link-group">
                            <button
                              type="button"
                              className="cta-jump cta-inline-btn"
                              data-testid={`coach-video-btn-${slugifyName(athleteAdvice.name)}-${linkIdx}`}
                              aria-expanded={isExpanded}
                              onClick={() =>
                                setCoachOpenLinkKey((prev) => (prev === linkKey ? null : linkKey))
                              }
                            >
                              {academyShortLabel} · {formatCurriculumTitle(link.label)}
                              {ts ? ` (${ts})` : ""} {isExpanded ? "▴" : "▾"}
                            </button>
                            {isExpanded && (
                              <EmbeddedReferenceVideo
                                url={previewAsUser ? "local://bjj-curricula/ibjjf-adult-gi" : link.url}
                                title={formatCurriculumTitle(link.label)}
                                excerpt={link.excerpt}
                                resolveVideoUrl={(u) => (shareToken ? u : withAuthUrl(u))}
                                testId={`coach-video-embed-${slugifyName(athleteAdvice.name)}-${linkIdx}`}
                              />
                            )}
                          </div>
                        );
                      })}
                    </div>
                  </div>
                ))}
              </div>
            ) : railTab === "reel" ? (
              <div className="inline-reel-panel" data-testid="inline-reel-panel">
                {activeHighlightReel ? (
                  <div
                    className={`inline-reel-stage ${activeHighlightReel.aspect_ratio === "9:16" ? "vertical" : "landscape"}`}
                  >
                    <video
                      ref={inlineReelVideoRef}
                      key={`${activeHighlightReel.url}-${activeHighlightReel.created_at ?? ""}`}
                      controls
                      playsInline
                      preload="metadata"
                      className={`inline-reel-video ${activeHighlightReel.aspect_ratio === "9:16" ? "vertical" : "landscape"}`}
                      data-testid="inline-reel-video"
                      src={(() => {
                        const base = activeHighlightReel.url;
                        const ver =
                          activeHighlightReel.created_at &&
                          Number.isFinite(activeHighlightReel.created_at) &&
                          activeHighlightReel.created_at > 0 &&
                          !base.includes("v=")
                            ? `${base}${base.includes("?") ? "&" : "?"}v=${Math.round(activeHighlightReel.created_at)}`
                            : base;
                        return shareToken ? ver : withAuthUrl(ver);
                      })()}
                      onPlay={() => videoRef.current?.pause()}
                    />
                    <div className="inline-reel-actions">
                      <a
                        href={
                          shareToken
                            ? activeHighlightReel.download_url
                            : withAuthUrl(activeHighlightReel.download_url)
                        }
                        download={activeHighlightReel.filename}
                        className="inline-reel-download-btn"
                        data-testid="inline-reel-download-btn"
                      >
                        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                          <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                          <polyline points="7 10 12 15 17 10" />
                          <line x1="12" y1="15" x2="12" y2="3" />
                        </svg>
                        <span>Download</span>
                      </a>
                      {!shareToken && (
                        <button
                          type="button"
                          className="inline-reel-edit-btn"
                          data-testid="open-highlight-reel-btn"
                          onClick={() => setHighlightReelOpen(true)}
                        >
                          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                            <line x1="4" y1="21" x2="4" y2="14" />
                            <line x1="4" y1="10" x2="4" y2="3" />
                            <line x1="12" y1="21" x2="12" y2="12" />
                            <line x1="12" y1="8" x2="12" y2="3" />
                            <line x1="20" y1="21" x2="20" y2="16" />
                            <line x1="20" y1="12" x2="20" y2="3" />
                            <line x1="1" y1="14" x2="7" y2="14" />
                            <line x1="9" y1="8" x2="15" y2="8" />
                            <line x1="17" y1="16" x2="23" y2="16" />
                          </svg>
                          <span>Edit</span>
                        </button>
                      )}
                    </div>
                  </div>
                ) : (
                  <div className="inline-reel-empty" data-testid="inline-reel-empty">
                    <div className="inline-reel-empty-title">Match Highlight Reel</div>
                    <p className="inline-reel-empty-sub">
                      Auto-cuts the top scoring moments and submission attempts in 9:16 vertical.
                    </p>
                    {(inlineReelBusy ||
                      inlineReelJob?.status === "queued" ||
                      inlineReelJob?.status === "rendering") && (
                      <div className="highlight-progress-box" data-testid="inline-reel-progress">
                        <div className="highlight-progress-meta">
                          <span>{inlineReelJob?.stage || "Making your highlight reel..."}</span>
                          <span>{inlineReelJob?.progress ?? 5}%</span>
                        </div>
                        <div className="upload-progress-track">
                          <div
                            className="upload-progress-fill"
                            style={{ width: `${Math.max(5, inlineReelJob?.progress ?? 5)}%` }}
                          />
                        </div>
                      </div>
                    )}
                    {inlineReelError && (
                      <div className="highlight-error-banner" role="alert" data-testid="inline-reel-error">
                        {inlineReelError}
                      </div>
                    )}
                    {!shareToken && (
                      <div className="inline-reel-empty-actions">
                        <button
                          type="button"
                          className="highlight-primary-cta"
                          data-testid="inline-reel-make-btn"
                          disabled={
                            inlineReelBusy ||
                            inlineReelJob?.status === "queued" ||
                            inlineReelJob?.status === "rendering"
                          }
                          onClick={() => void handleQuickMakeInlineReel()}
                        >
                          {inlineReelBusy ||
                          inlineReelJob?.status === "queued" ||
                          inlineReelJob?.status === "rendering"
                            ? "Making Reel..."
                            : "Make Highlight Reel"}
                        </button>
                        <button
                          type="button"
                          className="mini-btn"
                          data-testid="open-highlight-reel-btn"
                          onClick={() => setHighlightReelOpen(true)}
                        >
                          Customize clips & options
                        </button>
                      </div>
                    )}
                  </div>
                )}
              </div>
            ) : (
            <>
            {activeHighlightReel && (
              <div className="inline-reel-banner" data-testid="inline-reel-banner">
                <button
                  type="button"
                  className="inline-reel-banner-main"
                  data-testid="inline-reel-watch-btn"
                  onClick={() => openInlineReel(true)}
                >
                  <span className="inline-reel-play-badge" aria-hidden="true">
                    ▶
                  </span>
                  <span className="inline-reel-banner-copy">
                    <strong>Watch Highlight Reel</strong>
                  </span>
                </button>
                <a
                  href={
                    shareToken
                      ? activeHighlightReel.download_url
                      : withAuthUrl(activeHighlightReel.download_url)
                  }
                  download={activeHighlightReel.filename}
                  className="mini-btn inline-reel-dl-icon"
                  data-testid="inline-reel-banner-download"
                  aria-label="Download highlight reel MP4"
                  title="Download"
                >
                  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                    <polyline points="7 10 12 15 17 10" />
                    <line x1="12" y1="15" x2="12" y2="3" />
                  </svg>
                </a>
              </div>
            )}
            {displayedEvents.map((ev, idx) => {
              const num = idx + 1;
              const isSelected = ev.id === (selectedEventId || highlightedEventId);
              const isHovered = hoveredEventId === ev.id;
              const isBoth = ev.call.includes("EACH");
              const actorShort = isBoth ? "Both" : ev.actor === "B" ? labelB : labelA;
              const actorGi = isBoth
                ? "both"
                : ev.actor === "B"
                  ? activeMatch.athlete_b.gi
                  : activeMatch.athlete_a.gi;
              const effectiveRefUrl =
                previewAsUser || ev.cta_info?.source_kind === "text"
                  ? ""
                  : ev.cta_info?.video_url || ev.cta_url;
              const ctaTs = formatVideoTimestamp(effectiveRefUrl, ev.cta_info?.start_sec);

              return (
                <div
                  key={ev.id}
                  data-testid={`call-row-${num}`}
                  className={`event-item ${isSelected ? "active" : ""} ${isHovered ? "cross-hover" : ""}`}
                  onMouseEnter={() => setHoveredEventId(ev.id)}
                  onMouseLeave={() => setHoveredEventId(null)}
                >
                  <button
                    type="button"
                    className="event-line"
                    onClick={() => handleSeekToEvent(ev)}
                  >
                    <span className="ev-num">{num}</span>
                    <span className="ev-actor" data-testid={`actor-${ev.id}`}>
                      <span className={`gi-dot ${actorGi}`} />
                      <span>{actorShort}</span>
                    </span>
                    <span className={`ev-call ${callToneClass(ev.call)}`}>{ev.call}</span>
                    <span className="ev-detail">
                      {ev.detail.trim().toLowerCase() === ev.call.trim().toLowerCase()
                        ? "Positional exchange"
                        : ev.detail}
                    </span>
                    {ev.identity_confidence === "low" && (
                      <span className="verify-athlete-pill" data-testid={`verify-athlete-${ev.id}`}>
                        Verify athlete
                      </span>
                    )}
                  </button>

                  {isSelected && (
                    <div className="event-drawer-footer">
                      <div className="event-citation-row">
                        <span className="event-citation-text">
                          {formatCallPrefix(ev, actorShort, isBoth)} ·{" "}
                          <button
                            type="button"
                            className="rule-cite-btn"
                            data-testid="rule-cite-btn"
                            aria-expanded={rulePeekEventId === ev.id}
                            onClick={() =>
                              setRulePeekEventId((prev) => (prev === ev.id ? null : ev.id))
                            }
                          >
                            {ev.rule} {rulePeekEventId === ev.id ? "▴" : "▾"}
                          </button>
                        </span>
                        {(ev.cta_info || ev.cta_url) && (
                          <div style={{ display: "inline-flex", alignItems: "center", gap: "0.45rem", flexWrap: "wrap" }}>
                            <button
                              type="button"
                              className="rule-cite-btn cta-jump cta-inline-btn"
                              data-testid="cta-peek-btn"
                              aria-expanded={ctaPeekEventId === ev.id}
                              onClick={() =>
                                setCtaPeekEventId((prev) => (prev === ev.id ? null : ev.id))
                              }
                            >
                              {academyLinkLabel}
                              {ctaTs ? ` · ${ctaTs}` : ""} {ctaPeekEventId === ev.id ? "▴" : "▾"}
                            </button>
                          </div>
                        )}
                      </div>

                      {rulePeekEventId === ev.id && (
                        <div className="rule-peek-box" data-testid="rule-peek-box">
                          <div className="rule-peek-title">
                            {ev.rule_info?.title || ev.rule}
                          </div>
                          <p className="rule-peek-excerpt">
                            {ev.rule_info?.excerpt ||
                              `Official IBJJF Rulebook v6.1 reference for ${ev.rule} (${ev.detail}).`}
                          </p>
                          <div className="rule-peek-links">
                            <button
                              type="button"
                              className="rule-cite-btn cta-jump cta-inline-btn"
                              data-testid="rulebook-link"
                              onClick={() => openRulebookArticle(ev.rule_info?.article || ev.rule)}
                            >
                              IBJJF Rulebook v6.1 →
                            </button>
                            {ev.rule_info?.ibjjf_video_url && (
                              <button
                                type="button"
                                className="rule-cite-btn cta-jump cta-inline-btn"
                                data-testid="ibjjf-video-link"
                                aria-expanded={ruleVideoOpenEventId === ev.id}
                                onClick={() =>
                                  setRuleVideoOpenEventId((prev) =>
                                    prev === ev.id ? null : ev.id,
                                  )
                                }
                              >
                                Official IBJJF Video {ruleVideoOpenEventId === ev.id ? "▴" : "▾"}
                              </button>
                            )}
                          </div>
                          {ev.rule_info?.ibjjf_video_url && ruleVideoOpenEventId === ev.id && (
                            <EmbeddedReferenceVideo
                              url={ev.rule_info.ibjjf_video_url}
                              title={ev.rule_info.ibjjf_video_title || ev.rule_info.title || ev.rule}
                              testId="ibjjf-rule-video"
                            />
                          )}
                        </div>
                      )}

                      {ctaPeekEventId === ev.id && (
                        <div className="rule-peek-box" data-testid="cta-peek-box">
                          <div className="rule-peek-title">
                            {formatCurriculumTitle(ev.cta_info?.title || ev.detail)}
                          </div>
                          <p className="rule-peek-excerpt">
                            {ev.cta_info?.excerpt ||
                              `${academy?.academy_name || "Academy Library"} coaching reference for ${ev.detail}.`}
                          </p>
                          <EmbeddedReferenceVideo
                            url={
                              previewAsUser || ev.cta_info?.source_kind === "text"
                                ? ev.cta_info?.doc_url || "local://bjj-curricula/ibjjf-adult-gi"
                                : ev.cta_info?.video_url || ev.cta_url
                            }
                            title={ev.cta_info?.title || ev.detail}
                            startSec={previewAsUser ? 0 : ev.cta_info?.start_sec}
                            resolveVideoUrl={(u) => (shareToken ? u : withAuthUrl(u))}
                            testId="cta-peek-video"
                          />
                        </div>
                      )}

                      {(ev.call.includes("PEN") ||
                        ev.call.includes("DQ") ||
                        ev.call.includes("ILLEGAL")) && (() => {
                        const targetStep =
                          ev.call.includes("DQ") || ev.call.includes("ILLEGAL")
                            ? 4
                            : ev.actor === "B"
                              ? ev.pen_b
                              : ev.pen_a;
                        const activeMeta = PENALTY_STEPS.find((ps) => ps.step === targetStep) || PENALTY_STEPS[0];
                        const shortStep = activeMeta.label.replace(/^\d+\s+/, "");
                        return (
                          <div className="penalty-meter" data-testid="penalty-ladder">
                            <span className="penalty-dots" aria-hidden="true">
                              {PENALTY_STEPS.map((ps) => (
                                <span
                                  key={ps.step}
                                  className={`penalty-dot ${ps.step <= targetStep ? "filled" : ""}`}
                                  title={ps.label}
                                />
                              ))}
                            </span>
                            <span className="penalty-meter-label">
                              {isBoth
                                ? `${shortStep} (${ev.pen_a}/${ev.pen_b})`
                                : `${shortStep} (${targetStep}/4)`}
                            </span>
                            <span className="penalty-meter-who">
                              {isBoth
                                ? `${labelA} · ${labelB}`
                                : actorShort}
                            </span>
                          </div>
                        );
                      })()}

                      {ev.call.includes("ADV") &&
                        !ev.call.includes("PEN") &&
                        (typeof ev.hold_sec === "number" || ev.detail.includes("<3")) && (
                          <div className="hold-mini-box" data-testid="hold-downgrade-bar">
                            <span>
                              Hold {(ev.hold_sec ?? 1.8).toFixed(1)}s / 3.0s needed → Advantage
                            </span>
                            <div className="hold-mini-track">
                              <div
                                className="hold-mini-fill"
                                style={{
                                  width: `${Math.min(99, Math.round(((ev.hold_sec ?? 1.8) / 3.0) * 100))}%`,
                                }}
                              />
                            </div>
                          </div>
                        )}

                      {!shareToken && (
                        <div className="moment-edit-row" style={{ marginTop: "0.45rem" }}>
                          {feedbackEventId === ev.id ? (
                            <div className="moment-editor-form" data-testid="moment-feedback-form">
                              <input
                                aria-label="Moment Feedback Note"
                                className="input-clean"
                                placeholder="Flag an error or add a note..."
                                value={feedbackNote}
                                onChange={(e) => setFeedbackNote(e.target.value)}
                              />
                              <div style={{ display: "flex", gap: "0.35rem", flexWrap: "wrap" }}>
                                <button
                                  type="button"
                                  className="mini-btn"
                                  data-testid="submit-feedback-btn"
                                  disabled={feedbackBusy || !feedbackNote.trim()}
                                  onClick={() => void handleSubmitMomentFeedback(ev.id)}
                                >
                                  Submit
                                </button>
                                <button
                                  type="button"
                                  className="mini-btn"
                                  onClick={() => {
                                    setFeedbackEventId(null);
                                    setFeedbackNote("");
                                  }}
                                >
                                  Cancel
                                </button>
                              </div>
                            </div>
                          ) : (
                            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.4rem" }}>
                              {feedbackSavedId === ev.id ? (
                                <span style={{ fontSize: "0.73rem", color: "#a7f3d0" }} data-testid="moment-feedback-saved">
                                  Feedback saved
                                </span>
                              ) : (
                                <span />
                              )}
                              <div style={{ display: "inline-flex", alignItems: "center", gap: "0.65rem" }}>
                                {!isDemoUser && (
                                  <button
                                    type="button"
                                    className="legal-link-btn"
                                    data-testid={`swap-from-moment-btn-${ev.id}`}
                                    disabled={identityActionBusy}
                                    onClick={() => void handleSwapMatchAthletes("from_timestamp", ev.video_sec)}
                                  >
                                    Swap athletes from here
                                  </button>
                                )}
                                <button
                                  type="button"
                                  className="legal-link-btn"
                                  data-testid="moment-feedback-btn"
                                  onClick={() => {
                                    setFeedbackEventId(ev.id);
                                    setFeedbackNote("");
                                  }}
                                >
                                  Feedback
                                </button>
                              </div>
                            </div>
                          )}
                        </div>
                      )}

                    </div>
                  )}
                </div>
              );
            })}
            </>
            )}
          </div>
        </aside>
        </main>
      )}

      {/* Athlete Profile & Settings Modal (opened from top-right User Profile / Settings gear) */}
      {settingsOpen && (
        <div className="overlay-backdrop" onClick={() => setSettingsOpen(false)}>
          <div
            className="config-modal"
            role="dialog"
            aria-label="Connection and Model Config"
            onClick={(e) => e.stopPropagation()}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.75rem" }}>
              <strong style={{ fontFamily: "var(--font-display)", fontSize: "1.02rem" }}>
                {authConfig?.environment === "cloud" && (user?.is_admin === false || previewAsUser)
                  ? "Athlete Profile & Settings"
                  : "Profile, Connection & Model Config"}
              </strong>
              <button type="button" className="mini-btn" onClick={closeSettings} style={{ flexShrink: 0 }}>
                Close
              </button>
            </div>

            <div className="config-section" data-testid="athlete-profile-section">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <strong style={{ fontSize: "0.86rem" }}>Athlete Profile</strong>
                <button
                  type="button"
                  className="mini-btn"
                  data-testid="save-athlete-profile-btn"
                  onClick={() => void handleSaveAthleteProfile()}
                >
                  Save Profile
                </button>
              </div>
              <div className="athlete-profile-top-row">
                <label
                  className="profile-avatar-picker"
                  title="Change profile picture"
                  data-testid="profile-avatar-picker"
                >
                  {profilePictureInput ? (
                    <img
                      src={profilePictureInput}
                      alt={profileNameInput || user?.name || "Athlete"}
                      className="profile-avatar-img"
                      data-testid="profile-avatar-img"
                    />
                  ) : (
                    <span
                      className="profile-avatar-fallback"
                      data-testid="profile-avatar-fallback"
                      aria-hidden="true"
                    >
                      {getInitials(profileNameInput || user?.name || "Athlete")}
                    </span>
                  )}
                  <span className="profile-avatar-badge" aria-hidden="true">
                    <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2">
                      <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z" />
                      <circle cx="12" cy="13" r="4" />
                    </svg>
                  </span>
                  <input
                    type="file"
                    accept="image/*"
                    aria-label="Profile Picture"
                    style={{ display: "none" }}
                    onChange={handleProfilePictureFileChange}
                  />
                </label>
                <input
                  className="input-clean"
                  aria-label="Athlete Display Name"
                  placeholder="Your name"
                  value={profileNameInput}
                  onChange={(e) => setProfileNameInput(e.target.value)}
                />
                <select
                  className="input-clean"
                  aria-label="Preferred Curriculum"
                  data-testid="profile-curriculum-select"
                  value={profileCurriculumInput}
                  onChange={(e) => setProfileCurriculumInput(e.target.value)}
                >
                  {user?.is_admin !== false && !previewAsUser && (
                    <option value="cta">Private Academy Curriculum</option>
                  )}
                  <option value="osjj-roadmap">IBJJF Gi Curriculum</option>
                </select>
              </div>
              <div className="athlete-profile-meta-row" data-testid="athlete-profile-meta-row">
                <div
                  className="belt-selector-group"
                  role="radiogroup"
                  aria-label="Athlete Belt Rank"
                  data-testid="belt-selector-group"
                >
                  {(["white", "blue", "purple", "brown", "black"] as BeltRank[]).map((b) => {
                    const label = `${b.charAt(0).toUpperCase()}${b.slice(1)} Belt`;
                    const active = profileBeltInput === b;
                    return (
                      <button
                        key={b}
                        type="button"
                        role="radio"
                        aria-checked={active}
                        aria-label={label}
                        title={label}
                        data-testid={`belt-option-${b}`}
                        className={`belt-selector-btn ${active ? "active" : ""}`}
                        onClick={() => setProfileBeltInput(b)}
                      >
                        <BeltSwatch belt={b} />
                      </button>
                    );
                  })}
                </div>
                <input
                  className="input-clean"
                  aria-label="Athlete Academy"
                  placeholder="Academy name"
                  value={profileAcademyInput}
                  onChange={(e) => setProfileAcademyInput(e.target.value)}
                />
                <input
                  className="input-clean"
                  aria-label="Athlete Coach"
                  placeholder="Coach (e.g. Chris B)"
                  value={profileCoachInput}
                  onChange={(e) => setProfileCoachInput(e.target.value)}
                />
              </div>
              {profileSaveMsg && (
                <div style={{ fontSize: "0.8rem", color: "#a7f3d0" }} data-testid="profile-save-msg">
                  {profileSaveMsg}
                </div>
              )}
            </div>

            {authConfig?.environment === "cloud" ? (
              user?.is_admin !== false && !previewAsUser && (
                <div className="config-section" data-testid="cloud-connection-section">
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                    <div>
                      <strong style={{ fontSize: "0.82rem" }}>Cloud Connection</strong>
                      <div style={{ fontSize: "0.75rem", color: "var(--text-secondary)", marginTop: 2 }}>
                        Gemini 4 Neon
                        {sysStatus?.gemini_key_configured === false && (
                          <span style={{ color: "var(--signal-pen)" }}> · Not configured</span>
                        )}
                      </div>
                    </div>
                    <button
                      type="button"
                      className="mini-btn"
                      disabled={testingTarget !== null}
                      onClick={() => void handleTestConnection("cloud")}
                    >
                      {testingTarget === "cloud" ? "Testing..." : "Test Cloud Connection"}
                    </button>
                  </div>
                  {cloudTestRes && (
                    <div className={`test-badge ${cloudTestRes.ok ? "ok" : "err"}`}>
                      {cloudTestRes.status} · {cloudTestRes.model} · {cloudTestRes.latency_ms}ms
                    </div>
                  )}
                </div>
              )
            ) : (
              <>
                <div className="engine-cards">
                  <button
                    type="button"
                    className={`engine-card ${profile === "local" ? "selected" : ""}`}
                    onClick={() => void handleSaveConfig("local")}
                  >
                    <div style={{ fontWeight: 700, fontSize: "0.86rem" }}>Local (Ollama Gemma 4)</div>
                    <div style={{ fontSize: "0.75rem", color: "var(--text-secondary)", marginTop: 4 }}>
                      Runs locally via Ollama
                    </div>
                  </button>

                  <button
                    type="button"
                    className={`engine-card ${profile === "cloud" ? "selected" : ""}`}
                    onClick={() => void handleSaveConfig("cloud")}
                  >
                    <div style={{ fontWeight: 700, fontSize: "0.86rem" }}>Cloud (Gemini 4 Neon)</div>
                    <div style={{ fontSize: "0.75rem", color: "var(--text-secondary)", marginTop: 4 }}>
                      Cloud video analysis with Gemini 4 Neon
                    </div>
                  </button>
                </div>

                {profile === "local" ? (
                  <div className="config-section">
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                      <strong style={{ fontSize: "0.82rem" }}>Local Connection (Ollama)</strong>
                      <button
                        type="button"
                        className="mini-btn"
                        disabled={testingTarget !== null}
                        onClick={() => void handleTestConnection("local")}
                      >
                        {testingTarget === "local" ? "Testing..." : "Test Local Connection"}
                      </button>
                    </div>
                    <div className="ollama-grid">
                      <input
                        className="input-clean"
                        aria-label="Ollama Base URL"
                        value={ollamaUrlInput}
                        onChange={(e) => setOllamaUrlInput(e.target.value)}
                      />
                      <select
                        className="input-clean"
                        aria-label="Local Vision Model"
                        value={ollamaModelInput}
                        onChange={(e) => setOllamaModelInput(e.target.value)}
                      >
                        {Array.from(
                          new Set([
                            ollamaModelInput,
                            "gemma4:e2b-it-q4_K_M",
                            "gemma3:4b",
                            ...(sysStatus?.providers?.ollama_models || []),
                          ]),
                        ).map((m) => (
                          <option key={m} value={m}>
                            {m}
                          </option>
                        ))}
                      </select>
                    </div>
                    {localTestRes && (
                      <div className={`test-badge ${localTestRes.ok ? "ok" : "err"}`}>
                        {localTestRes.status} · {localTestRes.model} · {localTestRes.latency_ms}ms ·{" "}
                        {localTestRes.detail}
                      </div>
                    )}

                    <div className="config-section" data-testid="offline-desktop-section" style={{ marginTop: "0.35rem" }}>
                      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                        <strong style={{ fontSize: "0.8rem" }}>Offline Desktop Library</strong>
                        {localHardware && !localHardware.offline_ready && (
                          <span
                            data-testid="offline-hardware-badge"
                            className="offline-warn-label"
                          >
                            Ollama Offline
                          </span>
                        )}
                      </div>
                      <div className="academy-row">
                        <input
                          className="input-clean"
                          aria-label="Local Video Folder"
                          placeholder="~/Videos/BJJ"
                          value={localFolderInput}
                          onChange={(e) => setLocalFolderInput(e.target.value)}
                        />
                        <button
                          type="button"
                          className="mini-btn"
                          data-testid="scan-local-folder-btn"
                          disabled={localDesktopBusy}
                          onClick={() => void handleScanLocalFolder()}
                        >
                          Scan Folder
                        </button>
                      </div>
                      {localVideos.length > 0 && (
                        <div className="academy-ref-list" data-testid="local-folder-list">
                          {localVideos.slice(0, 6).map((vid) => (
                            <div key={vid.path} className="academy-ref-item">
                              <strong>
                                {vid.filename} ({vid.size_mb} MB)
                              </strong>
                              <button
                                type="button"
                                className="mini-btn"
                                data-testid="analyze-offline-btn"
                                disabled={localDesktopBusy}
                                onClick={() => void handleAnalyzeLocalFile(vid)}
                              >
                                Analyze Offline
                              </button>
                            </div>
                          ))}
                        </div>
                      )}
                      <div className="academy-row">
                        <input
                          className="input-clean"
                          aria-label="Local Academy Notes Folder"
                          placeholder="Notes folder (.md / .txt)"
                          value={localNotesFolderInput}
                          onChange={(e) => setLocalNotesFolderInput(e.target.value)}
                        />
                        <button
                          type="button"
                          className="mini-btn"
                          data-testid="import-local-academy-btn"
                          disabled={localDesktopBusy || !localNotesFolderInput.trim()}
                          onClick={() => void handleImportLocalAcademyFolder()}
                        >
                          Import Notes
                        </button>
                      </div>
                      {localDesktopMsg && (
                        <div style={{ fontSize: "0.74rem", color: "#a7f3d0" }} data-testid="local-desktop-msg">
                          {localDesktopMsg}
                        </div>
                      )}
                    </div>
                  </div>
                ) : (
                  <div className="config-section" data-testid="cloud-connection-section">
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                      <div>
                        <strong style={{ fontSize: "0.82rem" }}>Cloud Connection</strong>
                        <div style={{ fontSize: "0.75rem", color: "var(--text-secondary)", marginTop: 2 }}>
                          Gemini 4 Neon
                          {sysStatus?.gemini_key_configured === false && (
                            <span style={{ color: "var(--signal-pen)" }}> · Not configured</span>
                          )}
                        </div>
                      </div>
                      <button
                        type="button"
                        className="mini-btn"
                        disabled={testingTarget !== null}
                        onClick={() => void handleTestConnection("cloud")}
                      >
                        {testingTarget === "cloud" ? "Testing..." : "Test Cloud Connection"}
                      </button>
                    </div>
                    <input
                      type="password"
                      className="input-clean"
                      placeholder="Optional Gemini API key override"
                      value={geminiKeyInput}
                      onChange={(e) => setGeminiKeyInput(e.target.value)}
                    />
                    {cloudTestRes && (
                      <div className={`test-badge ${cloudTestRes.ok ? "ok" : "err"}`}>
                        {cloudTestRes.status} · {cloudTestRes.model} · {cloudTestRes.latency_ms}ms ·{" "}
                        {cloudTestRes.detail}
                      </div>
                    )}
                  </div>
                )}
              </>
            )}

            {/* Account & Save Footer */}
            <div className="settings-modal-footer">
              <div style={{ fontSize: "0.76rem", color: "var(--text-secondary)" }}>
                Signed in as <strong style={{ color: "var(--text-primary)" }}>{user?.email}</strong>
                {configSavedMsg ? ` · ${configSavedMsg}` : ""}
                {user?.is_admin !== false && !previewAsUser && (
                  <span
                    data-testid="build-stamp-modal"
                    className="settings-build-stamp"
                  >
                    v{authConfig?.app_version || "0.3.0"} · {authConfig?.build_sha || "local"}
                  </span>
                )}
              </div>
              <div className="settings-modal-footer-actions">
                {user?.is_admin !== false && (
                  <button
                    type="button"
                    className="mini-btn"
                    data-testid="toggle-preview-user-btn"
                    onClick={() => {
                      const next = !previewAsUser;
                      setPreviewAsUser(next);
                      const opts = next ? { curriculum: "open" } : undefined;
                      void api
                        .getMatches(opts)
                        .then((cat) => {
                          if (cat.matches.length > 0) setMatches(cat.matches);
                        })
                        .catch(() => {});
                      void api
                        .getPersonalCoachingSummary(opts)
                        .then((gp) => setPersonalSummary(gp))
                        .catch(() => {});
                    }}
                  >
                    {previewAsUser ? "Exit User View" : "View as User"}
                  </button>
                )}
                {user?.is_admin !== false && !previewAsUser && (
                  <button
                    type="button"
                    className="mini-btn"
                    data-testid="open-admin-btn"
                    onClick={() => {
                      setSettingsOpen(false);
                      navigateViewMode("admin");
                    }}
                  >
                    App Admin →
                  </button>
                )}
                {(authConfig?.auth_required || user?.auth_mode === "google_id_token") && (
                  <button type="button" className="mini-btn" onClick={handleSignOut}>
                    Sign Out
                  </button>
                )}
                {authConfig?.environment !== "cloud" && (
                  <button
                    type="button"
                    className="modal-primary-btn"
                    onClick={() => void handleSaveConfig()}
                  >
                    Save Settings
                  </button>
                )}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Unified + Add Match Modal: Upload (immediate background), Link (Drive/YouTube), & Live Camera/Sim (#232) */}
      {uploadModalOpen && (
        <div className="overlay-backdrop" onClick={() => setUploadModalOpen(false)}>
          <div
            className="config-modal upload-modal-card"
            role="dialog"
            aria-label="Add Match"
            data-testid="upload-match-modal"
            onClick={(e) => e.stopPropagation()}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <strong style={{ fontFamily: "var(--font-display)", fontSize: "1.05rem" }}>
                {repickLoading || pendingIdentityJob ? "Who's Who?" : "Add Match"}
              </strong>
              <button
                type="button"
                className="mini-btn"
                onClick={() => {
                  setRepickLoading(false);
                  setUploadModalOpen(false);
                }}
              >
                Close
              </button>
            </div>

            {isDemoUser ? (
              <div className="demo-upload-gate" data-testid="demo-upload-gate">
                <p style={{ margin: "0 0 0.9rem", color: "var(--text-secondary)", lineHeight: 1.5 }}>
                  Demo accounts cannot upload videos. Sign up with Google or Email to upload and analyze your own matches.
                </p>
                <div style={{ display: "flex", gap: "0.6rem", flexWrap: "wrap" }}>
                  <button
                    type="button"
                    className="analyze-trigger-btn"
                    data-testid="demo-signup-cta-btn"
                    style={{ padding: "0.6rem 1.1rem", fontWeight: 600 }}
                    onClick={() => {
                      setUploadModalOpen(false);
                      handleSignOut();
                    }}
                  >
                    Sign Up to Upload
                  </button>
                  <button
                    type="button"
                    className="mini-btn"
                    onClick={() => setUploadModalOpen(false)}
                  >
                    Keep Exploring Demo
                  </button>
                </div>
              </div>
            ) : repickLoading ? (
              <div className="repick-loading-card" data-testid="repick-loading-state">
                <div className="repick-loading-title">Locating both athletes in the video...</div>
                <div className="repick-progress-track" role="progressbar" aria-label="Finding athletes">
                  <div className="repick-progress-bar" />
                </div>
              </div>
            ) : pendingIdentityJob ? (
              <IdentityConfirmCard
                discovery={pendingIdentityJob.discovery}
                defaultMyName={pendingIdentityJob.defaultNameA || user?.name || "Athlete A"}
                defaultOpponentName={pendingIdentityJob.defaultNameB || ""}
                resolveAssetUrl={(p) => withAuthUrl(p)}
                busy={identityActionBusy}
                onRediscover={async (opts) => {
                  const res = await api.rediscoverUploadIdentity(pendingIdentityJob.jobId, opts);
                  setPendingIdentityJob((prev) =>
                    prev
                      ? { ...prev, jobId: res.job_id, discovery: res.discovery }
                      : { jobId: res.job_id, discovery: res.discovery },
                  );
                }}
                onConfirm={handleConfirmPendingIdentity}
              />
            ) : (
            <>
            <div className="upload-dest-row" role="group" aria-label="Save match bucket">
              <span className="upload-dest-label">Save to</span>
              <div className="upload-dest-pills">
                <button
                  type="button"
                  aria-pressed={uploadBucket === "my_matches"}
                  className={`mini-btn ${uploadBucket === "my_matches" ? "active" : ""}`}
                  onClick={() => setUploadBucket("my_matches")}
                >
                  My Matches
                </button>
                <button
                  type="button"
                  aria-pressed={uploadBucket === "film_study"}
                  className={`mini-btn ${uploadBucket === "film_study" ? "active" : ""}`}
                  onClick={() => setUploadBucket("film_study")}
                >
                  Film Study
                </button>
              </div>
            </div>

            <div className="rail-segmented" role="tablist" aria-label="Upload source">
              <button
                type="button"
                role="tab"
                aria-selected={uploadTab === "file"}
                className={`rail-seg-btn ${uploadTab === "file" ? "active" : ""}`}
                onClick={() => setUploadTab("file")}
              >
                Upload
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={uploadTab === "link"}
                className={`rail-seg-btn ${uploadTab === "link" ? "active" : ""}`}
                onClick={() => setUploadTab("link")}
              >
                Link (Drive / URL)
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={uploadTab === "live"}
                className={`rail-seg-btn ${uploadTab === "live" ? "active" : ""}`}
                onClick={() => setUploadTab("live")}
              >
                Live Camera
              </button>
            </div>

            {uploadTab === "file" && (
              <>
                <label
                  className="analyze-trigger-btn"
                  data-testid="camera-roll-upload-label"
                  style={{
                    textAlign: "center",
                    padding: "0.75rem",
                    cursor: ingestBusy ? "default" : "pointer",
                    justifyContent: "center",
                    opacity: ingestBusy ? 0.78 : 1,
                  }}
                >
                  {ingestBusy
                    ? uploadStageLabel.startsWith("Analyzing")
                      ? `Analyzing (${uploadProgress}%)...`
                      : `Uploading (${uploadProgress}%)...`
                    : "Choose Video"}
                  <input
                    type="file"
                    accept="video/*"
                    disabled={ingestBusy}
                    data-testid="camera-roll-file-input"
                    style={{ display: "none" }}
                    onChange={(e) => {
                      const file = e.target.files?.[0] || null;
                      e.target.value = "";
                      void handleDirectUploadFile(file);
                    }}
                  />
                </label>
                {authConfig?.google_client_id && (
                  <button
                    type="button"
                    className="mini-btn"
                    data-testid="google-photos-import-btn"
                    disabled={ingestBusy}
                    style={{ padding: "0.65rem", justifyContent: "center" }}
                    onClick={() => void handleGooglePhotosImport()}
                  >
                    Import from Google Photos
                  </button>
                )}
              </>
            )}

            {uploadTab !== "live" ? (
              <>
                {uploadTab === "link" && (
                  <div style={{ display: "flex", flexDirection: "column", gap: "0.5rem" }}>
                    <div className="academy-row">
                      <input
                        className="input-clean"
                        aria-label="Google Drive Video URL"
                        placeholder="Google Drive or YouTube URL"
                        value={driveUrlInput || urlInput}
                        onChange={(e) => {
                          setDriveUrlInput(e.target.value);
                          setUrlInput(e.target.value);
                        }}
                      />
                      <button
                        type="button"
                        className="mini-btn"
                        data-testid="import-drive-btn"
                        disabled={ingestBusy || !(driveUrlInput.trim() || urlInput.trim())}
                        onClick={() => {
                          const raw = (driveUrlInput || urlInput).trim();
                          if (raw.includes("drive.google.com") || /^[a-zA-Z0-9_-]{20,}$/.test(raw)) {
                            void handleGoogleDriveImport();
                          } else {
                            void handleAnalyzeUrl();
                          }
                        }}
                      >
                        {ingestBusy ? "Importing..." : "Import"}
                      </button>
                    </div>
                  </div>
                )}

                <div className="upload-trim-row" data-testid="upload-trim-row">
                  <span className="upload-dest-label">Trim (optional)</span>
                  <div className="upload-trim-inputs">
                    <input
                      className="input-clean upload-trim-input"
                      aria-label="Trim start time"
                      data-testid="upload-trim-start"
                      placeholder="Start (0:00)"
                      disabled={ingestBusy}
                      value={uploadTrimStart}
                      onChange={(e) => setUploadTrimStart(e.target.value)}
                    />
                    <span className="upload-trim-sep" aria-hidden="true">to</span>
                    <input
                      className="input-clean upload-trim-input"
                      aria-label="Trim end time"
                      data-testid="upload-trim-end"
                      placeholder="End (e.g. 5:00)"
                      disabled={ingestBusy}
                      value={uploadTrimEnd}
                      onChange={(e) => setUploadTrimEnd(e.target.value)}
                    />
                  </div>
                </div>

                {ingestBusy && (
                  <div className="upload-bg-banner" data-testid="upload-bg-banner">
                    <div>
                      {uploadStageLabel ||
                        (uploadTab === "file"
                          ? "Uploading video..."
                          : "Importing video...")}
                    </div>
                    {photosPickerUri && (
                      <div style={{ marginTop: "0.45rem", display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
                        <a
                          href={photosPickerUri}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="mini-btn"
                          data-testid="open-google-photos-picker-link"
                          style={{ textDecoration: "none" }}
                        >
                          Open Google Photos Picker
                        </a>
                        <button
                          type="button"
                          className="mini-btn"
                          onClick={() => {
                            photosCancelRef.current = true;
                            setPhotosPickerUri("");
                            setIngestBusy(false);
                          }}
                        >
                          Cancel
                        </button>
                      </div>
                    )}
                    <div
                      className="upload-progress-track"
                      data-testid="upload-progress-bar"
                      style={{ marginTop: "0.45rem" }}
                    >
                      <div
                        className="upload-progress-fill"
                        style={{ width: `${Math.max(0, Math.min(100, uploadProgress))}%` }}
                      />
                    </div>
                  </div>
                )}
              </>
            ) : (
              <div className="config-section" data-testid="live-camera-tab-panel">
                <strong style={{ fontSize: "0.84rem", color: "var(--text-secondary)" }}>Live Mat Referee &amp; Camera</strong>
                <label className="modal-field-label">
                  <span>Ruleset</span>
                  <select
                    aria-label="Live Ruleset"
                    data-testid="live-ruleset-select"
                    className="input-clean"
                    value={liveRuleset}
                    onChange={(e) => setLiveRuleset(e.target.value as RulesetId)}
                  >
                    <option value="ibjjf_v6">IBJJF</option>
                    <option value="adcc">ADCC</option>
                  </select>
                </label>
                <button
                  type="button"
                  className="analyze-trigger-btn"
                  style={{ padding: "0.65rem", justifyContent: "center" }}
                  onClick={() => void handleStartLiveCamera()}
                >
                  Use Live Camera
                </button>
                <label className="modal-field-label">
                  <span>Simulation Match</span>
                  <select
                    aria-label="Live Sim Match Selector"
                    className="input-clean"
                    value={simMatchId}
                    onChange={(e) => setSimMatchId(e.target.value)}
                  >
                    {matches.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.pill}
                      </option>
                    ))}
                  </select>
                </label>
                <button
                  type="button"
                  className="mini-btn"
                  style={{ padding: "0.6rem" }}
                  onClick={() => startLiveSim(simMatchId)}
                >
                  Simulate Live from Match Video
                </button>
                <label className="mini-btn" style={{ textAlign: "center", padding: "0.55rem", cursor: "pointer" }}>
                  Simulate Live from Local MP4
                  <input
                    type="file"
                    accept="video/mp4,video/quicktime,video/webm"
                    style={{ display: "none" }}
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      e.target.value = "";
                      if (f) startLiveSim(simMatchId, f);
                    }}
                  />
                </label>
              </div>
            )}

            {uploadProgress > 0 && !ingestBusy && (
              <div className="upload-progress-track" data-testid="upload-progress-bar">
                <div className="upload-progress-fill" style={{ width: `${uploadProgress}%` }} />
              </div>
            )}
            {uploadError && (
              <div
                style={{
                  display: "flex",
                  flexDirection: "column",
                  gap: "0.45rem",
                  padding: "0.6rem 0.75rem",
                  borderRadius: "8px",
                  background: "rgba(239, 68, 68, 0.12)",
                  border: "1px solid rgba(248, 113, 113, 0.35)",
                  fontSize: "0.78rem",
                  color: "#fecaca",
                }}
                role="alert"
              >
                <div>{uploadError}</div>
                <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
                  {feedbackReportState === "sent" ? (
                    <span data-testid="share-feedback-sent" style={{ color: "#86efac", fontWeight: 600 }}>
                      Feedback sent. Thank you!
                    </span>
                  ) : (
                    <button
                      type="button"
                      className="mini-btn"
                      data-testid="share-feedback-btn"
                      disabled={feedbackReportState === "sending"}
                      onClick={() => void handleShareUploadFeedback()}
                    >
                      {feedbackReportState === "sending" ? "Sending..." : "Share Feedback"}
                    </button>
                  )}
                  {feedbackReportState === "failed" && (
                    <span style={{ color: "#fca5a5" }}>Could not send report. Try again.</span>
                  )}
                </div>
              </div>
            )}
            </>
            )}
          </div>
        </div>
      )}

      {highlightReelOpen && activeMatch && (
        <Suspense fallback={null}>
          <LazyHighlightReelModal
            match={activeMatch}
            defaultCustomizeOpen={Boolean(activeHighlightReel)}
            onClose={() => setHighlightReelOpen(false)}
            onReelReady={(matchId, reel) =>
              setReadyReelsByMatch((prev) => ({ ...prev, [matchId]: reel }))
            }
          />
        </Suspense>
      )}

      {pendingRemoveMatch && (
        <div
          className="overlay-backdrop"
          onClick={() => {
            if (!removeBusy) setPendingRemoveMatch(null);
          }}
        >
          <div
            className="lightbox-card confirm-remove-card"
            role="dialog"
            aria-modal="true"
            aria-label="Confirm match removal"
            data-testid="confirm-remove-match-modal"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="lightbox-header">
              <div className="lightbox-title">Remove match?</div>
            </div>
            <p className="confirm-remove-copy">
              Remove <strong>{pendingRemoveMatch.pill}</strong> from your library?
            </p>
            <div className="confirm-remove-actions">
              <button
                type="button"
                className="mini-btn"
                data-testid="cancel-remove-match-btn"
                disabled={removeBusy}
                onClick={() => setPendingRemoveMatch(null)}
              >
                Cancel
              </button>
              <button
                type="button"
                className="mini-btn confirm-remove-btn"
                data-testid="confirm-remove-match-btn"
                disabled={removeBusy}
                onClick={async () => {
                  setRemoveBusy(true);
                  try {
                    await handleDeleteMatch(pendingRemoveMatch.id);
                  } finally {
                    setRemoveBusy(false);
                    setPendingRemoveMatch(null);
                  }
                }}
              >
                {removeBusy ? "Removing..." : "Remove"}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Shared On-Page Reference Video Modal (Overview Home Gameplan & Film Study Scouting) */}
      {referenceModal && (
        <div className="overlay-backdrop" onClick={() => setReferenceModal(null)}>
          <div
            className="lightbox-card reference-modal-card"
            data-testid="reference-video-modal"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="lightbox-header">
              <div style={{ minWidth: 0 }}>
                <div className="lightbox-title">{referenceModal.title}</div>
                {referenceModal.subtitle && (
                  <div className="reference-modal-sub">{referenceModal.subtitle}</div>
                )}
              </div>
              <button
                type="button"
                className="mini-btn"
                data-testid="close-reference-modal-btn"
                onClick={() => setReferenceModal(null)}
              >
                Close
              </button>
            </div>
            <EmbeddedReferenceVideo
              url={referenceModal.url}
              title={referenceModal.title}
              startSec={referenceModal.startSec}
              excerpt={referenceModal.excerpt}
              resolveVideoUrl={(u) => (shareToken ? u : withAuthUrl(u))}
              testId="reference-modal-video"
            />
          </div>
        </div>
      )}
    </div>
  );
}
