import type {
  AcademyProfile,
  AcademyReference,
  AdminOverviewResponse,
  AthleteAnchorPoint,
  AuthConfig,
  AuthUser,
  ConnectionTestResult,
  EncyclopediaMatchRow,
  EncyclopediaStats,
  FilmStudySummary,
  IdentityDiscoveryPayload,
  LocalAcademyImportResponse,
  LocalFolderScanResponse,
  LocalHardwareStatus,
  MatchBucket,
  ModelProfile,
  PersonalCoachingSummary,
  PinnedDrill,
  RulesetId,
  SharedMatchPayload,
  ShareLinkResponse,
  ShowcaseEvent,
  ShowcaseMatch,
  SystemStatusResponse,
  TeamRosterItem,
  UploadInitResponse,
} from "./types";

const TOKEN_STORAGE_KEY = "rollmetrics_google_id_token";
const BOOTSTRAP_CACHE_KEY = "rm_bootstrap_cache_v2";
const MATCHES_SESSION_KEY = "rm_matches_cache_v2";
let memoryToken = "";
let onUnauthorizedHandler: (() => void) | null = null;

export interface BootstrapResponse {
  user: AuthUser;
  default_match_id: string;
  matches: ShowcaseMatch[];
  personal_summary?: PersonalCoachingSummary | null;
}

function tokenFingerprint(token: string): string {
  let h = 2166136261;
  for (let i = 0; i < token.length; i += 1) {
    h ^= token.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return `${token.length}:${(h >>> 0).toString(16)}`;
}

export function clearBootstrapCache(): void {
  try {
    if (typeof localStorage !== "undefined" && typeof localStorage.removeItem === "function") {
      localStorage.removeItem(BOOTSTRAP_CACHE_KEY);
    }
  } catch {
    // Ignore storage errors
  }
  try {
    if (typeof sessionStorage !== "undefined" && typeof sessionStorage.removeItem === "function") {
      sessionStorage.removeItem(MATCHES_SESSION_KEY);
      sessionStorage.removeItem(BOOTSTRAP_CACHE_KEY);
    }
  } catch {
    // Ignore storage errors
  }
}

function readCachedBootstrapRecord(): {
  fp: string;
  etag?: string;
  payload: BootstrapResponse;
} | null {
  const token = getStoredToken();
  if (!token) return null;
  const fp = tokenFingerprint(token);
  try {
    if (typeof localStorage !== "undefined" && typeof localStorage.getItem === "function") {
      const raw = localStorage.getItem(BOOTSTRAP_CACHE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw) as {
          fp?: string;
          etag?: string;
          payload?: BootstrapResponse;
        };
        if (
          parsed?.fp === fp &&
          parsed.payload?.user?.email &&
          Array.isArray(parsed.payload.matches)
        ) {
          return { fp, etag: parsed.etag, payload: parsed.payload };
        }
      }
    }
  } catch {
    // Ignore storage errors
  }
  return null;
}

export function readCachedBootstrap(): BootstrapResponse | null {
  return readCachedBootstrapRecord()?.payload ?? null;
}

export function writeCachedBootstrap(payload: BootstrapResponse, etag?: string | null): void {
  const token = getStoredToken();
  if (!token || !payload?.user?.email || !Array.isArray(payload.matches)) return;
  const record = JSON.stringify({
    fp: tokenFingerprint(token),
    etag: etag || "",
    payload,
  });
  try {
    if (typeof localStorage !== "undefined" && typeof localStorage.setItem === "function") {
      localStorage.setItem(BOOTSTRAP_CACHE_KEY, record);
    }
  } catch {
    // Ignore quota/storage errors
  }
}

export function setOnUnauthorizedHandler(fn: (() => void) | null): void {
  onUnauthorizedHandler = fn;
}

export function getStoredToken(): string {
  try {
    if (typeof localStorage !== "undefined" && typeof localStorage.getItem === "function") {
      return localStorage.getItem(TOKEN_STORAGE_KEY) || memoryToken;
    }
  } catch {
    // Ignore storage errors in restricted contexts
  }
  return memoryToken;
}

export function setStoredToken(token: string): void {
  const prev = getStoredToken();
  memoryToken = token;
  if (!token || token !== prev) {
    clearBootstrapCache();
  }
  try {
    if (typeof localStorage !== "undefined" && typeof localStorage.setItem === "function") {
      if (token) {
        localStorage.setItem(TOKEN_STORAGE_KEY, token);
      } else {
        localStorage.removeItem(TOKEN_STORAGE_KEY);
      }
    }
  } catch {
    // Ignore storage errors in restricted contexts
  }
}

export function withAuthUrl(path: string, token?: string): string {
  const activeToken = token ?? getStoredToken();
  if (!activeToken) return path;
  const sep = path.includes("?") ? "&" : "?";
  return `${path}${sep}token=${encodeURIComponent(activeToken)}`;
}

async function apiFetch<T>(
  path: string,
  init: RequestInit & { skipUnauthorized?: boolean } = {},
): Promise<T> {
  const { skipUnauthorized, ...fetchInit } = init;
  const token = getStoredToken();
  const headers = new Headers(fetchInit.headers || {});
  if (token && !headers.has("Authorization")) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  if (fetchInit.body && !(fetchInit.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const resp = await fetch(path, { credentials: "include", ...fetchInit, headers });
  if (!resp.ok) {
    if (resp.status === 401 && !skipUnauthorized) {
      setStoredToken("");
      onUnauthorizedHandler?.();
    }
    let detail = `HTTP ${resp.status}`;
    try {
      const errJson = await resp.json();
      if (errJson?.detail) detail = String(errJson.detail);
    } catch {
      // Fallback to status string
    }
    const err = new Error(detail) as Error & { errorId?: string; status?: number };
    const headerErrId = resp.headers?.get?.("X-RollMetrics-Error-Id") || "";
    if (headerErrId) err.errorId = headerErrId;
    err.status = resp.status;
    throw err;
  }
  return (await resp.json()) as T;
}

function fmtSec(sec: number): string {
  const s = Math.max(0, Math.round(sec));
  return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}

export function mapAdjudicatedSnapshotToMatch(
  res: Record<string, unknown>,
  label: string,
): ShowcaseMatch {
  const snap = ((res.snapshot as Record<string, unknown>) || res) as Record<string, unknown>;
  const div = (snap.division as Record<string, unknown>) || {};
  const timeline = (snap.timeline as Array<Record<string, unknown>>) || [];

  let ptsA = 0;
  let advA = 0;
  let penA = 0;
  let ptsB = 0;
  let advB = 0;
  let penB = 0;

  const events: ShowcaseEvent[] = timeline.map((ev, idx) => {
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
    const summaryText = String(ev.summary || "").trim();
    const rulingText = String(ev.ruling_reason || "").trim();
    const call =
      addPts > 0
        ? `+${addPts} PTS`
        : addAdv > 0
          ? `+${addAdv} ADV`
          : addPen > 0
            ? `+${addPen} PEN`
            : rawKind === "position_change"
              ? `${summaryText} ${rulingText}`.toLowerCase().includes("guard pull")
                ? "GUARD PULL"
                : `${summaryText} ${rulingText}`.toLowerCase().includes("scramble") || !summaryText
                  ? "SCRAMBLE"
                  : "TRANSITION"
              : rawKind.replace(/_/g, " ").toUpperCase();
    const detailText =
      rawKind === "position_change"
        ? summaryText && summaryText.toLowerCase() !== "position change"
          ? summaryText.replace(/\.$/, "")
          : call === "SCRAMBLE"
            ? "Scramble"
            : call === "GUARD PULL"
              ? "Guard Pull"
              : "Transition"
        : rawKind.replace(/_/g, " ");
    const recs = (ev.cta_recommendations as Array<Record<string, unknown>>) || [];
    const ts = Number(ev.timestamp_sec || 0);

    return {
      id: String(ev.event_id || `ev-${idx + 1}`),
      video_sec: ts,
      time_str: fmtSec(ts),
      clock_str: String(ev.match_clock_str || fmtSec(Math.max(0, 300 - ts))),
      actor,
      call,
      detail: detailText,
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

  const belt = (String(div.belt || "white").toLowerCase() as ShowcaseMatch["belt"]) || "white";
  const regSec = Number(div.duration_sec || 300);
  const nameA = String(div.athlete_a_name || "Athlete A");
  const nameB = String(div.athlete_b_name || "Athlete B");
  const coachingSummary = (snap.coaching_summary as Array<Record<string, unknown>>) || [];
  const topCtaLinks = coachingSummary.slice(0, 2).map((item) => ({
    label: String(item.title || "IBJJF Gi Curriculum"),
    url: String(item.source_url || "local://bjj-curricula/ibjjf-adult-gi"),
  }));
  const defaultCta =
    topCtaLinks.length > 0
      ? topCtaLinks
      : [{ label: "IBJJF Gi Guard & Passing Fundamentals", url: "local://bjj-curricula/ibjjf-adult-gi" }];

  return {
    id: `custom_${Date.now()}`,
    pill: label,
    title: label,
    belt,
    belt_label: `${belt[0].toUpperCase()}${belt.slice(1)} Belt · ${String(div.uniform || "gi").toUpperCase()}`,
    regulation_sec: regSec,
    video_duration_sec: regSec,
    video_start_sec: 0,
    video_end_sec: regSec,
    athlete_a: { name: nameA, belt, gi: "white" },
    athlete_b: { name: nameB, belt, gi: "blue" },
    winner: String(snap.winner || "A") === "B" ? "B" : "A",
    win_label: String(snap.win_method || "").toLowerCase().includes("sub") ? "SUB" : "WIN",
    video_url: res.video_url ? String(res.video_url) : undefined,
    video_path: res.video_path ? String(res.video_path) : undefined,
    coach_summary: {
      overview: `${nameA} and ${nameB} finished at ${ptsA}-${ptsB} points (${advA}-${advB} advantages, ${penA}-${penB} penalties). Control of grips and 3.0-second stabilization windows decided the key exchanges.`,
      athlete_a: {
        name: nameA,
        gi: "white",
        cues: [
          "Establish first grip before initiating guard pulls or level changes.",
          "Hold every scoring position for a full 3.0 seconds before chaining to the next attack.",
        ],
        cta_links: defaultCta,
      },
      athlete_b: {
        name: nameB,
        gi: "blue",
        cues: [
          "Win inside elbow space early to prevent opponent stabilization.",
          "Stay active in neutral tie-ups to avoid stalling penalties.",
        ],
        cta_links: defaultCta,
      },
    },
    events,
    ...(Array.isArray(res.position_segments)
      ? { position_segments: res.position_segments as ShowcaseMatch["position_segments"] }
      : {}),
    ...(res.position_summary && typeof res.position_summary === "object"
      ? { position_summary: res.position_summary as ShowcaseMatch["position_summary"] }
      : {}),
    ...(res.scoring_breakdown && typeof res.scoring_breakdown === "object"
      ? {
          scoring_breakdown: res.scoring_breakdown as ShowcaseMatch["scoring_breakdown"],
          scoring_mode: String(
            (res.scoring_breakdown as Record<string, unknown>).scoring_mode || "auto",
          ),
        }
      : {}),
  };
}

export const api = {
  getAuthConfig: () => apiFetch<AuthConfig>("/api/auth/config"),
  getIbjjfRulebook: () =>
    apiFetch<{
      version: string;
      title: string;
      count: number;
      articles: Array<{ id: string; article: string; title: string; text: string; source_url: string }>;
    }>("/api/rules/ibjjf-v6-1"),
  getMe: () => apiFetch<AuthUser>("/api/auth/me"),
  probeSession: () => apiFetch<AuthUser>("/api/auth/me", { skipUnauthorized: true }),
  getBootstrap: async (knownUser?: AuthUser | null): Promise<BootstrapResponse> => {
    const token = getStoredToken();
    const cached = readCachedBootstrapRecord();
    try {
      const headers = new Headers();
      if (token) {
        headers.set("Authorization", `Bearer ${token}`);
      }
      if (cached?.etag) {
        headers.set("If-None-Match", cached.etag);
      }
      const resp = await fetch("/api/bootstrap", { credentials: "include", headers });
      if (resp.status === 304 && cached?.payload) {
        return cached.payload;
      }
      if (resp.ok) {
        const boot = (await resp.json()) as Partial<BootstrapResponse>;
        if (boot && Array.isArray(boot.matches) && boot.user?.email) {
          const normalized: BootstrapResponse = {
            user: boot.user,
            default_match_id: boot.default_match_id || boot.matches[0]?.id || "mc9_semifinal",
            matches: boot.matches,
            personal_summary: boot.personal_summary ?? null,
          };
          writeCachedBootstrap(normalized, resp.headers?.get?.("etag"));
          return normalized;
        }
      }
    } catch {
      // Fall back to separate [getMe, getMatches] requests when /api/bootstrap is unavailable
    }

    const [me, catalog] = await Promise.all([
      knownUser?.email ? Promise.resolve(knownUser) : api.getMe(),
      api.getMatches(),
    ]);
    const fallback: BootstrapResponse = {
      user: me,
      default_match_id: catalog.default_match_id || catalog.matches[0]?.id || "mc9_semifinal",
      matches: catalog.matches,
      personal_summary: undefined,
    };
    writeCachedBootstrap(fallback);
    return fallback;
  },
  updateMyProfile: (payload: {
    name?: string;
    picture?: string;
    belt?: string;
    academy?: string;
    coach?: string;
    academy_id?: string;
    academy_name?: string;
  }) =>
    apiFetch<AuthUser>("/api/me/profile", {
      method: "PUT",
      body: JSON.stringify(payload),
    }),
  exchangeGoogleToken: (idToken: string) =>
    apiFetch<{ token: string; user: AuthUser }>("/api/auth/google", {
      method: "POST",
      body: JSON.stringify({ id_token: idToken, credential: idToken }),
      skipUnauthorized: true,
    }),
  startEmailOtp: (email: string) =>
    apiFetch<{ ok: boolean; sent: boolean; dev_code?: string; detail?: string }>(
      "/api/auth/email/start",
      {
        method: "POST",
        body: JSON.stringify({ email }),
        skipUnauthorized: true,
      },
    ),
  verifyEmailOtp: (email: string, code: string) =>
    apiFetch<{ token: string; user: AuthUser }>("/api/auth/email/verify", {
      method: "POST",
      body: JSON.stringify({ email, code }),
      skipUnauthorized: true,
    }),
  logout: () =>
    apiFetch<{ ok: boolean }>("/api/auth/logout", {
      method: "POST",
      skipUnauthorized: true,
    }),
  demoLogin: () =>
    apiFetch<{ token: string; user: AuthUser }>("/api/auth/demo-login", {
      method: "POST",
      skipUnauthorized: true,
    }),
  getMatches: (opts?: { curriculum?: string }) =>
    apiFetch<{ default_match_id: string; matches: ShowcaseMatch[] }>(
      opts?.curriculum ? `/api/matches?curriculum=${encodeURIComponent(opts.curriculum)}` : "/api/matches",
    ),
  getPersonalCoachingSummary: (opts?: { curriculum?: string }) =>
    apiFetch<PersonalCoachingSummary>(
      opts?.curriculum
        ? `/api/me/coaching-summary?curriculum=${encodeURIComponent(opts.curriculum)}`
        : "/api/me/coaching-summary",
      { skipUnauthorized: true },
    ),
  recordWatchedVideo: (url: string, title = "", opts?: { curriculum?: string }) =>
    apiFetch<{
      watched_count: number;
      watched_urls: string[];
      personal_summary: PersonalCoachingSummary;
    }>(
      opts?.curriculum
        ? `/api/me/watch-history?curriculum=${encodeURIComponent(opts.curriculum)}`
        : "/api/me/watch-history",
      {
        method: "POST",
        body: JSON.stringify({ url, title }),
        skipUnauthorized: true,
      },
    ),
  getFilmStudySummary: (athlete: string, opts?: { curriculum?: string }) => {
    const qs = new URLSearchParams({ athlete });
    if (opts?.curriculum) qs.set("curriculum", opts.curriculum);
    return apiFetch<FilmStudySummary>(`/api/film-study/summary?${qs.toString()}`);
  },
  getAdminOverview: () => apiFetch<AdminOverviewResponse>("/api/admin/overview"),
  getMlAdminOverview: () => apiFetch<AdminOverviewResponse>("/api/ml/overview"),
  getAdminEncyclopediaStats: () =>
    apiFetch<EncyclopediaStats>("/api/admin/encyclopedia/stats"),
  getAdminEncyclopediaMatches: (params: {
    q?: string;
    belt?: string;
    uniform?: string;
    footage_type?: string;
    source?: string;
    gcs_only?: boolean;
    segmented_only?: boolean;
    annotated_only?: boolean;
    limit?: number;
  }) => {
    const qs = new URLSearchParams();
    if (params.q) qs.set("q", params.q);
    if (params.belt) qs.set("belt", params.belt);
    if (params.uniform) qs.set("uniform", params.uniform);
    if (params.footage_type) qs.set("footage_type", params.footage_type);
    if (params.source) qs.set("source", params.source);
    if (params.gcs_only) qs.set("gcs_only", "true");
    if (params.segmented_only) qs.set("segmented_only", "true");
    if (params.annotated_only) qs.set("annotated_only", "true");
    if (params.limit) qs.set("limit", String(params.limit));
    return apiFetch<{ items: EncyclopediaMatchRow[]; count: number }>(
      `/api/admin/encyclopedia/matches?${qs.toString()}`,
    );
  },
  patchAdminEncyclopediaMatch: (
    matchId: string,
    payload: {
      belt?: string;
      uniform?: string;
      tags?: string;
      notes?: string;
      active_bout_start_sec?: number | null;
      active_bout_end_sec?: number | null;
    },
  ) =>
    apiFetch<EncyclopediaMatchRow>(
      `/api/admin/encyclopedia/matches/${encodeURIComponent(matchId)}`,
      {
        method: "PATCH",
        body: JSON.stringify(payload),
      },
    ),
  getAdminAnnotationQueue: (queue: "scoreboard_ocr" | "matside" | "heldout" = "matside") =>
    apiFetch<{
      queue: string;
      total: number;
      completed: number;
      items: Array<{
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
        moments: Array<{ video_sec: number; label: string }>;
        human_annotated: boolean;
        source_badge: string;
      }>;
    }>(`/api/admin/annotations/queue?queue=${encodeURIComponent(queue)}`),
  saveAdminAnnotation: (matchId: string, payload: Record<string, unknown>) =>
    apiFetch<{ status: string; annotation: Record<string, unknown> }>(
      `/api/admin/annotations/${encodeURIComponent(matchId)}`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
    ),
  getAdminCurricula: (params?: { q?: string; curriculum?: string; limit?: number }) => {
    const qs = new URLSearchParams();
    if (params?.q) qs.set("q", params.q);
    if (params?.curriculum) qs.set("curriculum", params.curriculum);
    if (params?.limit) qs.set("limit", String(params.limit));
    const suffix = qs.toString();
    return apiFetch<{
      active_curriculum?: string;
      count: number;
      total_cta: number;
      total_ibjjf: number;
      items: Array<{
        doc_id: string;
        curriculum_id: string;
        curriculum_label: string;
        visibility: string;
        title: string;
        section_slug?: string;
        section_name?: string;
        section_order?: number;
        lesson_id?: string;
        lesson_title?: string;
        lesson_order?: number;
        video_order?: number;
        duration_sec?: number;
        position: string;
        belt: string;
        points?: number;
        legality_v61?: Record<string, string>;
        coaching_cue?: string;
        timestamp_sec: number;
        source_url: string;
        description?: string;
        transcript_count?: number;
        segment_count?: number;
        text: string;
        transcript?: Array<{
          timestamp_sec: number;
          timestamp_label: string;
          speaker: string;
          text: string;
        }>;
        segments?: Array<{
          start_sec: number;
          end_sec: number;
          timestamp_label: string;
          title: string;
          coaching_cues: string[];
        }>;
        micro_details?: string[];
        key_grips?: Array<{ hand: string; target: string; detail: string }>;
        common_mistakes?: string[];
        page_url?: string;
      }>;
    }>(`/api/admin/curricula${suffix ? `?${suffix}` : ""}`);
  },
  getAdminCurriculumDetail: (docId: string) =>
    apiFetch<{
      doc_id: string;
      curriculum_id: string;
      curriculum_label: string;
      visibility: string;
      title: string;
      section_slug?: string;
      section_name?: string;
      section_order?: number;
      lesson_id?: string;
      lesson_title?: string;
      lesson_order?: number;
      video_order?: number;
      duration_sec?: number;
      position: string;
      belt: string;
      points?: number;
      legality_v61?: Record<string, string>;
      coaching_cue?: string;
      timestamp_sec: number;
      source_url: string;
      description?: string;
      transcript_count?: number;
      segment_count?: number;
      text: string;
      transcript?: Array<{
        timestamp_sec: number;
        timestamp_label: string;
        speaker: string;
        text: string;
      }>;
      segments?: Array<{
        start_sec: number;
        end_sec: number;
        timestamp_label: string;
        title: string;
        coaching_cues: string[];
      }>;
      micro_details?: string[];
      key_grips?: Array<{ hand: string; target: string; detail: string }>;
      common_mistakes?: string[];
      page_url?: string;
    }>(`/api/admin/curricula/${encodeURIComponent(docId)}`),
  getMyAcademy: () => apiFetch<AcademyProfile>("/api/academies/me", { skipUnauthorized: true }),
  updateMyAcademy: (payload: { academy_name: string; academy_id?: string }) =>
    apiFetch<AcademyProfile>("/api/academies/me", {
      method: "PUT",
      body: JSON.stringify(payload),
    }),
  getMyAcademyReferences: () =>
    apiFetch<{ academy_id?: string; academy_name?: string; references: AcademyReference[] }>(
      "/api/academies/me/references",
    ),
  addMyAcademyReference: (payload: {
    title: string;
    position?: string;
    notes?: string;
    source_url?: string;
    belt?: string;
  }) =>
    apiFetch<{ reference?: AcademyReference; ok?: boolean }>("/api/academies/me/references", {
      method: "POST",
      body: JSON.stringify({
        title: payload.title,
        text: (payload.notes || "").trim() || payload.title,
        position: payload.position || "all",
        source_url: payload.source_url || "",
        belt: payload.belt || "white",
        reference_type: payload.source_url ? "video" : "note",
      }),
    }),
  initUpload: (payload: {
    filename: string;
    content_type: string;
    size_bytes: number;
    bucket: MatchBucket;
    uniform: "gi" | "nogi";
    belt: string;
    athlete_a_name: string;
    athlete_b_name: string;
    athlete_a_gi: "white" | "blue" | "black";
    athlete_b_gi: "white" | "blue" | "black";
    title?: string;
    ruleset?: RulesetId;
    trim_start_sec?: number;
    trim_end_sec?: number;
    athlete_a_anchor?: AthleteAnchorPoint;
    athlete_b_anchor?: AthleteAnchorPoint;
  }) =>
    apiFetch<UploadInitResponse>("/api/uploads/init", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  completeUpload: (payload: {
    upload_id: string;
    profile?: ModelProfile;
    async_mode?: boolean;
    pause_for_identity?: boolean;
    title?: string;
    bucket?: MatchBucket;
    uniform?: "gi" | "nogi";
    belt?: string;
    ruleset?: RulesetId;
    athlete_a_name?: string;
    athlete_b_name?: string;
    athlete_a_gi?: "white" | "blue" | "black";
    athlete_b_gi?: "white" | "blue" | "black";
  }) =>
    apiFetch<{
      match?: ShowcaseMatch | null;
      snapshot?: Record<string, unknown>;
      job_id?: string;
      status?: string;
      progress?: number;
      stage?: string;
      discovery?: IdentityDiscoveryPayload | null;
    }>("/api/uploads/complete", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getUploadJob: (jobId: string) =>
    apiFetch<{
      job_id: string;
      status: "queued" | "analyzing" | "awaiting_identity" | "completed" | "failed";
      progress: number;
      stage: string;
      match?: ShowcaseMatch | null;
      result?: Record<string, unknown> | null;
      discovery?: IdentityDiscoveryPayload | null;
      error?: string;
    }>(`/api/uploads/jobs/${encodeURIComponent(jobId)}`),
  rediscoverUploadIdentity: (
    jobId: string,
    payload: {
      frame_sec?: number;
      point_a?: [number, number];
      point_b?: [number, number];
    },
  ) =>
    apiFetch<{ job_id: string; discovery: IdentityDiscoveryPayload }>(
      `/api/uploads/jobs/${encodeURIComponent(jobId)}/rediscover`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
    ),
  confirmUploadIdentity: (
    jobId: string,
    payload: {
      athlete_a_person: "person_1" | "person_2";
      athlete_a_name: string;
      athlete_b_name: string;
      uniform: "gi" | "nogi";
      belt: string;
      ruleset: RulesetId;
      title?: string;
      trim_start_sec?: number;
      trim_end_sec?: number;
      auto_proceeded?: boolean;
    },
  ) =>
    apiFetch<{
      job_id: string;
      status: string;
      progress: number;
      stage: string;
    }>(`/api/uploads/jobs/${encodeURIComponent(jobId)}/confirm-identity`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  swapMatchAthletes: (
    matchId: string,
    payload: {
      mode: "whole_match" | "from_timestamp" | "confirm_only";
      from_timestamp_sec?: number;
      athlete_a_name?: string;
      athlete_b_name?: string;
      confirm_identity?: boolean;
    },
  ) =>
    apiFetch<{ ok: boolean; match: ShowcaseMatch }>(
      `/api/matches/${encodeURIComponent(matchId)}/swap-athletes`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
    ),
  repickMatchIdentity: (matchId: string) =>
    apiFetch<{
      job_id: string;
      status: string;
      discovery: IdentityDiscoveryPayload;
    }>(`/api/matches/${encodeURIComponent(matchId)}/repick-identity`, {
      method: "POST",
    }),
  uploadGoogleDrive: (payload: {
    drive_url: string;
    title?: string;
    bucket: MatchBucket;
    uniform: "gi" | "nogi";
    belt: string;
    athlete_a_name: string;
    athlete_b_name: string;
    athlete_a_gi: "white" | "blue" | "black";
    athlete_b_gi: "white" | "blue" | "black";
    profile?: ModelProfile;
    ruleset?: RulesetId;
    trim_start_sec?: number;
    trim_end_sec?: number;
    athlete_a_anchor?: AthleteAnchorPoint;
    athlete_b_anchor?: AthleteAnchorPoint;
  }) =>
    apiFetch<{ match: ShowcaseMatch; snapshot: Record<string, unknown> }>(
      "/api/uploads/google-drive",
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
    ),
  createGooglePhotosSession: (accessToken: string) =>
    apiFetch<{
      session_id: string;
      picker_uri: string;
      polling_config?: Record<string, unknown>;
      expire_time?: string;
      media_items_set?: boolean;
    }>("/api/uploads/google-photos/session", {
      method: "POST",
      body: JSON.stringify({ access_token: accessToken }),
    }),
  pollGooglePhotosSession: (sessionId: string, accessToken: string) =>
    apiFetch<{
      session_id: string;
      media_items_set: boolean;
      item?: {
        id: string;
        type: string;
        filename: string;
        mime_type: string;
        base_url: string;
      } | null;
    }>(`/api/uploads/google-photos/session/${encodeURIComponent(sessionId)}`, {
      headers: { "X-Google-Photos-Token": accessToken },
    }),
  importGooglePhotosVideo: (payload: {
    access_token: string;
    base_url: string;
    filename?: string;
    mime_type?: string;
    bucket: MatchBucket;
    profile?: ModelProfile;
    async_mode?: boolean;
    pause_for_identity?: boolean;
  }) =>
    apiFetch<{
      match?: ShowcaseMatch | null;
      job_id?: string;
      status?: string;
      progress?: number;
      stage?: string;
    }>("/api/uploads/google-photos/import", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  createShareLink: (matchId: string) =>
    apiFetch<ShareLinkResponse>(`/api/matches/${encodeURIComponent(matchId)}/share`, {
      method: "POST",
    }),
  revokeShareLink: (token: string) =>
    apiFetch<{ ok: boolean; token: string }>(`/api/share/${encodeURIComponent(token)}`, {
      method: "DELETE",
    }),
  deleteMatch: (matchId: string) =>
    apiFetch<{ ok: boolean; match_id: string }>(`/api/matches/${encodeURIComponent(matchId)}`, {
      method: "DELETE",
    }),
  updateMatchMetadata: (
    matchId: string,
    payload: {
      title?: string;
      bucket?: MatchBucket;
      uniform?: "gi" | "nogi";
      belt?: string;
      ruleset?: RulesetId;
      athlete_a_name?: string;
      athlete_b_name?: string;
      athlete_a_gi?: "white" | "blue" | "black";
      athlete_b_gi?: "white" | "blue" | "black";
    },
  ) =>
    apiFetch<{ ok: boolean; match: ShowcaseMatch }>(`/api/matches/${encodeURIComponent(matchId)}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),
  updateMatchMoments: (
    matchId: string,
    payload: {
      events: ShowcaseEvent[];
      ruleset?: RulesetId;
      opt_in_feedback?: boolean;
    },
  ) =>
    apiFetch<{ match: ShowcaseMatch; feedback_logged?: boolean }>(
      `/api/matches/${encodeURIComponent(matchId)}/moments`,
      {
        method: "PUT",
        body: JSON.stringify(payload),
      },
    ),
  submitMomentFeedback: (matchId: string, eventId: string, note: string) =>
    apiFetch<{ ok: boolean; match_id: string; event_id: string; feedback_logged: boolean }>(
      `/api/matches/${encodeURIComponent(matchId)}/events/${encodeURIComponent(eventId)}/feedback`,
      {
        method: "POST",
        body: JSON.stringify({ note }),
      },
    ),
  getTeamRoster: () => apiFetch<{ roster: TeamRosterItem[] }>("/api/team/roster"),
  updateMatchReview: (
    matchId: string,
    payload: {
      review_status?: "needs_review" | "reviewed";
      pin_drill?: PinnedDrill;
    },
  ) =>
    apiFetch<{
      match_id: string;
      review_status: "needs_review" | "reviewed";
      pinned_drills: PinnedDrill[];
    }>(`/api/matches/${encodeURIComponent(matchId)}/review`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  autoTagAcademyReference: (payload: { url?: string; title?: string; notes?: string }) =>
    apiFetch<{ title: string; position: string; belt: string; tags: string[]; summary: string }>(
      "/api/academies/me/references/auto-tag",
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
    ),
  getExportDataUrl: () => withAuthUrl("/api/me/export.zip"),
  getSharedMatch: (token: string) =>
    apiFetch<SharedMatchPayload>(`/api/share/${encodeURIComponent(token)}`),
  generateSharedHighlight: (
    token: string,
    payload: { start_sec: number; duration_sec: number; speed: number },
  ) =>
    apiFetch<{ filename: string; url: string }>(
      `/api/share/${encodeURIComponent(token)}/highlight`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
    ),
  getLocalHardware: () => apiFetch<LocalHardwareStatus>("/api/local/hardware"),
  getCurricula: (q?: string) =>
    apiFetch<import("./types").CurriculaResponse>(
      `/api/knowledge/curricula${q ? `?q=${encodeURIComponent(q)}` : ""}`,
    ),
  scanLocalFolder: (folder_path: string) =>
    apiFetch<LocalFolderScanResponse>("/api/local/folder/scan", {
      method: "POST",
      body: JSON.stringify({ folder_path }),
    }),
  analyzeLocalVideo: (payload: {
    video_path: string;
    title?: string;
    belt?: string;
    uniform?: "gi" | "nogi";
    bucket?: MatchBucket;
  }) =>
    apiFetch<{ match: ShowcaseMatch; snapshot: Record<string, unknown> }>(
      "/api/local/folder/analyze",
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
    ),
  importLocalAcademyFolder: (payload: {
    folder_path: string;
    academy_id?: string;
    academy_name?: string;
  }) =>
    apiFetch<LocalAcademyImportResponse>("/api/local/academy/import-folder", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  updateMatchBucket: (matchId: string, bucket: MatchBucket) =>
    apiFetch<{ match_id: string; bucket: MatchBucket; owner_email: string }>(
      `/api/matches/${encodeURIComponent(matchId)}/bucket`,
      {
        method: "POST",
        body: JSON.stringify({ bucket }),
      },
    ),
  getSystemStatus: () => apiFetch<SystemStatusResponse>("/api/system/status"),
  switchProfile: (profile: ModelProfile) =>
    apiFetch<{ active_profile: ModelProfile }>("/api/system/profile", {
      method: "POST",
      body: JSON.stringify({ profile }),
    }),
  saveSystemConfig: (payload: {
    profile?: ModelProfile;
    ollama_base_url?: string;
    ollama_vision_model?: string;
    gemini_api_key?: string;
  }) =>
    apiFetch<{
      active_profile: ModelProfile;
      ollama_base_url: string;
      ollama_vision_model: string;
      gemini_key_configured: boolean;
    }>("/api/system/config", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  testConnection: (payload: {
    target: "local" | "cloud";
    ollama_base_url?: string;
    ollama_vision_model?: string;
    gemini_api_key?: string;
  }) =>
    apiFetch<ConnectionTestResult>("/api/system/test-connection", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  analyzeUpload: (file: File, profile: ModelProfile, divisionJson?: string) => {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("profile", profile);
    fd.append("sample_fps", "0.5");
    if (divisionJson) {
      fd.append("division_json", divisionJson);
    }
    return apiFetch<Record<string, unknown>>("/api/analyze/upload", {
      method: "POST",
      body: fd,
    });
  },
  analyzeUrl: (
    url: string,
    profile: ModelProfile,
    meta?: {
      title?: string;
      bucket?: MatchBucket;
      uniform?: "gi" | "nogi";
      belt?: string;
      ruleset?: RulesetId;
      athlete_a_name?: string;
      athlete_b_name?: string;
      athlete_a_gi?: "white" | "blue" | "black";
      athlete_b_gi?: "white" | "blue" | "black";
      async_mode?: boolean;
    },
  ) =>
    apiFetch<Record<string, unknown>>("/api/analyze/url", {
      method: "POST",
      body: JSON.stringify({ url, profile, sample_fps: 0.5, ...(meta || {}) }),
    }),
  submitBugReport: (payload: {
    error_id?: string;
    user_message?: string;
    note?: string;
    context?: Record<string, unknown>;
  }) =>
    apiFetch<{ ok: boolean; report_id: string; delivery: string }>("/api/feedback/bug-report", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  generateBoard: (payload: {
    match_id?: string;
    video_path?: string;
    center_timestamp_sec: number;
    title: string;
    cues: string[];
  }) =>
    apiFetch<{ filename: string; output_path: string; url: string }>("/api/media/board", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  generateSlowmo: (payload: {
    match_id?: string;
    video_path?: string;
    start_sec: number;
    duration_sec: number;
    speed?: number;
  }) =>
    apiFetch<{ filename: string; output_path: string; url: string }>("/api/media/slowmo", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  planHighlightReel: (
    matchId: string,
    opts?: { athlete_filter?: "both" | "A" | "B"; include_all?: boolean },
  ) => {
    const params = new URLSearchParams();
    if (opts?.athlete_filter) params.set("athlete_filter", opts.athlete_filter);
    if (opts?.include_all) params.set("include_all", "true");
    const qs = params.toString();
    return apiFetch<import("./types").HighlightReelPlanResponse>(
      `/api/media/highlight-reel/plan/${encodeURIComponent(matchId)}${qs ? `?${qs}` : ""}`,
    );
  },
  createHighlightReel: (payload: {
    match_id: string;
    video_path?: string;
    aspect_ratio: "9:16" | "16:9";
    athlete_filter: "both" | "A" | "B";
    smart_crop: boolean;
    keep_audio: boolean;
    show_overlays: boolean;
    show_watermark?: boolean;
    music_track?: import("./types").HighlightMusicTrack;
    include_all: boolean;
    force_remake?: boolean;
    clips?: Array<{
      event_id: string;
      start_sec: number;
      end_sec: number;
      actor: string;
      actor_name: string;
      call: string;
      detail: string;
      score_label: string;
      selected: boolean;
    }>;
  }) =>
    apiFetch<import("./types").HighlightReelJobResponse>("/api/media/highlight-reel", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getHighlightReelJob: (jobId: string) =>
    apiFetch<import("./types").HighlightReelJobResponse>(
      `/api/media/highlight-reel/jobs/${encodeURIComponent(jobId)}`,
    ),
  initAttachMatchVideo: (
    matchId: string,
    payload: { filename: string; content_type: string; size_bytes: number },
  ) =>
    apiFetch<UploadInitResponse>(`/api/matches/${encodeURIComponent(matchId)}/attach-video/init`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  attachMatchVideo: (matchId: string, payload: { gcs_object: string }) =>
    apiFetch<{
      match: ShowcaseMatch;
      video_source: "local" | "gcs" | "youtube" | "unavailable";
      youtube_url?: string;
    }>(`/api/matches/${encodeURIComponent(matchId)}/attach-video`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  attachMatchVideoFile: (matchId: string, file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return apiFetch<{
      match: ShowcaseMatch;
      video_source: "local" | "gcs" | "youtube" | "unavailable";
      youtube_url?: string;
    }>(`/api/matches/${encodeURIComponent(matchId)}/attach-video-file`, {
      method: "POST",
      body: fd,
    });
  },
  attachMatchVideoGooglePhotos: (
    matchId: string,
    payload: { access_token: string; base_url: string; filename?: string },
  ) =>
    apiFetch<{
      match: ShowcaseMatch;
      video_source: "local" | "gcs" | "youtube" | "unavailable";
      youtube_url?: string;
    }>(`/api/matches/${encodeURIComponent(matchId)}/attach-video/google-photos`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  attachMatchVideoGoogleDrive: (
    matchId: string,
    payload: { drive_url: string; access_token?: string },
  ) =>
    apiFetch<{
      match: ShowcaseMatch;
      video_source: "local" | "gcs" | "youtube" | "unavailable";
      youtube_url?: string;
    }>(`/api/matches/${encodeURIComponent(matchId)}/attach-video/google-drive`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getAthletes: () =>
    apiFetch<{ athletes: import("./types").AthleteProfile[] }>("/api/athletes"),
  getAthleteProfile: (slug: string) =>
    apiFetch<{ athlete: import("./types").AthleteProfile }>(
      `/api/athletes/${encodeURIComponent(slug)}`,
    ),
  trackFunnelEvent: (event: import("./types").FunnelEventName, matchId?: string) =>
    apiFetch<{ ok: boolean; event: string; totals: Record<string, number> }>(
      "/api/funnel/event",
      {
        method: "POST",
        body: JSON.stringify(matchId ? { event, match_id: matchId } : { event }),
      },
    ).catch(() => ({ ok: false, event, totals: {} })),
  getAdminFunnel: () =>
    apiFetch<import("./types").FunnelSummaryResponse>("/api/admin/funnel"),
};


