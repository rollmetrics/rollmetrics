export type BeltRank = "white" | "blue" | "purple" | "brown" | "black";
export type ModelProfile = "cloud" | "local";
export type RulesetId = "ibjjf_v6" | "adcc" | "sparring";

export interface AthleteAnchorPoint {
  x: number;
  y: number;
}

export interface PinnedDrill {
  title: string;
  url: string;
  note?: string;
}

export interface UploadJobRecord {
  job_id: string;
  filename: string;
  owner_email: string;
  status: string;
  ruleset: RulesetId;
  created_at: string;
  match_id?: string;
  detail?: string;
}

export interface IdLockSummary {
  id_lock_pct: number;
  evaluated_bouts: number;
  swap_count: number;
  matching_gi_bouts?: number;
}

export interface TeamRosterItem {
  match_id: string;
  title: string;
  owner_email: string;
  athlete_name: string;
  belt_label: string;
  ruleset: RulesetId;
  review_status: "needs_review" | "reviewed";
  pinned_drills: PinnedDrill[];
  created_at: string;
}

export interface RuleInfo {
  article: string;
  title: string;
  excerpt: string;
  rulebook_url: string;
  ibjjf_video_url?: string;
  ibjjf_video_title?: string;
}

export interface CtaInfo {
  title?: string;
  excerpt?: string;
  video_url?: string;
  start_sec?: number;
  source_kind?: string;
  doc_url?: string;
}

export interface StateTransition {
  event_id: string;
  timestamp_sec: number;
  actor: "A" | "B" | "both";
  actor_role: "top" | "bottom" | "neutral";
  from_state: string;
  to_state: string;
  transition_type: string;
  is_foul: boolean;
  detail: string;
  call: string;
  narrative: string;
}

export interface MatchTransitionGraph {
  match_id: string;
  nodes: string[];
  edges: StateTransition[];
  narrative_summary: string;
}

export interface PositionSegment {
  t_start: number;
  t_end: number;
  duration_sec: number;
  state: string;
  label: string;
  category: "neutral" | "guard" | "top" | "dominant" | "submission" | string;
  dominant_side: "A" | "B" | "neutral";
  confidence: number;
}

export interface PositionTimeShare {
  state: string;
  label: string;
  category: string;
  duration_sec: number;
  pct: number;
}

export interface PositionSummary {
  total_duration_sec: number;
  segment_count: number;
  dominant_position: string;
  dominant_position_label: string;
  top_control_pct_a: number;
  top_control_pct_b: number;
  time_by_position: PositionTimeShare[];
}

export interface ScoringBreakdown {
  scoring_mode: string;
  points_a: number;
  points_b: number;
  advantages_a: number;
  advantages_b: number;
  penalties_a: number;
  penalties_b: number;
  submission_detected: boolean;
  win_method: string;
  winner: string;
}

export interface ShowcaseEvent {
  id: string;
  video_sec: number;
  time_str: string;
  clock_str: string;
  actor: "A" | "B";
  call: string;
  detail: string;
  rule: string;
  rule_info?: RuleInfo;
  cta_info?: CtaInfo | null;
  transition?: StateTransition;
  cta_url: string;
  pts_a: number;
  adv_a: number;
  pen_a: number;
  pts_b: number;
  adv_b: number;
  pen_b: number;
  control_3s?: boolean;
  hold_sec?: number;
  is_finish?: boolean;
  coach_note?: string;
  edited_by?: string;
  identity_evidence?: string;
  identity_confidence?: "high" | "medium" | "low";
}

export interface ShowcaseAthlete {
  name: string;
  belt: BeltRank;
  gi: "white" | "blue" | "black";
  avatar_url?: string;
  crop_asset_key?: string;
  visual_markers?: string;
}

export interface CoachCtaLink {
  label: string;
  url: string;
  excerpt?: string;
  source_kind?: string;
}

export interface CoachAthleteAdvice {
  name: string;
  gi: "white" | "blue" | "black";
  cues: string[];
  cta_links: CoachCtaLink[];
}

export interface CoachSummary {
  overview: string;
  athlete_a: CoachAthleteAdvice;
  athlete_b: CoachAthleteAdvice;
}

export type MatchBucket = "my_matches" | "film_study";

export interface PersonalCoachingSummary {
  user_email: string;
  match_count: number;
  record: {
    wins: number;
    losses: number;
    draws: number;
    subs: number;
    decisions: number;
    label: string;
  };
  points_scored: number;
  points_allowed: number;
  recurring_positions: string[];
  summary_line: string;
  top_cta_priorities: Array<{
    title: string;
    cue: string;
    url: string;
    source_kind?: string;
    watched?: boolean;
  }>;
  watched_count?: number;
}

export interface FilmStudySummary {
  focus_athlete: string;
  match_count: number;
  record_label: string;
  combined_points_for: number;
  combined_points_against: number;
  summary_text: string;
  a_game_patterns: string[];
  coaching_takeaways: string[];
  cta_links: Array<{ title: string; url: string; excerpt?: string; source_kind?: string }>;
  match_ids: string[];
}

export interface AdminScoreboardModelRow {
  model_id: string;
  match_count: number;
  winner_accuracy: number;
  final_score_exact_match: number;
  mae_pts: number;
  mae_adv: number;
  mae_pen: number;
  score_event_f1: number;
  p50_ms: number;
  cost_usd: number;
}

export interface AdminOverviewResponse {
  environment: string;
  app_version: string;
  build_sha: string;
  scoreboard_eval: {
    benchmark_id: string;
    evaluated_at: string;
    total_matches: number;
    calibration: number;
    heldout: number;
    leakage_gate: string;
    splits: {
      calibration: AdminScoreboardModelRow[];
      heldout: AdminScoreboardModelRow[];
    };
  };
  knowledge_eval: {
    version: string;
    total_docs: number;
    ibjjf_docs: number;
    cta_docs: number;
    suites: {
      ibjjf_rules: string;
      match_timelines: string;
      cta_recall_at_3: string;
    };
  };
  users_and_usage: Array<{
    email: string;
    name?: string;
    role?: "admin" | "coach" | "member" | "demo";
    teams?: string[];
    academy_name?: string;
    my_matches: number;
    film_study: number;
    uploaded_videos: number;
    analyses_run: number;
    live_sessions: number;
    last_seen: string;
  }>;
  athletes?: Array<{
    email: string;
    name?: string;
    role?: "admin" | "coach" | "member" | "demo";
    teams?: string[];
    academy_name?: string;
    my_matches: number;
    film_study: number;
    uploaded_videos: number;
    analyses_run: number;
    live_sessions: number;
    last_seen: string;
  }>;
  teams?: Array<{
    id: string;
    name: string;
    member_count: number;
    default_coach?: string;
    default_curriculum: string;
    default_ruleset: string;
  }>;
  curricula?: Array<{
    id: string;
    name: string;
    visibility: string;
    doc_count: number;
    video_backed_count: number;
    text_only_count: number;
    status: string;
  }>;
  rulesets?: Array<{
    id: string;
    name: string;
    status: string;
    legality_cases: number;
    rule_docs: number;
    official_videos: number;
    notes: string;
  }>;
  engine_versions?: Array<{
    version: string;
    name: string;
    harness: string;
    heldout_winner: string;
    notes: string;
  }>;
  experiments?: Array<{
    id: string;
    title: string;
    delta: string;
    status: string;
  }>;
  dataset_details?: {
    benchmark_id: string;
    total_matches: number;
    calibration_matches: number;
    heldout_matches: number;
    cross_split_video_overlap: number;
    leakage_control: string;
    early_stoppage_audit: string;
    vicos_adapter: string;
  };
  upload_jobs?: UploadJobRecord[];
  id_lock_eval?: IdLockSummary;
  daily_cloud_spend_usd?: number;
  max_daily_cloud_usd?: number;
}

export interface ShowcaseMatch {
  id: string;
  pill: string;
  title: string;
  belt: BeltRank;
  belt_label: string;
  ruleset?: RulesetId;
  bucket?: MatchBucket;
  owner_email?: string;
  identity_needs_confirm?: boolean;
  review_status?: "needs_review" | "reviewed";
  pinned_drills?: PinnedDrill[];
  transition_graph?: MatchTransitionGraph;
  position_segments?: PositionSegment[];
  position_summary?: PositionSummary;
  scoring_breakdown?: ScoringBreakdown;
  scoring_mode?: string;
  athlete_a_anchor?: AthleteAnchorPoint;
  athlete_b_anchor?: AthleteAnchorPoint;
  trim_start_sec?: number;
  trim_end_sec?: number;
  regulation_sec: number;
  video_duration_sec: number;
  video_start_sec: number;
  video_end_sec: number;
  clock_anchors?: Array<[number, number]>;
  athlete_a: ShowcaseAthlete;
  athlete_b: ShowcaseAthlete;
  winner: "A" | "B" | "draw";
  win_label: string;
  video_url?: string;
  direct_video_url?: string;
  poster_url?: string;
  video_path?: string;
  highlight_reel?: HighlightReelJobResponse | null;
  coach_summary?: CoachSummary;
  events: ShowcaseEvent[];
}

export interface AuthConfig {
  environment: "local" | "cloud" | "test";
  google_client_id: string;
  allow_local_dev_bypass: boolean;
  allow_open_signup?: boolean;
  has_session?: boolean;
  auth_required: boolean;
  public_url: string;
  default_profile: ModelProfile;
  app_version?: string;
  build_sha?: string;
}

export interface AuthUser {
  email: string;
  name: string;
  picture: string;
  belt?: BeltRank;
  academy?: string;
  coach?: string;
  auth_mode: string;
  role?: "admin" | "coach" | "member" | "demo";
  teams?: string[];
  is_admin?: boolean;
  academy_id?: string;
  academy_name?: string;
}

export interface SystemStatusResponse {
  environment: string;
  active_profile: ModelProfile;
  ollama_base_url: string;
  gemini_key_configured: boolean;
  masked_gemini_key: string;
  models: {
    tracker_model: string;
    adjudicator_model: string;
    gemma_api_model: string;
    ollama_vision_model: string;
  };
  providers: {
    cloud_gemini_configured: boolean;
    ollama_reachable: boolean;
    ollama_models: string[];
    recommended_local_model: string;
  };
}

export interface ConnectionTestResult {
  ok: boolean;
  target: "local" | "cloud";
  status: string;
  model: string;
  ollama_models?: string[];
  latency_ms: number;
  detail: string;
}

export interface AcademyProfile {
  academy_id: string;
  academy_name: string;
  reference_count?: number;
}

export interface AcademyReference {
  id?: string;
  doc_id?: string;
  title: string;
  position?: string;
  notes?: string;
  text?: string;
  source_url?: string;
  url?: string;
  belt?: string;
  created_at?: string;
}

export interface UploadInitResponse {
  upload_id: string;
  upload_strategy: "gcs_resumable" | "gcs_signed_put" | "multipart";
  upload_url: string;
  method: "PUT" | "POST";
  headers: Record<string, string>;
  gcs_object: string;
  chunk_size_bytes?: number;
}

export interface IdentityDiscoveryPerson {
  label: "person_1" | "person_2" | "A" | "B";
  bbox_norm: [number, number, number, number];
  uniform_color: string;
  belt_color: string;
  green_yellow_band: boolean;
  distinctive_markers: string[];
  crop_asset_key: string;
  crop_url: string;
}

export interface IdentityDiscoveryPayload {
  keyframe_sec: number;
  video_duration_sec: number;
  candidate_timestamps: number[];
  keyframe_asset_key: string;
  raw_keyframe_asset_key: string;
  keyframe_url: string;
  raw_keyframe_url: string;
  detected_uniform: "gi" | "nogi";
  detected_belt: BeltRank;
  is_official_match: boolean;
  num_pairs_visible: number;
  multi_pair_detected: boolean;
  person_1: IdentityDiscoveryPerson;
  person_2: IdentityDiscoveryPerson;
}

export interface ShareLinkResponse {
  token: string;
  match_id: string;
  share_path: string;
  share_url: string;
}

export interface SharedMatchPayload {
  token: string;
  academy_name: string;
  match: ShowcaseMatch;
}

export interface LocalHardwareStatus {
  offline_ready: boolean;
  ollama_reachable: boolean;
  installed_models: string[];
  recommended_model: string;
  platform?: string;
  machine?: string;
  ram_gb?: number;
}

export interface LocalVideoFile {
  path: string;
  filename: string;
  size_mb: number;
  duration_sec?: number;
  analyzed?: boolean;
}

export interface LocalFolderScanResponse {
  folder_path: string;
  count: number;
  videos: LocalVideoFile[];
}

export interface LocalAcademyImportResponse {
  folder_path: string;
  academy_id: string;
  academy_name: string;
  imported_count: number;
}

export interface CurriculumEntry {
  doc_id: string;
  title: string;
  curriculum: string;
  position: string;
  timestamp_sec?: number | null;
  source_url: string;
  text_preview: string;
}

export interface CurriculaResponse {
  version: string;
  count: number;
  curricula: CurriculumEntry[];
}

export type HighlightAspectRatio = "9:16" | "16:9";
export type HighlightAthleteFilter = "both" | "A" | "B";
export type HighlightMusicTrack = "boom_bap" | "gritty_phonk" | "kinetic_drive" | "none";

export interface HighlightReelClip {
  event_id: string;
  start_sec: number;
  end_sec: number;
  duration_sec: number;
  actor: "A" | "B" | string;
  actor_name: string;
  call: string;
  detail: string;
  score_label: string;
  priority: number;
  selected: boolean;
}

export interface HighlightReelPlanResponse {
  match_id: string;
  athlete_a_name: string;
  athlete_b_name: string;
  clips: HighlightReelClip[];
  total_duration_sec: number;
  saved_reels?: HighlightReelJobResponse[];
  video_source?: "local" | "gcs" | "youtube" | "unavailable";
  youtube_url?: string;
}

export interface HighlightReelJobResponse {
  job_id: string;
  match_id: string;
  status: "queued" | "rendering" | "completed" | "failed";
  progress: number;
  stage: string;
  cached: boolean;
  filename: string;
  url: string;
  download_url: string;
  aspect_ratio: HighlightAspectRatio;
  clip_count: number;
  duration_sec: number;
  size_bytes?: number;
  soundtrack_source?: string;
  created_at?: number;
  error?: string;
}

export interface EncyclopediaStats {
  available: boolean;
  total_videos: number;
  total_matches: number;
  scoreboard_v1_overlap?: number;
  gcs_ingested_raw?: number;
  gcs_ingested_masked?: number;
  gcs_segmented?: number;
  ocr_labels?: number;
  annotated_matches?: number;
  matches_by_source?: Record<string, number>;
  matches_by_belt?: Record<string, number>;
  matches_by_uniform?: Record<string, number>;
  matches_by_footage_type?: Record<string, number>;
}

export interface EncyclopediaMatchRow {
  match_id: string;
  video_id: string;
  url: string;
  start_sec: number;
  end_sec: number;
  duration_sec: number;
  athlete_a: string;
  athlete_b: string;
  event_name: string;
  event_year: number | null;
  belt: string;
  uniform: string;
  source: string;
  footage_type: string;
  tier: number;
  gcs_raw_uri: string;
  gcs_masked_uri: string;
  gcs_segmented_uri: string;
  gcs_annotation_uri: string;
  active_bout_start_sec: number | null;
  active_bout_end_sec: number | null;
  crop_box_json: string;
  tags: string;
  notes: string;
  title_raw: string;
  has_ocr: boolean;
  ocr_winner: string;
  ocr_method: string;
  ocr_events: number;
  has_annotation: boolean;
  annotation_summary: string;
}

export interface AthleteProfileMatchRow {
  id: string;
  title: string;
  opponent_name: string;
  result: "W" | "L" | "D";
  ended_by_submission: boolean;
  points_for: number;
  points_against: number;
  advantages_for: number;
  advantages_against: number;
  belt_label: string;
  ruleset: string;
  created_at: string;
}

export interface AthleteScoringCount {
  label: string;
  count: number;
}

export interface AthleteProfile {
  slug: string;
  name: string;
  belt_label: string;
  avatar_url: string;
  match_count: number;
  wins: number;
  losses: number;
  draws: number;
  points_scored: number;
  points_conceded: number;
  advantages_scored: number;
  advantages_conceded: number;
  penalties_received: number;
  submissions_won: number;
  submissions_lost: number;
  top_control_pct: number;
  position_time_shares: PositionTimeShare[];
  scoring_breakdown: AthleteScoringCount[];
  recent_matches: AthleteProfileMatchRow[];
}

export interface LiveHudAthleteScore {
  points: number;
  advantages: number;
  penalties: number;
}

export interface LiveHudStabilization {
  actor?: string;
  kind?: string;
  held_sec?: number;
  target_sec?: number;
  awarded_points?: number;
}

export interface LiveHudTelemetry {
  latency_ms?: number;
  model_id?: string;
  frames_sent?: number;
  [key: string]: unknown;
}

export interface LiveHudScoreboard {
  current_position?: string;
  athlete_a?: LiveHudAthleteScore;
  athlete_b?: LiveHudAthleteScore;
  ended?: boolean;
  timeline?: Array<Record<string, unknown>>;
  active_stabilization?: LiveHudStabilization | null;
  stalling_watch_sec?: Record<string, number>;
}

export interface LiveHudState {
  type?: "hud" | "pong" | "error" | string;
  ruleset?: string;
  profile?: ModelProfile | string;
  model_id?: string;
  model_used?: string;
  latency_ms?: number;
  scoreboard?: LiveHudScoreboard;
  current_position?: string;
  active_stabilization?: LiveHudStabilization | null;
  stalling_watch_sec?: Record<string, number>;
  telemetry?: LiveHudTelemetry;
  cv_cascade_active?: boolean;
  position_label?: string;
  position_category?: string;
  position_segments?: PositionSegment[];
  position_summary?: PositionSummary;
  needs_review_count?: number;
  vision_throttled?: boolean;
  detail?: string;
}

export type FunnelEventName =
  | "demo_view"
  | "position_chip_click"
  | "upload_trim_used"
  | "reel_shared"
  | "athletes_view"
  | "match_uploaded";

export interface FunnelMetricRow {
  event: FunnelEventName | string;
  label: string;
  total: number;
  today: number;
}

export interface FunnelSummaryResponse {
  metrics: FunnelMetricRow[];
  rates: {
    demo_activation_pct: number;
    trim_adoption_pct: number;
    reel_share_rate_pct: number;
  };
  recent_days: string[];
  updated_at: string;
}

