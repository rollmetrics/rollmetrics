import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { EmbeddedReferenceVideo } from "../components/EmbeddedReferenceVideo";

export interface CurriculumTranscriptLine {
  timestamp_sec: number;
  timestamp_label: string;
  speaker: string;
  text: string;
}

export interface CurriculumSegment {
  start_sec: number;
  end_sec: number;
  timestamp_label: string;
  title: string;
  coaching_cues: string[];
}

export interface AdminCurriculumItem {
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
  transcript?: CurriculumTranscriptLine[];
  segments?: CurriculumSegment[];
  micro_details?: string[];
  key_grips?: Array<{ hand: string; target: string; detail: string }>;
  common_mistakes?: string[];
  page_url?: string;
}

interface AdminCurriculaViewProps {
  onBack: () => void;
}

type CurriculumChoice = "cta" | "ibjjf-adult-gi";
type BeltFilter = "all" | "white" | "blue" | "purple" | "brown" | "black";
type RightPanelKey = "transcript" | "details" | "grips" | "mistakes" | "chapters" | "legality";

const BELT_ORDER: BeltFilter[] = ["all", "white", "blue", "purple", "brown", "black"];
const BELT_COLORS: Record<string, string> = {
  white: "#F8FAFC",
  blue: "#2563EB",
  purple: "#7C3AED",
  brown: "#854D0E",
  black: "#DC2626",
};

function formatDuration(sec?: number): string {
  const s = Math.max(0, Math.round(sec || 0));
  if (!s) return "";
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}:${String(rem).padStart(2, "0")}`;
}

interface AudioRig {
  ctx: AudioContext;
  element: HTMLVideoElement;
  source: MediaElementAudioSourceNode;
  monoGain: GainNode;
  stereoGain: GainNode;
  compressor: DynamicsCompressorNode;
}

export function AdminCurriculaView({ onBack }: AdminCurriculaViewProps) {
  const [selectedCurriculum, setSelectedCurriculum] = useState<CurriculumChoice>("cta");
  const [beltFilter, setBeltFilter] = useState<BeltFilter>("all");
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [items, setItems] = useState<AdminCurriculumItem[]>([]);
  const [totalCta, setTotalCta] = useState<number>(0);
  const [totalIbjjf, setTotalIbjjf] = useState<number>(0);
  const [selectedId, setSelectedId] = useState<string>("");
  const [detailById, setDetailById] = useState<Record<string, AdminCurriculumItem>>({});
  const [detailLoading, setDetailLoading] = useState<boolean>(false);
  const [expandedSections, setExpandedSections] = useState<Record<string, boolean>>({});
  const [expandedLessons, setExpandedLessons] = useState<Record<string, boolean>>({});
  const [leftSidebarOpen, setLeftSidebarOpen] = useState<boolean>(true);
  const [rightSidebarOpen, setRightSidebarOpen] = useState<boolean>(true);
  const [rightPanelsOpen, setRightPanelsOpen] = useState<Record<RightPanelKey, boolean>>({
    transcript: true,
    details: false,
    grips: false,
    mistakes: false,
    chapters: false,
    legality: true,
  });
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string>("");
  const [currentTime, setCurrentTime] = useState<number>(0);
  const [centerAudio, setCenterAudio] = useState<boolean>(true);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const audioRigRef = useRef<AudioRig | null>(null);
  const detailCacheRef = useRef<Record<string, AdminCurriculumItem>>({});

  const toggleRightPanel = useCallback((key: RightPanelKey) => {
    setRightPanelsOpen((prev) => ({ ...prev, [key]: !prev[key] }));
  }, []);

  const ensureAudioRig = useCallback((el: HTMLVideoElement | null, monoOn: boolean) => {
    if (!el || typeof window === "undefined") return;
    const AudioCtxCtor =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtxCtor) return;
    try {
      let rig = audioRigRef.current;
      if (rig && rig.element !== el) {
        try {
          rig.source.disconnect();
        } catch {
          // Ignore disconnect error on unmounted element
        }
        const nextSource = rig.ctx.createMediaElementSource(el);
        nextSource.connect(rig.monoGain);
        nextSource.connect(rig.stereoGain);
        rig = { ...rig, element: el, source: nextSource };
        audioRigRef.current = rig;
      }
      if (!rig) {
        const ctx = new AudioCtxCtor();
        const source = ctx.createMediaElementSource(el);
        const compressor = ctx.createDynamicsCompressor();
        compressor.threshold.value = -10;
        compressor.ratio.value = 4;

        // Mono center branch: sums L + R cleanly to mono then duplicates to both L & R
        const monoGain = ctx.createGain();
        monoGain.channelCount = 1;
        monoGain.channelCountMode = "explicit";
        monoGain.channelInterpretation = "speakers";
        monoGain.gain.value = monoOn ? 1.35 : 0;

        // Native stereo passthrough branch
        const stereoGain = ctx.createGain();
        stereoGain.gain.value = monoOn ? 0 : 1;

        source.connect(monoGain);
        monoGain.connect(compressor);
        source.connect(stereoGain);
        stereoGain.connect(compressor);
        compressor.connect(ctx.destination);

        rig = { ctx, element: el, source, monoGain, stereoGain, compressor };
        audioRigRef.current = rig;
      } else {
        rig.monoGain.gain.value = monoOn ? 1.35 : 0;
        rig.stereoGain.gain.value = monoOn ? 0 : 1;
      }
      if (rig.ctx.state === "suspended") {
        void rig.ctx.resume();
      }
    } catch {
      // Fallback gracefully to native video audio when Web Audio is unavailable
    }
  }, []);

  useEffect(() => {
    if (audioRigRef.current) {
      audioRigRef.current.monoGain.gain.value = centerAudio ? 1.35 : 0;
      audioRigRef.current.stereoGain.gain.value = centerAudio ? 0 : 1;
    }
  }, [centerAudio]);

  useEffect(() => {
    return () => {
      if (audioRigRef.current) {
        void audioRigRef.current.ctx.close().catch(() => {});
        audioRigRef.current = null;
      }
    };
  }, []);

  const loadCurricula = useCallback(async (curr: CurriculumChoice, q: string) => {
    setLoading(true);
    setError("");
    try {
      const res = await api.getAdminCurricula({ curriculum: curr, q: q.trim(), limit: 600 });
      setTotalCta(res.total_cta);
      setTotalIbjjf(res.total_ibjjf);
      if (curr === "cta" && res.total_cta === 0 && res.total_ibjjf > 0) {
        setSelectedCurriculum("ibjjf-adult-gi");
        return;
      }
      setItems(res.items);
      setSelectedId((prev) =>
        res.items.some((it) => it.doc_id === prev) ? prev : res.items[0]?.doc_id || "",
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load curricula.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      void loadCurricula(selectedCurriculum, searchQuery);
    }, 100);
    return () => window.clearTimeout(timer);
  }, [selectedCurriculum, loadCurricula, searchQuery]);

  const filteredItems = useMemo(() => {
    if (selectedCurriculum === "ibjjf-adult-gi" && beltFilter !== "all") {
      return items.filter((it) => (it.belt || "").toLowerCase() === beltFilter);
    }
    return items;
  }, [items, selectedCurriculum, beltFilter]);

  useEffect(() => {
    if (filteredItems.length === 0) return;
    if (!filteredItems.some((it) => it.doc_id === selectedId)) {
      setSelectedId(filteredItems[0].doc_id);
    }
  }, [filteredItems, selectedId]);

  const activeSummary = useMemo(
    () => filteredItems.find((it) => it.doc_id === selectedId) || filteredItems[0] || null,
    [filteredItems, selectedId],
  );

  // Fetch full lesson detail (transcript, segments, micro details, grips, mistakes) on demand
  useEffect(() => {
    if (!activeSummary) return;
    const id = activeSummary.doc_id;
    if (Array.isArray(activeSummary.transcript) && activeSummary.transcript.length > 0) {
      detailCacheRef.current[id] = activeSummary;
      setDetailById((prev) => ({ ...prev, [id]: activeSummary }));
      return;
    }
    if (detailCacheRef.current[id]) return;
    let cancelled = false;
    setDetailLoading(true);
    api
      .getAdminCurriculumDetail(id)
      .then((det) => {
        if (cancelled) return;
        detailCacheRef.current[id] = det;
        setDetailById((prev) => ({ ...prev, [id]: det }));
      })
      .catch(() => {
        // Summary fields remain usable even if detail fetch fails
      })
      .finally(() => {
        if (!cancelled) setDetailLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [activeSummary]);

  const active = activeSummary ? detailById[activeSummary.doc_id] || activeSummary : null;

  useEffect(() => {
    setCurrentTime(0);
  }, [active?.doc_id]);

  // Organize CTO into Sections -> Lessons -> Videos (in official curriculum order)
  const ctaTree = useMemo(() => {
    if (selectedCurriculum !== "cta") return [];
    const secMap = new Map<
      string,
      {
        slug: string;
        name: string;
        order: number;
        videoCount: number;
        lessons: Map<
          string,
          { id: string; title: string; order: number; videos: AdminCurriculumItem[] }
        >;
      }
    >();
    for (const it of filteredItems) {
      const sSlug = it.section_slug || it.position || "general";
      const sName = it.section_name || it.position || "General";
      const sOrder = it.section_order ?? 99;
      let sec = secMap.get(sSlug);
      if (!sec) {
        sec = { slug: sSlug, name: sName, order: sOrder, videoCount: 0, lessons: new Map() };
        secMap.set(sSlug, sec);
      }
      const lId = it.lesson_id || `${sSlug}.${it.lesson_title || sName}`;
      const lTitle = it.lesson_title || sName;
      const lOrder = it.lesson_order ?? 999;
      let les = sec.lessons.get(lId);
      if (!les) {
        les = { id: lId, title: lTitle, order: lOrder, videos: [] };
        sec.lessons.set(lId, les);
      }
      les.videos.push(it);
      sec.videoCount += 1;
    }
    return Array.from(secMap.values())
      .sort((a, b) => a.order - b.order || a.name.localeCompare(b.name))
      .map((s) => ({
        ...s,
        lessons: Array.from(s.lessons.values()).sort(
          (a, b) => a.order - b.order || a.title.localeCompare(b.title),
        ),
      }));
  }, [filteredItems, selectedCurriculum]);

  // Organize IBJJF Gi Open Source into Domains -> Techniques
  const ibjjfGroups = useMemo(() => {
    if (selectedCurriculum !== "ibjjf-adult-gi") return [];
    const map = new Map<string, { slug: string; name: string; items: AdminCurriculumItem[] }>();
    for (const it of filteredItems) {
      const slug = it.section_slug || it.position || "general";
      const name = it.section_name || it.position || "General";
      let grp = map.get(slug);
      if (!grp) {
        grp = { slug, name, items: [] };
        map.set(slug, grp);
      }
      grp.items.push(it);
    }
    return Array.from(map.values()).sort((a, b) => a.name.localeCompare(b.name));
  }, [filteredItems, selectedCurriculum]);

  // Auto-expand active section & lesson
  useEffect(() => {
    if (!active) return;
    const secKey = active.section_slug || active.position || "general";
    const lesKey = active.lesson_id || `${secKey}.${active.lesson_title || active.section_name || "general"}`;
    setExpandedSections((prev) => (prev[secKey] ? prev : { ...prev, [secKey]: true }));
    setExpandedLessons((prev) => (prev[lesKey] ? prev : { ...prev, [lesKey]: true }));
  }, [active]);

  const activeIdx = active ? filteredItems.findIndex((it) => it.doc_id === active.doc_id) : -1;
  const prevItem = activeIdx > 0 ? filteredItems[activeIdx - 1] : null;
  const nextItem =
    activeIdx >= 0 && activeIdx + 1 < filteredItems.length ? filteredItems[activeIdx + 1] : null;

  const seekVideoTo = useCallback(
    (sec: number) => {
      const el = videoRef.current;
      if (!el) return;
      ensureAudioRig(el, centerAudio);
      el.currentTime = Math.max(0, sec);
      setCurrentTime(Math.max(0, sec));
      void el.play().catch(() => {});
    },
    [centerAudio, ensureAudioRig],
  );

  const transcript = active?.transcript || [];
  const activeTranscriptIdx = useMemo(() => {
    if (transcript.length === 0) return -1;
    let found = -1;
    for (let i = 0; i < transcript.length; i += 1) {
      if (currentTime + 0.35 >= transcript[i].timestamp_sec) {
        found = i;
      } else {
        break;
      }
    }
    return found;
  }, [transcript, currentTime]);

  const isSearching = searchQuery.trim().length > 0;
  const isDirectVideo = Boolean(
    active?.source_url &&
      (active.source_url.startsWith("/api/academies/cta/videos/") ||
        active.source_url.toLowerCase().includes(".mp4")),
  );

  return (
    <main className="curricula-studio" data-testid="admin-curricula-view">
      {/* Compact Sticky Top Toolbar */}
      <header className="curricula-toolbar">
        <div className="curricula-toolbar-group">
          <button
            type="button"
            className={`mini-btn ${leftSidebarOpen ? "active" : ""}`}
            data-testid="toggle-left-sidebar-btn"
            aria-expanded={leftSidebarOpen}
            onClick={() => setLeftSidebarOpen((prev) => !prev)}
          >
            {leftSidebarOpen ? "Hide Curriculum" : "Show Curriculum"}
          </button>
          <select
            id="curricula-switcher"
            className="input-clean"
            data-testid="curricula-switcher"
            aria-label="Select curriculum"
            value={selectedCurriculum}
            onChange={(e) => {
              const next = e.target.value as CurriculumChoice;
              setSelectedCurriculum(next);
              setBeltFilter("all");
              setSearchQuery("");
              setSelectedId("");
            }}
            style={{ width: "auto", minWidth: "220px", padding: "0.32rem 0.6rem" }}
          >
            {(totalCta > 0 || selectedCurriculum === "cta") && (
              <option value="cta">
                Caio Terra Online{totalCta > 0 ? ` (${totalCta})` : ""}
              </option>
            )}
            <option value="ibjjf-adult-gi">
              IBJJF Gi Text (Open Source){totalIbjjf > 0 ? ` (${totalIbjjf})` : ""}
            </option>
          </select>
        </div>

        <div className="curricula-toolbar-group" style={{ flex: "1 1 220px", maxWidth: "460px" }}>
          <input
            type="search"
            className="input-clean"
            data-testid="curricula-search-input"
            aria-label="Search curricula"
            placeholder={
              selectedCurriculum === "cta"
                ? "Search section, lesson, video, or transcript..."
                : "Search IBJJF technique, position, or belt..."
            }
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            style={{ width: "100%", padding: "0.32rem 0.65rem" }}
          />
        </div>

        <div className="curricula-toolbar-group">
          <button
            type="button"
            className={`mini-btn ${rightSidebarOpen ? "active" : ""}`}
            data-testid="toggle-right-sidebar-btn"
            aria-expanded={rightSidebarOpen}
            onClick={() => setRightSidebarOpen((prev) => !prev)}
          >
            {rightSidebarOpen ? "Hide Study Notes" : "Show Study Notes"}
          </button>
          <button
            type="button"
            className="mini-btn"
            data-testid="curricula-back-btn"
            onClick={onBack}
          >
            &lt;- Back
          </button>
        </div>
      </header>

      {/* IBJJF Belt Filter Strip */}
      {selectedCurriculum === "ibjjf-adult-gi" && (
        <div className="curricula-belt-bar" role="group" aria-label="Filter by belt">
          {BELT_ORDER.map((b) => (
            <button
              key={b}
              type="button"
              data-testid={`curricula-belt-${b}`}
              className={`mini-btn ${beltFilter === b ? "active" : ""}`}
              onClick={() => setBeltFilter(b)}
              style={{
                borderLeft: b !== "all" ? `3px solid ${BELT_COLORS[b]}` : undefined,
              }}
            >
              {b === "all" ? "All Belts" : b.charAt(0).toUpperCase() + b.slice(1)}
            </button>
          ))}
          <span style={{ marginLeft: "auto", fontFamily: "var(--font-mono)", fontSize: "0.72rem", color: "var(--text-muted)" }}>
            {filteredItems.length} techniques
          </span>
        </div>
      )}

      {error ? (
        <section className="admin-section" role="alert" data-testid="curricula-error" style={{ margin: "1rem" }}>
          {error}
        </section>
      ) : loading && items.length === 0 ? (
        <section className="admin-section" style={{ margin: "1rem" }}>
          Loading curriculum...
        </section>
      ) : (
        <div className="curricula-workspace">
          {/* Pane 1: Collapsible Left Curriculum Sidebar */}
          {leftSidebarOpen && (
            <aside
              className="curricula-left-rail"
              aria-label="Curriculum Navigation"
              data-testid="curricula-tree"
            >
              {filteredItems.length === 0 ? (
                <div style={{ padding: "0.75rem", color: "var(--text-muted)", fontSize: "0.82rem" }}>
                  No curriculum entries match your filter.
                </div>
              ) : selectedCurriculum === "cta" ? (
                <div style={{ display: "flex", flexDirection: "column", gap: "0.35rem" }}>
                  {ctaTree.map((sec) => {
                    const secOpen = isSearching || Boolean(expandedSections[sec.slug]);
                    return (
                      <div
                        key={sec.slug}
                        style={{
                          border: "1px solid rgba(248, 250, 252, 0.08)",
                          borderRadius: "6px",
                          overflow: "hidden",
                        }}
                      >
                        <button
                          type="button"
                          data-testid={`cta-section-${sec.slug}`}
                          onClick={() =>
                            setExpandedSections((prev) => ({ ...prev, [sec.slug]: !secOpen }))
                          }
                          style={{
                            width: "100%",
                            display: "flex",
                            justifyContent: "space-between",
                            alignItems: "center",
                            gap: "0.45rem",
                            padding: "0.52rem 0.6rem",
                            background: "rgba(248, 250, 252, 0.04)",
                            border: "none",
                            color: "var(--text-primary)",
                            cursor: "pointer",
                            fontWeight: 600,
                            fontSize: "0.82rem",
                            textAlign: "left",
                          }}
                        >
                          <span>
                            {secOpen ? "▾ " : "▸ "}
                            {sec.name}
                          </span>
                          <span
                            style={{
                              fontFamily: "var(--font-mono)",
                              fontSize: "0.75rem",
                              color: "var(--text-muted)",
                              flexShrink: 0,
                            }}
                          >
                            {sec.lessons.length}L · {sec.videoCount}V
                          </span>
                        </button>

                        {secOpen && (
                          <div style={{ padding: "0.3rem 0.4rem 0.4rem", display: "flex", flexDirection: "column", gap: "0.3rem" }}>
                            {sec.lessons.map((les) => {
                              const lesOpen = isSearching || Boolean(expandedLessons[les.id]);
                              return (
                                <div key={les.id}>
                                  <button
                                    type="button"
                                    data-testid={`cta-lesson-${les.id}`}
                                    onClick={() =>
                                      setExpandedLessons((prev) => ({ ...prev, [les.id]: !lesOpen }))
                                    }
                                    style={{
                                      width: "100%",
                                      display: "flex",
                                      justifyContent: "space-between",
                                      gap: "0.35rem",
                                      padding: "0.32rem 0.4rem",
                                      background: "transparent",
                                      border: "none",
                                      color: "var(--text-muted)",
                                      cursor: "pointer",
                                      fontSize: "0.72rem",
                                      fontWeight: 600,
                                      letterSpacing: "0.02em",
                                      textAlign: "left",
                                    }}
                                  >
                                    <span>
                                      {lesOpen ? "▾ " : "▸ "}
                                      {les.title}
                                    </span>
                                    <span style={{ fontFamily: "var(--font-mono)", flexShrink: 0 }}>
                                      {les.videos.length}
                                    </span>
                                  </button>
                                  {lesOpen && (
                                    <div style={{ display: "flex", flexDirection: "column", gap: "0.18rem", paddingLeft: "0.55rem" }}>
                                      {les.videos.map((v) => {
                                        const isSelected = active?.doc_id === v.doc_id;
                                        const dur = formatDuration(v.duration_sec);
                                        return (
                                          <button
                                            key={v.doc_id}
                                            type="button"
                                            data-testid={`curricula-item-${v.doc_id}`}
                                            onClick={() => setSelectedId(v.doc_id)}
                                            style={{
                                              display: "flex",
                                              justifyContent: "space-between",
                                              alignItems: "center",
                                              gap: "0.4rem",
                                              textAlign: "left",
                                              padding: "0.4rem 0.5rem",
                                              borderRadius: "5px",
                                              border: isSelected
                                                ? "1px solid rgba(248, 250, 252, 0.45)"
                                                : "1px solid transparent",
                                              background: isSelected
                                                ? "rgba(248, 250, 252, 0.1)"
                                                : "transparent",
                                              color: "var(--text-primary)",
                                              cursor: "pointer",
                                              fontSize: "0.78rem",
                                            }}
                                          >
                                            <span style={{ lineHeight: 1.3 }}>{v.title}</span>
                                            {dur && (
                                              <span
                                                style={{
                                                  fontFamily: "var(--font-mono)",
                                                  fontSize: "0.75rem",
                                                  color: "var(--text-muted)",
                                                  flexShrink: 0,
                                                }}
                                              >
                                                {dur}
                                              </span>
                                            )}
                                          </button>
                                        );
                                      })}
                                    </div>
                                  )}
                                </div>
                              );
                            })}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              ) : (
                <div style={{ display: "flex", flexDirection: "column", gap: "0.35rem" }}>
                  {ibjjfGroups.map((grp) => {
                    const grpOpen = isSearching || beltFilter !== "all" || Boolean(expandedSections[grp.slug]);
                    return (
                      <div
                        key={grp.slug}
                        style={{
                          border: "1px solid rgba(248, 250, 252, 0.08)",
                          borderRadius: "6px",
                          overflow: "hidden",
                        }}
                      >
                        <button
                          type="button"
                          data-testid={`ibjjf-domain-${grp.slug}`}
                          onClick={() =>
                            setExpandedSections((prev) => ({ ...prev, [grp.slug]: !grpOpen }))
                          }
                          style={{
                            width: "100%",
                            display: "flex",
                            justifyContent: "space-between",
                            alignItems: "center",
                            padding: "0.5rem 0.6rem",
                            background: "rgba(248, 250, 252, 0.04)",
                            border: "none",
                            color: "var(--text-primary)",
                            cursor: "pointer",
                            fontWeight: 600,
                            fontSize: "0.8rem",
                            textAlign: "left",
                          }}
                        >
                          <span>
                            {grpOpen ? "▾ " : "▸ "}
                            {grp.name}
                          </span>
                          <span style={{ fontFamily: "var(--font-mono)", fontSize: "0.75rem", color: "var(--text-muted)" }}>
                            {grp.items.length}
                          </span>
                        </button>
                        {grpOpen && (
                          <div style={{ padding: "0.28rem 0.4rem", display: "flex", flexDirection: "column", gap: "0.18rem" }}>
                            {grp.items.map((it) => {
                              const isSelected = active?.doc_id === it.doc_id;
                              const beltCol = BELT_COLORS[(it.belt || "").toLowerCase()];
                              return (
                                <button
                                  key={it.doc_id}
                                  type="button"
                                  data-testid={`curricula-item-${it.doc_id}`}
                                  onClick={() => setSelectedId(it.doc_id)}
                                  style={{
                                    display: "flex",
                                    justifyContent: "space-between",
                                    alignItems: "center",
                                    gap: "0.4rem",
                                    textAlign: "left",
                                    padding: "0.42rem 0.5rem",
                                    borderRadius: "5px",
                                    border: isSelected
                                      ? "1px solid rgba(248, 250, 252, 0.45)"
                                      : "1px solid transparent",
                                    borderLeft: beltCol ? `3px solid ${beltCol}` : undefined,
                                    background: isSelected ? "rgba(248, 250, 252, 0.1)" : "transparent",
                                    color: "var(--text-primary)",
                                    cursor: "pointer",
                                    fontSize: "0.78rem",
                                  }}
                                >
                                  <span style={{ lineHeight: 1.3 }}>{it.title}</span>
                                  <span
                                    style={{
                                      fontFamily: "var(--font-mono)",
                                      fontSize: "0.75rem",
                                      color: "var(--text-muted)",
                                      flexShrink: 0,
                                      textTransform: "capitalize",
                                    }}
                                  >
                                    {it.belt}
                                    {it.points ? ` · +${it.points}` : ""}
                                  </span>
                                </button>
                              );
                            })}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}
            </aside>
          )}

          {/* Pane 2: Center Stage (Video + Core Lesson Description) */}
          <section
            className="curricula-center-stage"
            aria-label="Lesson Stage"
            data-testid="curricula-detail-pane"
          >
            {active ? (
              <>
                <div style={{ display: "flex", justifyContent: "space-between", gap: "0.65rem", flexWrap: "wrap", alignItems: "flex-start" }}>
                  <div>
                    <div style={{ fontSize: "0.74rem", color: "var(--text-muted)" }}>
                      {active.section_name || active.position}
                      {active.lesson_title ? ` / ${active.lesson_title}` : ""}
                      {active.duration_sec ? ` · ${formatDuration(active.duration_sec)}` : ""}
                    </div>
                    <h1 style={{ margin: "0.2rem 0 0", fontSize: "1.18rem", lineHeight: 1.25 }}>
                      {active.title}
                    </h1>
                  </div>
                  <div style={{ display: "flex", gap: "0.35rem", flexWrap: "wrap", alignItems: "center" }}>
                    {isDirectVideo && (
                      <button
                        type="button"
                        className={`mini-btn ${centerAudio ? "active" : ""}`}
                        data-testid="curricula-center-audio-btn"
                        title="Mix audio to mono and send evenly to both left and right ears"
                        onClick={() => setCenterAudio((prev) => !prev)}
                      >
                        Center Audio: {centerAudio ? "ON" : "OFF"}
                      </button>
                    )}
                    <button
                      type="button"
                      className="mini-btn"
                      data-testid="curricula-prev-btn"
                      disabled={!prevItem}
                      onClick={() => prevItem && setSelectedId(prevItem.doc_id)}
                    >
                      &lt;- Prev
                    </button>
                    <button
                      type="button"
                      className="mini-btn"
                      data-testid="curricula-next-btn"
                      disabled={!nextItem}
                      onClick={() => nextItem && setSelectedId(nextItem.doc_id)}
                    >
                      Next -&gt;
                    </button>
                  </div>
                </div>

                {/* Video Player */}
                {isDirectVideo ? (
                  <div style={{ borderRadius: "8px", overflow: "hidden", background: "#000", flexShrink: 0 }}>
                    <video
                      ref={videoRef}
                      data-testid="curricula-video-player"
                      src={active.source_url}
                      controls
                      playsInline
                      preload="metadata"
                      crossOrigin="anonymous"
                      onPlay={(e) => ensureAudioRig(e.currentTarget, centerAudio)}
                      onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
                      style={{ width: "100%", maxHeight: "540px", display: "block", background: "#000" }}
                    />
                  </div>
                ) : active.source_url && !active.source_url.startsWith("local://") ? (
                  <EmbeddedReferenceVideo
                    url={active.source_url}
                    title={active.title}
                    startSec={active.timestamp_sec}
                    excerpt={active.description || active.text}
                  />
                ) : null}

                {/* Lesson Description */}
                {(active.description || active.text) && (
                  <div
                    data-testid="curricula-description"
                    style={{
                      padding: "0.85rem 0.95rem",
                      borderRadius: "8px",
                      background: "rgba(248, 250, 252, 0.035)",
                      border: "1px solid rgba(248, 250, 252, 0.08)",
                    }}
                  >
                    <div
                      style={{
                        fontSize: "0.7rem",
                        textTransform: "uppercase",
                        letterSpacing: "0.06em",
                        color: "var(--text-muted)",
                        marginBottom: "0.4rem",
                      }}
                    >
                      Description
                    </div>
                    <p style={{ margin: 0, fontSize: "0.88rem", lineHeight: 1.58, whiteSpace: "pre-wrap" }}>
                      {active.description || active.text}
                    </p>
                    {active.curriculum_id === "ibjjf-adult-gi" &&
                      active.text &&
                      active.description &&
                      active.text !== active.description && (
                        <p
                          style={{
                            margin: "0.65rem 0 0",
                            fontSize: "0.84rem",
                            lineHeight: 1.58,
                            color: "var(--text-muted)",
                            whiteSpace: "pre-wrap",
                          }}
                        >
                          {active.text}
                        </p>
                      )}
                  </div>
                )}
              </>
            ) : (
              <div style={{ color: "var(--text-muted)" }}>
                Select a lesson to inspect its video, description, and study notes.
              </div>
            )}
          </section>

          {/* Pane 3: Collapsible Right Study Content Sidebar */}
          {rightSidebarOpen && active && (
            <aside
              className="curricula-right-rail"
              aria-label="Lesson Study Content"
              data-testid="curricula-right-rail"
            >
              {/* 1. Timestamped Transcript (CTO) */}
              {selectedCurriculum === "cta" && (
                <div className="curricula-accordion" data-testid="curricula-transcript-panel">
                  <button
                    type="button"
                    className="curricula-accordion-head"
                    data-testid="accordion-toggle-transcript"
                    aria-expanded={rightPanelsOpen.transcript}
                    onClick={() => toggleRightPanel("transcript")}
                  >
                    <span>
                      {rightPanelsOpen.transcript ? "▾ " : "▸ "}
                      Timestamped Transcript
                    </span>
                    <span style={{ fontFamily: "var(--font-mono)", fontSize: "0.75rem", color: "var(--text-muted)" }}>
                      {detailLoading && transcript.length === 0 ? "..." : transcript.length}
                    </span>
                  </button>
                  {rightPanelsOpen.transcript && (
                    <div className="curricula-accordion-body">
                      {transcript.length === 0 ? (
                        <div style={{ fontSize: "0.8rem", color: "var(--text-muted)" }}>
                          {detailLoading
                            ? "Loading transcript..."
                            : "No timestamped transcript available for this video."}
                        </div>
                      ) : (
                        <div style={{ display: "flex", flexDirection: "column", gap: "0.28rem" }}>
                          {transcript.map((line, idx) => {
                            const isCurrent = idx === activeTranscriptIdx;
                            return (
                              <button
                                key={`${line.timestamp_label}-${idx}`}
                                type="button"
                                data-testid={`transcript-line-${idx}`}
                                onClick={() => seekVideoTo(line.timestamp_sec)}
                                style={{
                                  display: "grid",
                                  gridTemplateColumns: "50px 1fr",
                                  gap: "0.5rem",
                                  textAlign: "left",
                                  padding: "0.42rem 0.5rem",
                                  borderRadius: "5px",
                                  border: isCurrent
                                    ? "1px solid rgba(248, 250, 252, 0.4)"
                                    : "1px solid transparent",
                                  background: isCurrent
                                    ? "rgba(248, 250, 252, 0.1)"
                                    : "transparent",
                                  color: "var(--text-primary)",
                                  cursor: "pointer",
                                  alignItems: "start",
                                }}
                              >
                                <span
                                  style={{
                                    fontFamily: "var(--font-mono)",
                                    fontSize: "0.72rem",
                                    color: isCurrent ? "#F8FAFC" : "var(--text-muted)",
                                    paddingTop: "0.1rem",
                                  }}
                                >
                                  {line.timestamp_label}
                                </span>
                                <span style={{ fontSize: "0.82rem", lineHeight: 1.48 }}>{line.text}</span>
                              </button>
                            );
                          })}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              )}

              {/* 2. Chapters / Segments (CTO) */}
              {active.segments && active.segments.length > 0 && (
                <div className="curricula-accordion">
                  <button
                    type="button"
                    className="curricula-accordion-head"
                    data-testid="accordion-toggle-chapters"
                    aria-expanded={rightPanelsOpen.chapters}
                    onClick={() => toggleRightPanel("chapters")}
                  >
                    <span>
                      {rightPanelsOpen.chapters ? "▾ " : "▸ "}
                      Chapters
                    </span>
                    <span style={{ fontFamily: "var(--font-mono)", fontSize: "0.75rem", color: "var(--text-muted)" }}>
                      {active.segments.length}
                    </span>
                  </button>
                  {rightPanelsOpen.chapters && (
                    <div className="curricula-accordion-body" style={{ display: "flex", flexDirection: "column", gap: "0.35rem" }}>
                      {active.segments.map((seg, i) => (
                        <button
                          key={i}
                          type="button"
                          className="mini-btn"
                          data-testid={`curricula-segment-${i}`}
                          onClick={() => seekVideoTo(seg.start_sec)}
                          style={{ textAlign: "left", padding: "0.45rem 0.55rem", fontSize: "0.76rem", lineHeight: 1.4 }}
                        >
                          <div style={{ fontFamily: "var(--font-mono)", fontSize: "0.75rem", color: "var(--text-muted)" }}>
                            {seg.timestamp_label}
                          </div>
                          <div style={{ fontWeight: 600 }}>{seg.title}</div>
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              )}

              {/* 3. Key Details (Caio Micro-Details) */}
              {active.micro_details && active.micro_details.length > 0 && (
                <div className="curricula-accordion">
                  <button
                    type="button"
                    className="curricula-accordion-head"
                    data-testid="accordion-toggle-details"
                    aria-expanded={rightPanelsOpen.details}
                    onClick={() => toggleRightPanel("details")}
                  >
                    <span>
                      {rightPanelsOpen.details ? "▾ " : "▸ "}
                      Key Details
                    </span>
                    <span style={{ fontFamily: "var(--font-mono)", fontSize: "0.75rem", color: "var(--text-muted)" }}>
                      {active.micro_details.length}
                    </span>
                  </button>
                  {rightPanelsOpen.details && (
                    <div className="curricula-accordion-body">
                      <ul style={{ margin: 0, paddingLeft: "1.1rem", fontSize: "0.82rem", lineHeight: 1.48 }}>
                        {active.micro_details.map((d, i) => (
                          <li key={i} style={{ marginBottom: "0.35rem" }}>
                            {d}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}
                </div>
              )}

              {/* 4. Key Grips */}
              {active.key_grips && active.key_grips.length > 0 && (
                <div className="curricula-accordion">
                  <button
                    type="button"
                    className="curricula-accordion-head"
                    data-testid="accordion-toggle-grips"
                    aria-expanded={rightPanelsOpen.grips}
                    onClick={() => toggleRightPanel("grips")}
                  >
                    <span>
                      {rightPanelsOpen.grips ? "▾ " : "▸ "}
                      Key Grips
                    </span>
                    <span style={{ fontFamily: "var(--font-mono)", fontSize: "0.75rem", color: "var(--text-muted)" }}>
                      {active.key_grips.length}
                    </span>
                  </button>
                  {rightPanelsOpen.grips && (
                    <div className="curricula-accordion-body">
                      <ul style={{ margin: 0, paddingLeft: "1.1rem", fontSize: "0.82rem", lineHeight: 1.48 }}>
                        {active.key_grips.map((g, i) => (
                          <li key={i} style={{ marginBottom: "0.35rem" }}>
                            <strong>{g.hand.replace(/_/g, " ")}</strong> ({g.target.replace(/_/g, " ")}): {g.detail}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}
                </div>
              )}

              {/* 5. Common Mistakes */}
              {active.common_mistakes && active.common_mistakes.length > 0 && (
                <div className="curricula-accordion">
                  <button
                    type="button"
                    className="curricula-accordion-head"
                    data-testid="accordion-toggle-mistakes"
                    aria-expanded={rightPanelsOpen.mistakes}
                    onClick={() => toggleRightPanel("mistakes")}
                  >
                    <span>
                      {rightPanelsOpen.mistakes ? "▾ " : "▸ "}
                      Common Mistakes
                    </span>
                    <span style={{ fontFamily: "var(--font-mono)", fontSize: "0.75rem", color: "var(--text-muted)" }}>
                      {active.common_mistakes.length}
                    </span>
                  </button>
                  {rightPanelsOpen.mistakes && (
                    <div className="curricula-accordion-body">
                      <ul style={{ margin: 0, paddingLeft: "1.1rem", fontSize: "0.82rem", lineHeight: 1.48 }}>
                        {active.common_mistakes.map((m, i) => (
                          <li key={i} style={{ marginBottom: "0.35rem" }}>
                            {m}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}
                </div>
              )}

              {/* 6. IBJJF Belt Legality Matrix & Scoring (IBJJF mode) */}
              {active.curriculum_id === "ibjjf-adult-gi" && (
                <div className="curricula-accordion" data-testid="ibjjf-legality-strip">
                  <button
                    type="button"
                    className="curricula-accordion-head"
                    data-testid="accordion-toggle-legality"
                    aria-expanded={rightPanelsOpen.legality}
                    onClick={() => toggleRightPanel("legality")}
                  >
                    <span>
                      {rightPanelsOpen.legality ? "▾ " : "▸ "}
                      IBJJF v6.1 Legality &amp; Points
                    </span>
                    <span style={{ fontFamily: "var(--font-mono)", fontSize: "0.75rem", color: "var(--text-muted)" }}>
                      {active.points ? `+${active.points} PTS` : active.belt}
                    </span>
                  </button>
                  {rightPanelsOpen.legality && (
                    <div className="curricula-accordion-body" style={{ display: "flex", flexDirection: "column", gap: "0.45rem" }}>
                      {active.points ? (
                        <div style={{ fontSize: "0.8rem", fontWeight: 600 }}>
                          Scoring Value: +{active.points} PTS
                        </div>
                      ) : null}
                      {active.legality_v61 && Object.keys(active.legality_v61).length > 0 ? (
                        <div style={{ display: "flex", flexDirection: "column", gap: "0.3rem" }}>
                          {(["white", "blue", "purple", "brown", "black"] as const).map((b) => {
                            const st = active.legality_v61?.[b];
                            if (!st) return null;
                            const legal = st.toLowerCase() === "legal";
                            return (
                              <div
                                key={b}
                                style={{
                                  display: "flex",
                                  justifyContent: "space-between",
                                  alignItems: "center",
                                  fontSize: "0.78rem",
                                  padding: "0.32rem 0.5rem",
                                  borderRadius: "5px",
                                  borderLeft: `3px solid ${BELT_COLORS[b]}`,
                                  background: legal ? "rgba(34, 197, 94, 0.08)" : "rgba(239, 68, 68, 0.1)",
                                }}
                              >
                                <span style={{ textTransform: "capitalize" }}>{b} Belt</span>
                                <span style={{ fontFamily: "var(--font-mono)", fontSize: "0.72rem" }}>{st}</span>
                              </div>
                            );
                          })}
                        </div>
                      ) : (
                        <div style={{ fontSize: "0.8rem", color: "var(--text-muted)" }}>
                          Minimum belt: {active.belt}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              )}
            </aside>
          )}
        </div>
      )}
    </main>
  );
}
