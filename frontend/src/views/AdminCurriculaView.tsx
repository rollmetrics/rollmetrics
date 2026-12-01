import { useCallback, useEffect, useState } from "react";
import { api } from "../api";
import { EmbeddedReferenceVideo } from "../components/EmbeddedReferenceVideo";

export interface AdminCurriculumItem {
  doc_id: string;
  curriculum_id: string;
  curriculum_label: string;
  visibility: string;
  title: string;
  position: string;
  belt: string;
  timestamp_sec: number;
  source_url: string;
  text: string;
}

interface AdminCurriculaViewProps {
  onBack: () => void;
}

export function AdminCurriculaView({ onBack }: AdminCurriculaViewProps) {
  const [curriculumFilter, setCurriculumFilter] = useState<"all" | "cta" | "ibjjf-adult-gi">("all");
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [items, setItems] = useState<AdminCurriculumItem[]>([]);
  const [totalCta, setTotalCta] = useState<number>(0);
  const [totalIbjjf, setTotalIbjjf] = useState<number>(0);
  const [totalMatches, setTotalMatches] = useState<number>(0);
  const [selectedId, setSelectedId] = useState<string>("");
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string>("");

  const loadCurricula = useCallback(async (curr: "all" | "cta" | "ibjjf-adult-gi", q: string) => {
    setLoading(true);
    setError("");
    try {
      const res = await api.getAdminCurricula({ curriculum: curr, q: q.trim(), limit: 300 });
      setItems(res.items);
      setTotalCta(res.total_cta);
      setTotalIbjjf(res.total_ibjjf);
      setTotalMatches(res.count);
      setSelectedId((prev) =>
        res.items.some((it) => it.doc_id === prev) ? prev : res.items[0]?.doc_id || "",
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load admin curricula.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      void loadCurricula(curriculumFilter, searchQuery);
    }, 120);
    return () => window.clearTimeout(timer);
  }, [curriculumFilter, loadCurricula, searchQuery]);

  const active = items.find((it) => it.doc_id === selectedId) || items[0];

  return (
    <main className="admin-dashboard" data-testid="admin-curricula-view">
      <div className="admin-header">
        <div>
          <h1 className="admin-title">Curricula Explorer (Admin)</h1>
          <p className="admin-subtitle">
            Private Caio Terra Online video lessons ({totalCta}) and Open-Source Adult IBJJF Gi text lessons ({totalIbjjf}).
          </p>
        </div>
        <div style={{ display: "flex", gap: "0.45rem", flexWrap: "wrap", alignItems: "center" }}>
          <button
            type="button"
            className={`mini-btn ${curriculumFilter === "all" ? "active" : ""}`}
            data-testid="curricula-filter-all"
            onClick={() => setCurriculumFilter("all")}
          >
            All ({totalCta + totalIbjjf})
          </button>
          {totalCta > 0 && (
            <button
              type="button"
              className={`mini-btn ${curriculumFilter === "cta" ? "active" : ""}`}
              data-testid="curricula-filter-cta"
              onClick={() => setCurriculumFilter("cta")}
            >
              Caio Terra Online ({totalCta})
            </button>
          )}
          <button
            type="button"
            className={`mini-btn ${curriculumFilter === "ibjjf-adult-gi" ? "active" : ""}`}
            data-testid="curricula-filter-ibjjf"
            onClick={() => setCurriculumFilter("ibjjf-adult-gi")}
          >
            IBJJF Gi Text ({totalIbjjf})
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
      </div>

      <section className="admin-section" style={{ padding: "0.75rem 1rem" }}>
        <div style={{ display: "flex", gap: "0.75rem", alignItems: "center", flexWrap: "wrap" }}>
          <input
            type="search"
            className="input-clean"
            data-testid="curricula-search-input"
            aria-label="Search curricula"
            placeholder="Search position, technique, grip, or belt..."
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            style={{ flex: "1 1 260px" }}
          />
          <span
            style={{
              fontFamily: "var(--font-mono)",
              fontSize: "0.75rem",
              color: "var(--text-muted)",
            }}
          >
            Showing {items.length} of {totalMatches}
          </span>
        </div>
      </section>

      {error ? (
        <section className="admin-section" role="alert" data-testid="curricula-error">
          {error}
        </section>
      ) : loading && items.length === 0 ? (
        <section className="admin-section">Loading curricula library...</section>
      ) : (
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 300px), 1fr))",
            gap: "0.9rem",
            alignItems: "start",
          }}
        >
          <section
            className="admin-section"
            aria-label="Curriculum Lessons"
            style={{ maxHeight: "72dvh", overflowY: "auto", padding: "0.6rem" }}
          >
            {items.length === 0 ? (
              <div style={{ padding: "0.75rem", color: "var(--text-muted)" }}>
                No curriculum entries match your filter.
              </div>
            ) : (
              <div style={{ display: "flex", flexDirection: "column", gap: "0.35rem" }}>
                {items.map((it) => {
                  const isSelected = active?.doc_id === it.doc_id;
                  return (
                    <button
                      key={it.doc_id}
                      type="button"
                      data-testid={`curricula-item-${it.doc_id}`}
                      onClick={() => setSelectedId(it.doc_id)}
                      style={{
                        textAlign: "left",
                        padding: "0.6rem 0.7rem",
                        borderRadius: "6px",
                        border: isSelected
                          ? "1px solid rgba(248, 250, 252, 0.45)"
                          : "1px solid rgba(248, 250, 252, 0.08)",
                        background: isSelected ? "rgba(248, 250, 252, 0.08)" : "transparent",
                        color: "var(--text-primary)",
                        cursor: "pointer",
                      }}
                    >
                      <div
                        style={{
                          display: "flex",
                          justifyContent: "space-between",
                          gap: "0.5rem",
                          fontSize: "0.7rem",
                          color: "var(--text-muted)",
                          marginBottom: "0.2rem",
                        }}
                      >
                        <span>{it.curriculum_label}</span>
                        <span className="gameplan-pos-pill">{it.visibility}</span>
                      </div>
                      <div style={{ fontWeight: 600, fontSize: "0.86rem" }}>{it.title}</div>
                      <div style={{ fontSize: "0.74rem", color: "var(--text-muted)", marginTop: "0.15rem" }}>
                        {it.position} · {it.belt}
                      </div>
                    </button>
                  );
                })}
              </div>
            )}
          </section>

          <section className="admin-section" aria-label="Lesson Detail" data-testid="curricula-detail-pane">
            {active ? (
              <div style={{ display: "flex", flexDirection: "column", gap: "0.75rem" }}>
                <div style={{ display: "flex", justifyContent: "space-between", gap: "0.5rem", flexWrap: "wrap" }}>
                  <div>
                    <div style={{ fontSize: "0.74rem", color: "var(--text-muted)" }}>
                      {active.curriculum_label} · {active.position} · {active.belt}
                    </div>
                    <h2 style={{ margin: "0.2rem 0 0", fontSize: "1.05rem" }}>{active.title}</h2>
                  </div>
                  <span className="gameplan-pos-pill">{active.visibility}</span>
                </div>

                <EmbeddedReferenceVideo
                  url={active.source_url}
                  title={active.title}
                  startSec={active.timestamp_sec}
                  excerpt={active.text}
                />

                {active.curriculum_id === "cta" && active.text && (
                  <div
                    style={{
                      padding: "0.75rem",
                      borderRadius: "6px",
                      background: "rgba(248, 250, 252, 0.04)",
                      fontSize: "0.84rem",
                      lineHeight: 1.5,
                      whiteSpace: "pre-wrap",
                    }}
                  >
                    {active.text}
                  </div>
                )}
              </div>
            ) : (
              <div style={{ color: "var(--text-muted)" }}>Select a lesson to inspect its video or text notes.</div>
            )}
          </section>
        </div>
      )}
    </main>
  );
}
