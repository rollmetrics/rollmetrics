import { useCallback, useEffect, useState } from "react";
import { api } from "../api";
import type { EncyclopediaMatchRow, EncyclopediaStats } from "../types";

const VAULT_BURST_DEDUPE_MS = 250;
let cachedVaultStats: { data: EncyclopediaStats; ts: number } | null = null;
let inflightVaultStats: Promise<EncyclopediaStats> | null = null;
const cachedVaultMatches = new Map<string, { items: EncyclopediaMatchRow[]; ts: number }>();
const inflightVaultMatches = new Map<string, Promise<{ items: EncyclopediaMatchRow[]; count: number }>>();

function fetchDedupedVaultStats(force = false): Promise<EncyclopediaStats> {
  const now = Date.now();
  if (!force && cachedVaultStats && now - cachedVaultStats.ts < VAULT_BURST_DEDUPE_MS) {
    return Promise.resolve(cachedVaultStats.data);
  }
  if (!force && inflightVaultStats) {
    return inflightVaultStats;
  }
  const req = api
    .getAdminEncyclopediaStats()
    .then((res) => {
      if (res && typeof res.available === "boolean") {
        cachedVaultStats = { data: res, ts: Date.now() };
      }
      return res;
    })
    .finally(() => {
      inflightVaultStats = null;
    });
  inflightVaultStats = req;
  return req;
}

function fetchDedupedVaultMatches(
  params: Parameters<typeof api.getAdminEncyclopediaMatches>[0],
  force = false,
): Promise<{ items: EncyclopediaMatchRow[]; count: number }> {
  const key = JSON.stringify(params);
  const now = Date.now();
  const hit = cachedVaultMatches.get(key);
  if (!force && hit && now - hit.ts < VAULT_BURST_DEDUPE_MS) {
    return Promise.resolve({ items: hit.items, count: hit.items.length });
  }
  const existing = inflightVaultMatches.get(key);
  if (!force && existing) {
    return existing;
  }
  const req = api
    .getAdminEncyclopediaMatches(params)
    .then((res) => {
      if (res && Array.isArray(res.items)) {
        cachedVaultMatches.set(key, { items: res.items, ts: Date.now() });
      }
      return res;
    })
    .finally(() => {
      inflightVaultMatches.delete(key);
    });
  inflightVaultMatches.set(key, req);
  return req;
}

function fmtSec(val: number | null | undefined): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "-";
  const total = Math.max(0, Math.round(val));
  const m = Math.floor(total / 60);
  const s = total % 60;
  return `${m}:${String(s).padStart(2, "0")}`;
}

export function EncyclopediaVaultPanel() {
  const [stats, setStats] = useState<EncyclopediaStats | null>(() => cachedVaultStats?.data ?? null);
  const [items, setItems] = useState<EncyclopediaMatchRow[]>([]);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string>("");

  const [query, setQuery] = useState<string>("");
  const [source, setSource] = useState<string>("");
  const [belt, setBelt] = useState<string>("");
  const [uniform, setUniform] = useState<string>("");
  const [footageType, setFootageType] = useState<string>("");
  const [gcsOnly, setGcsOnly] = useState<boolean>(true);
  const [segmentedOnly, setSegmentedOnly] = useState<boolean>(false);
  const [annotatedOnly, setAnnotatedOnly] = useState<boolean>(false);

  const [editingId, setEditingId] = useState<string | null>(null);
  const [editBelt, setEditBelt] = useState<string>("unknown");
  const [editUniform, setEditUniform] = useState<string>("unknown");
  const [editTags, setEditTags] = useState<string>("");
  const [editNotes, setEditNotes] = useState<string>("");
  const [saving, setSaving] = useState<boolean>(false);

  const loadData = useCallback(
    async (force = false) => {
      setLoading(true);
      setError("");
      try {
        const [s, list] = await Promise.all([
          fetchDedupedVaultStats(force),
          fetchDedupedVaultMatches(
            {
              q: query.trim() || undefined,
              source: source || undefined,
              belt: belt || undefined,
              uniform: uniform || undefined,
              footage_type: footageType || undefined,
              gcs_only: gcsOnly,
              segmented_only: segmentedOnly,
              annotated_only: annotatedOnly,
              limit: 60,
            },
            force,
          ),
        ]);
        setStats(s);
        setItems(list.items || []);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to load encyclopedia vault.");
      } finally {
        setLoading(false);
      }
    },
    [query, source, belt, uniform, footageType, gcsOnly, segmentedOnly, annotatedOnly],
  );

  useEffect(() => {
    void loadData(false);
  }, [loadData]);

  const startEdit = (row: EncyclopediaMatchRow) => {
    setEditingId(row.match_id);
    setEditBelt(row.belt || "unknown");
    setEditUniform(row.uniform || "unknown");
    setEditTags(row.tags || "");
    setEditNotes(row.notes || "");
  };

  const saveEdit = async (matchId: string) => {
    setSaving(true);
    try {
      await api.patchAdminEncyclopediaMatch(matchId, {
        belt: editBelt,
        uniform: editUniform,
        tags: editTags,
        notes: editNotes,
      });
      setEditingId(null);
      await loadData(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save match metadata.");
    } finally {
      setSaving(false);
    }
  };

  return (
    <section className="admin-section" aria-label="IBJJF Match Encyclopedia Vault" data-testid="admin-encyclopedia-section">
      <div className="overview-library-head">
        <div>
          <h2>IBJJF Match Encyclopedia Vault (Admin Only)</h2>
          <p style={{ fontSize: "0.78rem", color: "var(--text-muted)", margin: "0.2rem 0 0" }}>
            Private GCS vault (<code>gs://rollmetrics-ibjjf-vault</code>) and FTS5 match catalog for evals, segmentation, and tagging.
          </p>
        </div>
        <div style={{ display: "flex", gap: "0.5rem", alignItems: "center" }}>
          <a
            href="/annotate"
            className="mini-btn"
            style={{ textDecoration: "none", background: "#2563EB", color: "#F8FAFC", borderColor: "#2563EB" }}
          >
            Open Annotation Studio
          </a>
          <button type="button" className="mini-btn" onClick={() => void loadData(true)} disabled={loading}>
            {loading ? "Refreshing..." : "Refresh Vault"}
          </button>
        </div>
      </div>

      {stats && stats.available && (
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(125px, 1fr))",
            gap: "0.55rem",
            margin: "0.75rem 0",
          }}
        >
          {[
            { label: "Cataloged Matches", val: stats.total_matches },
            { label: "GCS Raw Clips", val: stats.gcs_ingested_raw ?? 0 },
            { label: "Masked Clips", val: stats.gcs_ingested_masked ?? 0 },
            { label: "Time+Space Seg", val: stats.gcs_segmented ?? 0 },
            { label: "OCR Labels", val: stats.ocr_labels ?? 0 },
            { label: "4-Layer Annotated", val: stats.annotated_matches ?? 0 },
          ].map((kpi) => (
            <div
              key={kpi.label}
              style={{
                background: "rgba(255,255,255,0.03)",
                border: "1px solid var(--border-subtle)",
                borderRadius: "8px",
                padding: "0.55rem 0.7rem",
              }}
            >
              <div style={{ fontSize: "0.68rem", color: "var(--text-muted)" }}>{kpi.label}</div>
              <div style={{ fontFamily: "var(--font-mono)", fontSize: "1.1rem", fontWeight: 600 }}>
                {kpi.val}
              </div>
            </div>
          ))}
        </div>
      )}

      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          gap: "0.5rem",
          alignItems: "center",
          marginBottom: "0.75rem",
        }}
      >
        <input
          type="text"
          className="input-clean"
          placeholder="Search athletes, guard, technique, event, tags..."
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          style={{ flex: "1 1 220px", minWidth: "180px" }}
          data-testid="encyclopedia-search-input"
        />
        <select className="input-clean" value={source} onChange={(e) => setSource(e.target.value)} style={{ width: "auto" }}>
          <option value="">All Sources</option>
          <option value="IBJJF">IBJJF</option>
          <option value="FloGrappling">FloGrappling</option>
          <option value="YouTube_ColoredBelt">Colored Belt</option>
        </select>
        <select className="input-clean" value={belt} onChange={(e) => setBelt(e.target.value)} style={{ width: "auto" }}>
          <option value="">All Belts</option>
          <option value="white">White</option>
          <option value="blue">Blue</option>
          <option value="purple">Purple</option>
          <option value="brown">Brown</option>
          <option value="black">Black</option>
          <option value="unknown">Unknown</option>
        </select>
        <select className="input-clean" value={uniform} onChange={(e) => setUniform(e.target.value)} style={{ width: "auto" }}>
          <option value="">Gi + No-Gi</option>
          <option value="gi">Gi</option>
          <option value="nogi">No-Gi</option>
        </select>
        <select className="input-clean" value={footageType} onChange={(e) => setFootageType(e.target.value)} style={{ width: "auto" }}>
          <option value="">All Cameras</option>
          <option value="broadcast_scoreboard">Broadcast</option>
          <option value="matside_raw">Matside HD</option>
        </select>
        <label style={{ fontSize: "0.75rem", display: "flex", alignItems: "center", gap: "0.25rem" }}>
          <input type="checkbox" checked={gcsOnly} onChange={(e) => setGcsOnly(e.target.checked)} />
          GCS
        </label>
        <label style={{ fontSize: "0.75rem", display: "flex", alignItems: "center", gap: "0.25rem" }}>
          <input type="checkbox" checked={segmentedOnly} onChange={(e) => setSegmentedOnly(e.target.checked)} />
          Segmented
        </label>
        <label style={{ fontSize: "0.75rem", display: "flex", alignItems: "center", gap: "0.25rem" }}>
          <input type="checkbox" checked={annotatedOnly} onChange={(e) => setAnnotatedOnly(e.target.checked)} />
          4-Layer
        </label>
      </div>

      {error && (
        <div style={{ color: "#f87171", fontSize: "0.78rem", marginBottom: "0.5rem" }}>{error}</div>
      )}

      <div className="admin-table-wrap">
        <table className="admin-table" data-testid="admin-encyclopedia-table">
          <thead>
            <tr>
              <th style={{ width: "26%" }}>Match &amp; Event</th>
              <th style={{ width: "12%" }}>Division</th>
              <th style={{ width: "18%" }}>Pipeline Status</th>
              <th style={{ width: "16%" }}>Time &amp; Crop</th>
              <th style={{ width: "20%" }}>Tags &amp; Notes</th>
              <th style={{ width: "8%" }}>Edit</th>
            </tr>
          </thead>
          <tbody>
            {items.length === 0 ? (
              <tr>
                <td colSpan={6} style={{ color: "var(--text-muted)", textAlign: "center", padding: "1rem" }}>
                  {loading ? "Loading vault matches..." : "No matches found for current filters."}
                </td>
              </tr>
            ) : (
              items.map((row) => {
                const isEditing = editingId === row.match_id;
                return (
                  <tr key={row.match_id}>
                    <td>
                      <div style={{ fontWeight: 600 }}>
                        {row.athlete_a} vs {row.athlete_b}
                      </div>
                      <div style={{ fontSize: "0.7rem", color: "var(--text-muted)" }}>
                        {row.event_name} {row.event_year || ""} · {row.source} ·{" "}
                        <a href={row.url} target="_blank" rel="noreferrer" style={{ color: "#93c5fd" }}>
                          YouTube
                        </a>
                      </div>
                      {row.annotation_summary && (
                        <div style={{ fontSize: "0.68rem", color: "var(--text-muted)", marginTop: "0.15rem" }}>
                          {row.annotation_summary.slice(0, 110)}...
                        </div>
                      )}
                    </td>
                    <td>
                      {isEditing ? (
                        <div style={{ display: "flex", flexDirection: "column", gap: "0.25rem" }}>
                          <select className="input-clean" value={editBelt} onChange={(e) => setEditBelt(e.target.value)}>
                            <option value="white">white</option>
                            <option value="blue">blue</option>
                            <option value="purple">purple</option>
                            <option value="brown">brown</option>
                            <option value="black">black</option>
                            <option value="unknown">unknown</option>
                          </select>
                          <select className="input-clean" value={editUniform} onChange={(e) => setEditUniform(e.target.value)}>
                            <option value="gi">gi</option>
                            <option value="nogi">nogi</option>
                            <option value="unknown">unknown</option>
                          </select>
                        </div>
                      ) : (
                        <>
                          <span className="gameplan-pos-pill">{row.belt}</span>{" "}
                          <span className="gameplan-pos-pill">{row.uniform}</span>
                        </>
                      )}
                    </td>
                    <td>
                      <div style={{ display: "flex", flexWrap: "wrap", gap: "0.25rem" }}>
                        {row.gcs_raw_uri && <span className="gameplan-pos-pill">GCS</span>}
                        {row.gcs_masked_uri && <span className="gameplan-pos-pill">MASK</span>}
                        {row.gcs_segmented_uri && <span className="gameplan-pos-pill">SEG</span>}
                        {row.has_ocr && <span className="gameplan-pos-pill">OCR ({row.ocr_events})</span>}
                        {row.has_annotation && <span className="gameplan-pos-pill">4-LAYER</span>}
                      </div>
                    </td>
                    <td className="mono-cell" style={{ fontSize: "0.7rem" }}>
                      <div>
                        Bout:{" "}
                        {row.active_bout_start_sec !== null && row.active_bout_end_sec !== null
                          ? `${fmtSec(row.active_bout_start_sec)} -> ${fmtSec(row.active_bout_end_sec)}`
                          : `0:00 -> ${fmtSec(row.duration_sec)}`}
                      </div>
                      <div style={{ color: "var(--text-muted)" }}>
                        Crop: {row.crop_box_json ? "Mat ROI" : "Full frame"}
                      </div>
                    </td>
                    <td>
                      {isEditing ? (
                        <div style={{ display: "flex", flexDirection: "column", gap: "0.25rem" }}>
                          <input
                            className="input-clean"
                            placeholder="tags (comma separated)"
                            value={editTags}
                            onChange={(e) => setEditTags(e.target.value)}
                          />
                          <input
                            className="input-clean"
                            placeholder="admin notes"
                            value={editNotes}
                            onChange={(e) => setEditNotes(e.target.value)}
                          />
                        </div>
                      ) : (
                        <div style={{ fontSize: "0.72rem" }}>
                          {row.tags && <div>{row.tags}</div>}
                          {row.notes && <div style={{ color: "var(--text-muted)" }}>{row.notes}</div>}
                          {!row.tags && !row.notes && <span style={{ color: "var(--text-muted)" }}>-</span>}
                        </div>
                      )}
                    </td>
                    <td>
                      {isEditing ? (
                        <div style={{ display: "flex", gap: "0.25rem" }}>
                          <button type="button" className="mini-btn" disabled={saving} onClick={() => void saveEdit(row.match_id)}>
                            Save
                          </button>
                          <button type="button" className="mini-btn" onClick={() => setEditingId(null)}>
                            Cancel
                          </button>
                        </div>
                      ) : (
                        <button type="button" className="mini-btn" onClick={() => startEdit(row)}>
                          Edit
                        </button>
                      )}
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}
