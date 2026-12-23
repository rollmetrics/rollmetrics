import { useEffect, useState } from "react";
import { api, withAuthUrl } from "../api";
import type { AthleteProfile } from "../types";

interface AthleteProfileViewProps {
  initialSlug?: string;
  onSelectMatch: (matchId: string) => void;
  onBackHome: () => void;
}

export default function AthleteProfileView({
  initialSlug = "",
  onSelectMatch,
  onBackHome,
}: AthleteProfileViewProps) {
  const [athletes, setAthletes] = useState<AthleteProfile[]>([]);
  const [selectedSlug, setSelectedSlug] = useState<string>(initialSlug);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string>("");

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError("");
    api
      .getAthletes()
      .then((res) => {
        if (cancelled) return;
        const list = res.athletes || [];
        setAthletes(list);
        if (list.length > 0) {
          const matchInit =
            initialSlug && list.find((a) => a.slug === initialSlug);
          setSelectedSlug(matchInit ? matchInit.slug : list[0].slug);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setError((err as Error).message || "Could not load athlete profiles.");
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [initialSlug]);

  const active =
    athletes.find((a) => a.slug === selectedSlug) || athletes[0] || null;

  return (
    <div className="athlete-profiles-page" data-testid="athlete-profiles-view">
      <div className="athlete-profiles-header">
        <div>
          <h1 className="athlete-profiles-title">Athlete Profiles</h1>
          <p className="athlete-profiles-sub">
            Longitudinal match record, scoring breakdown, and BJJ position time across your library.
          </p>
        </div>
        <button
          type="button"
          className="mini-btn"
          data-testid="athlete-profiles-back-btn"
          onClick={onBackHome}
        >
          Back to Overview
        </button>
      </div>

      {loading && (
        <div className="athlete-profiles-empty" data-testid="athlete-profiles-loading">
          Loading athlete profiles...
        </div>
      )}

      {!loading && error && (
        <div className="athlete-profiles-empty" role="alert">
          {error}
        </div>
      )}

      {!loading && !error && athletes.length === 0 && (
        <div className="athlete-profiles-empty" data-testid="athlete-profiles-empty">
          No athlete profiles yet. Upload or analyze a match to build longitudinal stats.
        </div>
      )}

      {!loading && !error && active && (
        <div className="athlete-profiles-layout">
          <aside className="athlete-roster-list" aria-label="Athletes">
            {athletes.map((ath) => {
              const isSelected = ath.slug === active.slug;
              return (
                <button
                  key={ath.slug}
                  type="button"
                  data-testid={`athlete-roster-item-${ath.slug}`}
                  className={`athlete-roster-btn ${isSelected ? "active" : ""}`}
                  onClick={() => setSelectedSlug(ath.slug)}
                >
                  <span className="athlete-roster-name">{ath.name}</span>
                  <span className="athlete-roster-meta">
                    {ath.wins}-{ath.losses}
                    {ath.draws > 0 ? `-${ath.draws}` : ""} · {ath.match_count}{" "}
                    {ath.match_count === 1 ? "match" : "matches"}
                  </span>
                </button>
              );
            })}
          </aside>

          <section className="athlete-detail-card" data-testid="athlete-detail-card">
            <div className="athlete-detail-hero">
              <div className="athlete-detail-id">
                {active.avatar_url ? (
                  <img
                    src={withAuthUrl(active.avatar_url)}
                    alt={active.name}
                    className="athlete-detail-avatar"
                  />
                ) : (
                  <div className="athlete-detail-avatar athlete-detail-avatar-fallback" aria-hidden="true">
                    {active.name.slice(0, 2).toUpperCase()}
                  </div>
                )}
                <div>
                  <h2 className="athlete-detail-name" data-testid="athlete-detail-name">
                    {active.name}
                  </h2>
                  {active.belt_label && (
                    <div className="athlete-detail-belt">{active.belt_label}</div>
                  )}
                </div>
              </div>
            </div>

            <div className="athlete-stat-grid">
              <div className="athlete-stat-box" data-testid="athlete-stat-record">
                <span className="athlete-stat-label">Record</span>
                <strong className="athlete-stat-val">
                  {active.wins}W {active.losses}L{active.draws > 0 ? ` ${active.draws}D` : ""}
                </strong>
              </div>
              <div className="athlete-stat-box" data-testid="athlete-stat-points">
                <span className="athlete-stat-label">Points For / Against</span>
                <strong className="athlete-stat-val">
                  {active.points_scored} / {active.points_conceded}
                </strong>
              </div>
              <div className="athlete-stat-box" data-testid="athlete-stat-subs">
                <span className="athlete-stat-label">Submissions</span>
                <strong className="athlete-stat-val">{active.submissions_won}</strong>
              </div>
              <div className="athlete-stat-box" data-testid="athlete-stat-top-control">
                <span className="athlete-stat-label">Top Control</span>
                <strong className="athlete-stat-val">{Math.round(active.top_control_pct)}%</strong>
              </div>
            </div>

            {active.position_time_shares.length > 0 && (
              <div className="athlete-section" data-testid="athlete-position-section">
                <h3 className="athlete-section-title">BJJ Position Distribution</h3>
                <div className="athlete-pos-bar" aria-label="Aggregated position distribution">
                  {active.position_time_shares.map((share) => (
                    <span
                      key={share.state}
                      className={`scrubber-position-seg pos-cat-${share.category}`}
                      style={{ width: `${Math.max(2, share.pct)}%` }}
                      title={`${share.label}: ${Math.round(share.pct)}%`}
                    />
                  ))}
                </div>
                <div className="position-breakdown-strip">
                  {active.position_time_shares.slice(0, 6).map((share) => (
                    <span
                      key={share.state}
                      className={`position-breakdown-chip pos-cat-${share.category}`}
                      data-testid={`athlete-pos-chip-${share.state}`}
                    >
                      <span>{share.label}</span>
                      <span className="position-breakdown-pct">{Math.round(share.pct)}%</span>
                    </span>
                  ))}
                </div>
              </div>
            )}

            {active.scoring_breakdown.length > 0 && (
              <div className="athlete-section" data-testid="athlete-scoring-section">
                <h3 className="athlete-section-title">Scoring Breakdown</h3>
                <div className="position-breakdown-strip">
                  {active.scoring_breakdown.map((item) => (
                    <span key={item.label} className="position-breakdown-chip">
                      <span>{item.label}</span>
                      <span className="position-breakdown-pct">{item.count}</span>
                    </span>
                  ))}
                </div>
              </div>
            )}

            <div className="athlete-section">
              <h3 className="athlete-section-title">Matches ({active.recent_matches.length})</h3>
              <div className="athlete-match-list">
                {active.recent_matches.map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    className="athlete-match-row"
                    data-testid={`athlete-match-row-${m.id}`}
                    onClick={() => onSelectMatch(m.id)}
                  >
                    <span className={`athlete-result-badge res-${m.result.toLowerCase()}`}>
                      {m.result}
                    </span>
                    <span className="athlete-match-main">
                      <strong>vs. {m.opponent_name}</strong>
                      <span className="athlete-match-sub">
                        {m.title}
                        {m.ended_by_submission ? " · Submission" : ""}
                      </span>
                    </span>
                    <span className="athlete-match-score">
                      {m.points_for} - {m.points_against}
                    </span>
                  </button>
                ))}
              </div>
            </div>
          </section>
        </div>
      )}
    </div>
  );
}
