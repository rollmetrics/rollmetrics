import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../api";
import AthleteProfileView from "../views/AthleteProfileView";

describe("AthleteProfileView", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("renders longitudinal athlete stats, position distribution, roster switching, and match selection", async () => {
    vi.spyOn(api, "getAthletes").mockResolvedValue({
      athletes: [
        {
          slug: "caio-terra",
          name: "Caio Terra",
          belt_label: "Black Belt Adult Gi",
          avatar_url: "",
          match_count: 2,
          wins: 2,
          losses: 0,
          draws: 0,
          points_scored: 8,
          points_conceded: 2,
          advantages_scored: 2,
          advantages_conceded: 0,
          penalties_received: 0,
          submissions_won: 1,
          submissions_lost: 0,
          top_control_pct: 70,
          position_time_shares: [
            { state: "mount", label: "Mount", category: "dominant", duration_sec: 60, pct: 60 },
            { state: "standing", label: "Standing", category: "neutral", duration_sec: 40, pct: 40 },
          ],
          scoring_breakdown: [
            { label: "Mount", count: 1 },
            { label: "Submission", count: 1 },
          ],
          recent_matches: [
            {
              id: "match_1",
              title: "Caio Terra vs. Bruno Malfacine",
              opponent_name: "Bruno Malfacine",
              result: "W",
              ended_by_submission: false,
              points_for: 6,
              points_against: 2,
              advantages_for: 1,
              advantages_against: 0,
              belt_label: "Black Belt Adult Gi",
              ruleset: "ibjjf_v6",
              created_at: "2026-01-10T12:00:00Z",
            },
          ],
        },
        {
          slug: "bruno-malfacine",
          name: "Bruno Malfacine",
          belt_label: "Black Belt Adult Gi",
          avatar_url: "",
          match_count: 1,
          wins: 0,
          losses: 1,
          draws: 0,
          points_scored: 2,
          points_conceded: 6,
          advantages_scored: 0,
          advantages_conceded: 1,
          penalties_received: 1,
          submissions_won: 0,
          submissions_lost: 0,
          top_control_pct: 30,
          position_time_shares: [],
          scoring_breakdown: [],
          recent_matches: [],
        },
      ],
    });

    const onSelectMatch = vi.fn();
    const onBackHome = vi.fn();

    render(
      <AthleteProfileView
        onSelectMatch={onSelectMatch}
        onBackHome={onBackHome}
      />,
    );

    await waitFor(() => {
      expect(screen.getByTestId("athlete-detail-name")).toHaveTextContent("Caio Terra");
    });
    expect(screen.getByTestId("athlete-stat-record")).toHaveTextContent("2W 0L");
    expect(screen.getByTestId("athlete-stat-points")).toHaveTextContent("8 / 2");
    expect(screen.getByTestId("athlete-stat-top-control")).toHaveTextContent("70%");
    expect(screen.getByTestId("athlete-pos-chip-mount")).toHaveTextContent("Mount");

    fireEvent.click(screen.getByTestId("athlete-match-row-match_1"));
    expect(onSelectMatch).toHaveBeenCalledWith("match_1");

    fireEvent.click(screen.getByTestId("athlete-roster-item-bruno-malfacine"));
    expect(screen.getByTestId("athlete-detail-name")).toHaveTextContent("Bruno Malfacine");

    fireEvent.click(screen.getByTestId("athlete-profiles-back-btn"));
    expect(onBackHome).toHaveBeenCalled();
  });
});
