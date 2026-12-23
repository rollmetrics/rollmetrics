import { describe, expect, it } from "vitest";
import type { LiveHudState, PositionSegment, PositionSummary } from "../types";

describe("LiveHudState CV cascade telemetry types", () => {
  it("accepts standard /ws/live HUD payloads without CV cascade fields", () => {
    const hud: LiveHudState = {
      type: "hud",
      latency_ms: 240,
      model_id: "gemma4:e2b-it-q4_K_M",
      active_stabilization: { kind: "mount", held_sec: 1.8, target_sec: 3.0 },
      scoreboard: {
        current_position: "Mount",
        athlete_a: { points: 4, advantages: 0, penalties: 0 },
        athlete_b: { points: 0, advantages: 0, penalties: 0 },
        ended: false,
        timeline: [],
      },
    };

    expect(hud.model_id).toBe("gemma4:e2b-it-q4_K_M");
    expect(hud.scoreboard?.current_position).toBe("Mount");
    expect(hud.cv_cascade_active).toBeUndefined();
  });

  it("accepts optional CV cascade telemetry and finalized position summary fields", () => {
    const segments: PositionSegment[] = [
      {
        t_start: 0,
        t_end: 12,
        duration_sec: 12,
        state: "closed_guard",
        label: "Closed Guard",
        category: "guard",
        dominant_side: "neutral",
        confidence: 0.92,
      },
    ];
    const summary: PositionSummary = {
      total_duration_sec: 12,
      segment_count: 1,
      dominant_position: "closed_guard",
      dominant_position_label: "Closed Guard",
      top_control_pct_a: 0,
      top_control_pct_b: 0,
      time_by_position: [
        {
          state: "closed_guard",
          label: "Closed Guard",
          category: "guard",
          duration_sec: 12,
          pct: 100,
        },
      ],
    };
    const hud: LiveHudState = {
      type: "hud",
      latency_ms: 4.2,
      model_id: "streaming_cv_cascade",
      cv_cascade_active: true,
      position_label: "Closed Guard",
      position_category: "guard",
      current_position: "Closed Guard",
      position_segments: segments,
      position_summary: summary,
      scoreboard: {
        current_position: "Closed Guard",
        athlete_a: { points: 0, advantages: 0, penalties: 0 },
        athlete_b: { points: 0, advantages: 0, penalties: 0 },
        ended: false,
        timeline: [],
      },
    };

    expect(hud.cv_cascade_active).toBe(true);
    expect(hud.position_label).toBe("Closed Guard");
    expect(hud.position_category).toBe("guard");
    expect(hud.position_segments).toHaveLength(1);
    expect(hud.position_summary?.dominant_position_label).toBe("Closed Guard");
  });
});
