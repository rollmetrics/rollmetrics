import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { setStoredToken } from "../api";
import { App } from "../App";
import {
  EmbeddedReferenceVideo,
  parseReferenceMedia,
  parseTimestampParam,
} from "../components/EmbeddedReferenceVideo";
import type { ShowcaseMatch } from "../types";

const MOCK_MATCHES: ShowcaseMatch[] = [
  {
    id: "mc9_semifinal",
    pill: "Silva vs. Reyes",
    title: "Regional Open · Semifinal",
    belt: "white",
    belt_label: "White Belt · Gi · Master",
    bucket: "my_matches",
    owner_email: "coach@example.com",
    regulation_sec: 300,
    video_duration_sec: 224.7,
    video_start_sec: 16,
    video_end_sec: 185,
    clock_anchors: [
      [16, 300],
      [185, 131],
    ],
    athlete_a: { name: "Jordan Silva", belt: "white", gi: "white" },
    athlete_b: { name: "Marco Reyes", belt: "white", gi: "blue" },
    winner: "A",
    win_label: "SUB",
    events: [
      {
        id: "sf-1",
        video_sec: 51,
        time_str: "00:51",
        clock_str: "04:25",
        actor: "A",
        call: "GUARD PULL",
        detail: "Closed Guard",
        rule: "IBJJF Art. 6.3.2 (J)",
        cta_url: "https://www.youtube.com/watch?v=VWzT1iUMvEc&t=2967s",
        pts_a: 0,
        adv_a: 0,
        pen_a: 0,
        pts_b: 0,
        adv_b: 0,
        pen_b: 0,
      },
      {
        id: "sf-2",
        video_sec: 67,
        time_str: "01:07",
        clock_str: "04:09",
        actor: "B",
        call: "+1 PEN",
        detail: "Cuff Grip",
        rule: "IBJJF Art. 6.3.2 (F)",
        rule_info: {
          article: "IBJJF Art. 6.3.2 (F)",
          title: "Minor Technical Foul: Fingers Inside Sleeve or Pant Cuff",
          excerpt: "Placing fingers inside the opponent's sleeve or pant cuff is a technical penalty.",
          rulebook_url: "https://ibjjf.com/books-videos",
          ibjjf_video_url: "https://www.youtube.com/watch?v=RAwwWq7cI_o",
          ibjjf_video_title: "IBJJF 10. Disciplinary Penalties",
        },
        cta_url: "https://www.youtube.com/watch?v=4-7AYrBCOvQ&t=4797s",
        pts_a: 0,
        adv_a: 0,
        pen_a: 0,
        pts_b: 0,
        adv_b: 0,
        pen_b: 1,
      },
      {
        id: "sf-4",
        video_sec: 185,
        time_str: "03:05",
        clock_str: "02:11",
        actor: "A",
        call: "SUBMISSION",
        detail: "Armbar",
        rule: "IBJJF Art. 2.2.1",
        cta_url: "https://www.youtube.com/watch?v=4-7AYrBCOvQ&t=122s",
        pts_a: 0,
        adv_a: 0,
        pen_a: 0,
        pts_b: 0,
        adv_b: 0,
        pen_b: 1,
        is_finish: true,
      },
    ],
  },
  {
    id: "caio_vitor_2014",
    pill: "Terra vs. Oliveira",
    title: "2014 Chicago Open · Absolute Final",
    belt: "black",
    belt_label: "Black Belt · Gi · Adult",
    bucket: "film_study",
    owner_email: "",
    regulation_sec: 600,
    video_duration_sec: 137.3,
    video_start_sec: 0,
    video_end_sec: 115,
    athlete_a: { name: "Caio Terra", belt: "black", gi: "blue" },
    athlete_b: { name: "Vitor Oliveira", belt: "black", gi: "white" },
    winner: "B",
    win_label: "SUB",
    events: [
      {
        id: "ct-2",
        video_sec: 70.0,
        time_str: "01:10",
        clock_str: "08:55",
        actor: "A",
        call: "+2 PTS",
        detail: "Single-Leg Sweep",
        rule: "IBJJF Art. 4.6",
        cta_url: "https://www.youtube.com/watch?v=4-7AYrBCOvQ&t=3242s",
        pts_a: 2,
        adv_a: 0,
        pen_a: 1,
        pts_b: 0,
        adv_b: 0,
        pen_b: 0,
        control_3s: true,
      },
      {
        id: "ct-4",
        video_sec: 82.5,
        time_str: "01:22",
        clock_str: "08:43",
        actor: "B",
        call: "+1 ADV",
        detail: "Turtle Breakdown",
        rule: "IBJJF Art. 5.2",
        cta_url: "https://www.youtube.com/watch?v=xp6xTVThYAo&t=1272s",
        pts_a: 2,
        adv_a: 0,
        pen_a: 1,
        pts_b: 2,
        adv_b: 1,
        pen_b: 0,
        hold_sec: 1.8,
      },
      {
        id: "ct-6",
        video_sec: 114.0,
        time_str: "01:54",
        clock_str: "08:11",
        actor: "B",
        call: "SUBMISSION",
        detail: "Bow-and-Arrow Choke",
        rule: "IBJJF Art. 2.2.1",
        cta_url: "https://www.youtube.com/watch?v=xp6xTVThYAo&t=2150s",
        pts_a: 2,
        adv_a: 0,
        pen_a: 1,
        pts_b: 2,
        adv_b: 1,
        pen_b: 0,
        is_finish: true,
      },
    ],
  },
];

describe("RollMetrics Single-Screen Video Telemetry MVP", () => {
  beforeEach(() => {
    window.history.pushState({}, "", "/");
    setStoredToken("");
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.includes("/api/auth/config")) {
          return new Response(
            JSON.stringify({
              environment: "local",
              google_client_id: "",
              allow_local_dev_bypass: true,
              auth_required: false,
              public_url: "https://example.com",
              default_profile: "local",
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/auth/me")) {
          return new Response(
            JSON.stringify({
              email: "coach@example.com",
              name: "Jordan Silva",
              picture: "",
              auth_mode: "local_bypass",
              role: "admin",
              is_admin: true,
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/rules/ibjjf-v6-1")) {
          return new Response(
            JSON.stringify({
              version: "v6.1",
              title: "IBJJF Rulebook v6.1 (Plaintext Reference)",
              count: 2,
              articles: [
                {
                  id: "ibjjf-1",
                  article: "IBJJF Art. 6.3.2 (F)",
                  title: "Fingers Inside Sleeve or Pant Cuff",
                  text: "Placing fingers inside the opponent's sleeve or pant cuff is a technical penalty.",
                  source_url: "https://ibjjf.com/books-videos",
                },
                {
                  id: "ibjjf-2",
                  article: "IBJJF Art. 4.4",
                  title: "Guard Pass (3 Points)",
                  text: "Stabilize past the guard for 3.0 seconds.",
                  source_url: "https://ibjjf.com/books-videos",
                },
              ],
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/me/profile") && init?.method === "PUT") {
          const body = JSON.parse(String(init.body || "{}")) as Record<string, unknown>;
          return new Response(
            JSON.stringify({
              email: "coach@example.com",
              name: body.name || "Jordan Silva",
              picture: body.picture || "",
              belt: body.belt || "blue",
              academy: body.academy || "Northside BJJ",
              coach: body.coach || "Chris B",
              academy_id: body.academy_id || "osjj-roadmap",
              academy_name: body.academy_name || "Open Source Curriculum",
              auth_mode: "local_bypass",
              role: "admin",
              is_admin: true,
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/team/roster")) {
          return new Response(
            JSON.stringify({
              roster: [
                {
                  match_id: "mc9_semifinal",
                  title: "Regional Open · Semifinal",
                  owner_email: "coach@example.com",
                  athlete_name: "Jordan Silva",
                  belt_label: "White Belt · Gi · Master",
                  ruleset: "ibjjf_v6",
                  review_status: "needs_review",
                  pinned_drills: [],
                  created_at: "2026-11-27 12:00 UTC",
                },
              ],
            }),
            { status: 200 },
          );
        }
        if (url.includes("/review") && init?.method === "POST") {
          const body = JSON.parse(String(init.body || "{}")) as Record<string, unknown>;
          return new Response(
            JSON.stringify({
              match_id: "mc9_semifinal",
              review_status: body.review_status || "reviewed",
              pinned_drills: body.pin_drill ? [body.pin_drill] : [],
            }),
            { status: 200 },
          );
        }
        if (url.includes("/moments") && init?.method === "PUT") {
          const body = JSON.parse(String(init.body || "{}")) as { events?: unknown[]; ruleset?: string };
          return new Response(
            JSON.stringify({
              match: {
                ...MOCK_MATCHES[0],
                ruleset: body.ruleset || MOCK_MATCHES[0].ruleset,
                events: body.events || MOCK_MATCHES[0].events,
              },
              feedback_logged: true,
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/academies/me/references/auto-tag")) {
          return new Response(
            JSON.stringify({
              title: "Knee Cut Pass Details",
              position: "guard_passing",
              belt: "blue",
              tags: ["guard_passing"],
              summary: "Auto-tagged guard passing study reference.",
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/share/") && init?.method === "DELETE") {
          return new Response(JSON.stringify({ ok: true, token: "tok_share_abc" }), { status: 200 });
        }
        if (url.includes("/api/matches/") && init?.method === "DELETE") {
          return new Response(JSON.stringify({ ok: true, match_id: "custom_1" }), { status: 200 });
        }
        if (url.includes("/api/me/coaching-summary")) {
          return new Response(
            JSON.stringify({
              user_email: "coach@example.com",
              match_count: 2,
              record: { wins: 2, losses: 0, draws: 0, subs: 1, decisions: 1, label: "2-0 (1 SUB, 1 DEC)" },
              points_scored: 0,
              points_allowed: 0,
              recurring_positions: ["Closed Guard", "Armbar"],
              summary_line: "2 matches logged (2-0 (1 SUB, 1 DEC)), 0 points allowed.",
              top_cta_priorities: [
                {
                  title: "Closed Guard Off-Balance & High Diamond",
                  cue: "Chain off-balance directly into high diamond.",
                  url: "https://youtu.be/KCJ54kkfoGA?t=15",
                },
              ],
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/local/hardware")) {
          return new Response(
            JSON.stringify({
              offline_ready: true,
              ollama_reachable: true,
              installed_models: ["gemma4:e2b-it-q4_K_M"],
              recommended_model: "gemma4:e2b-it-q4_K_M",
              machine: "arm64",
              ram_gb: 16,
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/local/folder/scan")) {
          return new Response(
            JSON.stringify({
              folder_path: "/Users/test/Videos/BJJ",
              count: 1,
              videos: [
                {
                  path: "/Users/test/Videos/BJJ/local_roll.mp4",
                  filename: "local_roll.mp4",
                  size_mb: 14.2,
                  duration_sec: 180,
                  analyzed: false,
                },
              ],
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/local/folder/analyze")) {
          return new Response(
            JSON.stringify({
              match: {
                ...MOCK_MATCHES[0],
                id: "usr_local_1",
                pill: "local_roll",
                title: "local_roll",
              },
              snapshot: {},
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/local/academy/import-folder")) {
          return new Response(
            JSON.stringify({
              folder_path: "/Users/test/Notes",
              academy_id: "cta",
              academy_name: "Private Academy Curriculum",
              imported_count: 3,
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/uploads/init")) {
          return new Response(
            JSON.stringify({
              upload_id: "upl_test123",
              upload_strategy: "multipart",
              upload_url: "/api/analyze/upload",
              method: "POST",
              headers: {},
              gcs_object: "",
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/uploads/google-drive")) {
          return new Response(
            JSON.stringify({
              match: {
                ...MOCK_MATCHES[0],
                id: "usr_drive_1",
                pill: "Drive Finals",
                title: "Drive Finals",
              },
              snapshot: {},
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/share/tok_share_abc/highlight")) {
          return new Response(
            JSON.stringify({
              filename: "slowmo_shared.mp4",
              url: "/api/share/tok_share_abc/media/slowmo_shared.mp4",
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/share/tok_share_abc")) {
          return new Response(
            JSON.stringify({
              token: "tok_share_abc",
              academy_name: "Open Source Jiu-Jitsu & Roadmap",
              match: {
                ...MOCK_MATCHES[0],
                video_url: "/api/share/tok_share_abc/video",
                poster_url: "/api/share/tok_share_abc/poster",
              },
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/matches/") && url.endsWith("/share") && init?.method === "POST") {
          return new Response(
            JSON.stringify({
              token: "tok_share_abc",
              match_id: "mc9_semifinal",
              share_path: "/share/tok_share_abc",
              share_url: "https://example.com/share/tok_share_abc",
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/academies/me/references")) {
          if (init?.method === "POST") {
            return new Response(
              JSON.stringify({
                reference: {
                  id: "ref-new-1",
                  title: "Knee Cut Pass",
                  position: "open_guard",
                  source_url: "https://example.com/knee-cut",
                  notes: "Pin the far hip first",
                },
              }),
              { status: 200 },
            );
          }
          return new Response(
            JSON.stringify({
              academy_id: "cta",
              academy_name: "Private Academy Curriculum",
              references: [
                {
                  id: "ref-1",
                  title: "Closed Guard Overhook",
                  position: "closed_guard",
                },
              ],
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/academies/me")) {
          if (init?.method === "PUT") {
            const body = JSON.parse(String(init.body || "{}"));
            return new Response(
              JSON.stringify({
                academy_id: "alliance-mtl",
                academy_name: body.academy_name || "Alliance Regional",
              }),
              { status: 200 },
            );
          }
          return new Response(
            JSON.stringify({
              academy_id: "cta",
              academy_name: "Private Academy Curriculum",
              reference_count: 1,
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/analyze/url") || url.includes("/api/analyze/upload")) {
          return new Response(
            JSON.stringify({
              video_url: "/api/media/files/uploaded.mp4",
              snapshot: {
                winner: "A",
                win_method: "points",
                division: {
                  belt: "blue",
                  uniform: "gi",
                  duration_sec: 360,
                  athlete_a_name: "Jordan Silva",
                  athlete_b_name: "Test Opponent",
                },
                timeline: [
                  {
                    event_id: "u1",
                    actor: "A",
                    raw_kind: "takedown",
                    timestamp_sec: 30,
                    awarded_points: 2,
                    rule_article: "IBJJF Art. 4.1",
                  },
                ],
              },
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/film-study/summary")) {
          return new Response(
            JSON.stringify({
              focus_athlete: "Caio Terra",
              match_count: 1,
              record_label: "0-1 (Black Belt Open)",
              combined_points_for: 2,
              combined_points_against: 2,
              summary_text:
                "1 film-study match featuring Caio Terra showing single-leg sweep timing and collar defense.",
              a_game_patterns: ["Single-Leg Sweep", "Closed Guard"],
              coaching_takeaways: [
                "Secure a collar or sleeve grip before sitting to guard.",
              ],
              cta_links: [
                {
                  title: "Single-Leg Sweep & Top Stabilization",
                  url: "https://www.youtube.com/watch?v=4-7AYrBCOvQ&t=3242s",
                },
              ],
              match_ids: ["caio_vitor_2014"],
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/admin/overview")) {
          return new Response(
            JSON.stringify({
              environment: "local",
              app_version: "0.1.0",
              build_sha: "abc1234",
              scoreboard_eval: {
                benchmark_id: "rollmetrics-scoreboard-v1",
                evaluated_at: "2026-11-26T20:00:00Z",
                total_matches: 122,
                calibration: 60,
                heldout: 62,
                leakage_gate: "verified",
                splits: {
                  heldout: [
                    {
                      model_id: "gemini-4-hydrogen-agentic",
                      match_count: 10,
                      winner_accuracy: 0.9,
                      final_score_exact_match: 0.6,
                      mae_pts: 1.1,
                      mae_adv: 0.2,
                      mae_pen: 0.1,
                      score_event_f1: 0.72,
                      p50_ms: 4820,
                      cost_usd: 0.014,
                    },
                  ],
                  calibration: [
                    {
                      model_id: "gemini-4-hydrogen-agentic",
                      match_count: 10,
                      winner_accuracy: 0.9,
                      final_score_exact_match: 0.7,
                      mae_pts: 0.9,
                      mae_adv: 0.1,
                      mae_pen: 0.1,
                      score_event_f1: 0.78,
                      p50_ms: 4610,
                      cost_usd: 0.013,
                    },
                  ],
                },
              },
              knowledge_eval: {
                version: "v0.1.0",
                total_docs: 231,
                ibjjf_docs: 56,
                cta_docs: 175,
                suites: {
                  ibjjf_rules: "38/38",
                  match_timelines: "8/8",
                  cta_recall_at_3: "24/24",
                },
              },
              users_and_usage: [
                {
                  email: "coach@example.com",
                  name: "Jordan Silva",
                  role: "admin",
                  teams: ["Northside BJJ"],
                  academy_name: "Open Source Jiu-Jitsu & Roadmap",
                  my_matches: 2,
                  film_study: 6,
                  uploaded_videos: 1,
                  analyses_run: 3,
                  live_sessions: 1,
                  last_seen: "2026-11-26T20:00:00Z",
                },
              ],
              teams: [
                {
                  id: "northside-bjj",
                  name: "Northside BJJ",
                  member_count: 12,
                  default_curriculum: "Open Source Jiu-Jitsu & Roadmap",
                  default_ruleset: "IBJJF v6.1",
                },
              ],
              curricula: [
                {
                  id: "osjj-roadmap",
                  name: "Open Source Jiu-Jitsu & Roadmap",
                  visibility: "public",
                  doc_count: 18,
                  video_backed_count: 18,
                  text_only_count: 0,
                  status: "active",
                },
              ],
              rulesets: [
                {
                  id: "ibjjf_v6",
                  name: "IBJJF v6.1",
                  status: "active",
                  legality_cases: 38,
                  rule_docs: 56,
                  official_videos: 24,
                  notes: "Full Gi & No-Gi scoring",
                },
                {
                  id: "adcc",
                  name: "ADCC",
                  status: "active",
                  legality_cases: 12,
                  rule_docs: 10,
                  official_videos: 4,
                  notes: "No-points first half, -1 guard pull",
                },
              ],
              upload_jobs: [
                {
                  job_id: "upl_demo123",
                  filename: "match.mov",
                  owner_email: "coach@example.com",
                  status: "completed",
                  ruleset: "adcc",
                  created_at: "2026-11-27 12:00 UTC",
                },
              ],
              engine_versions: [
                {
                  version: "v0.3.0",
                  name: "Hydrogen Agentic Mat-Crop",
                  harness: "480p dynamic crop + anchor",
                  heldout_winner: "100.0%",
                  notes: "Zero A/B swaps",
                },
              ],
              experiments: [
                {
                  id: "exp-1",
                  title: "Dynamic Mat Crop + Anchor",
                  delta: "+20.0% heldout winner",
                  status: "shipped",
                },
              ],
              dataset_details: {
                benchmark_id: "rollmetrics-scoreboard-v1",
                total_matches: 122,
                calibration_matches: 41,
                heldout_matches: 81,
                cross_split_video_overlap: 0,
                leakage_control: "strict_blackout_drawbox",
                early_stoppage_audit: "78 bouts audited",
                vicos_adapter: "research-only CC BY-NC-SA 4.0",
              },
              id_lock_eval: {
                id_lock_pct: 1.0,
                evaluated_bouts: 20,
                swap_count: 0,
                matching_gi_bouts: 6,
              },
              daily_cloud_spend_usd: 0.42,
              max_daily_cloud_usd: 10.0,
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/matches")) {
          return new Response(
            JSON.stringify({
              default_match_id: "mc9_semifinal",
              matches: MOCK_MATCHES,
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/system/status")) {
          return new Response(
            JSON.stringify({
              environment: "local",
              active_profile: "local",
              ollama_base_url: "http://127.0.0.1:11434",
              gemini_key_configured: true,
              masked_gemini_key: "AIza...7890",
              models: {
                tracker_model: "gemini-4-hydrogen",
                adjudicator_model: "gemini-4-neon",
                gemma_api_model: "gemma-4-26b-a4b-it",
                ollama_vision_model: "gemma4:e2b-it-q4_K_M",
              },
              providers: {
                cloud_gemini_configured: true,
                ollama_reachable: true,
                ollama_models: ["gemma4:e2b-it-q4_K_M"],
                recommended_local_model: "gemma4:e2b-it-q4_K_M",
              },
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/system/test-connection")) {
          return new Response(
            JSON.stringify({
              ok: true,
              target: "local",
              status: "200 OK",
              model: "gemma4:e2b-it-q4_K_M",
              latency_ms: 42.5,
              detail: "Connected to http://127.0.0.1:11434",
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/media/slowmo")) {
          return new Response(
            JSON.stringify({
              filename: "slowmo_real.mp4",
              output_path: "/tmp/slowmo_real.mp4",
              url: "/api/media/files/slowmo_real.mp4",
            }),
            { status: 200 },
          );
        }
        return new Response(JSON.stringify({ ok: true }), { status: 200 });
      }),
    );
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("renders Kamon Lock mark, Gi-colored athlete attribution on call rows, and zero clutter", async () => {
    const { container } = render(<App />);

    await waitFor(() => {
      expect(screen.getByTestId("row-athlete-a")).toHaveTextContent("Jordan Silva");
    });

    expect(screen.getByAltText("RollMetrics Kamon Lock")).toHaveAttribute("src", "/logo-mark.svg");
    expect(screen.getByText("RollMetrics")).toBeInTheDocument();
    // Division belt chip sits inside the scoreboard header; top-right shows Signed-In User Profile (#53)
    expect(screen.getByTestId("scoreboard-division")).toHaveTextContent("White Belt · Gi · Master");
    expect(screen.getByTestId("user-profile")).toHaveTextContent("JS");
    expect(screen.getByTestId("user-profile")).toHaveTextContent("Jordan Silva");
    expect(screen.getByText("Marco Reyes")).toBeInTheDocument();

    // Verify single unified transport (no duplicate native video controls) + numbered markers & tooltips (#61)
    const videoEl = container.querySelector("video");
    expect(videoEl).not.toBeNull();
    expect(videoEl?.hasAttribute("controls")).toBe(false);
    expect(screen.getByLabelText("Play video")).toBeInTheDocument();
    expect(screen.getByTestId("transport-time")).toHaveTextContent("00:00 / 03:45");

    const pin2 = screen.getByTestId("pin-2");
    expect(pin2).toHaveAttribute("aria-label", "Jump to #2 Reyes +1 PEN");
    fireEvent.mouseEnter(pin2.parentElement as HTMLElement);
    expect(screen.getByRole("tooltip")).toHaveTextContent("#2 · Reyes · +1 PEN · Cuff Grip");
    expect(screen.getByRole("tooltip").textContent).not.toMatch(/\b\d{2}:\d{2}\b/);
    expect(screen.getByTestId("call-row-2").className).toContain("cross-hover");
    fireEvent.mouseLeave(pin2.parentElement as HTMLElement);

    // 1-tap Prev/Next Key-Moment Stepper (#109)
    expect(screen.getByTestId("moment-stepper")).toHaveTextContent("3 / 3");
    fireEvent.click(screen.getByLabelText("Previous match moment"));
    expect(screen.getByTestId("moment-stepper")).toHaveTextContent("2 / 3");
    expect(screen.getByTestId("pen-b")).toHaveTextContent("1");

    // Unified Match Moments rail + inline collapsible Match Coaching Summary
    expect(screen.getByLabelText("Match Moments")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("moments-coach-toggle"));
    const coachPanel = screen.getByTestId("coach-summary-panel");
    expect(coachPanel).toHaveTextContent("Overview");
    expect(coachPanel).toHaveTextContent("Jordan Silva");
    expect(coachPanel).toHaveTextContent("Marco Reyes");
    expect(coachPanel).toHaveTextContent("Private Curriculum ·");
    fireEvent.click(screen.getByTestId("moments-coach-toggle"));

    // Top-left logo -> Overview Home -> Watch Next + My Matches + Film Study -> click match card (#117, #119)
    const matchSelect = screen.getByLabelText("Match Selector");
    expect(matchSelect.querySelector('optgroup[label="My Matches"]')).not.toBeNull();
    expect(matchSelect.querySelector('optgroup[label="Film Study"]')).not.toBeNull();

    fireEvent.click(screen.getByTestId("brand-home-btn"));
    expect(screen.getByTestId("overview-home")).toHaveTextContent("Watch Next");
    expect(screen.getByTestId("overview-home")).not.toHaveTextContent("My Game Plan");
    expect(screen.getByTestId("overview-home")).not.toHaveTextContent("Local or Cloud");
    expect(screen.getByTestId("athlete-profile-strip")).toHaveTextContent("2-0");
    expect(screen.getByTestId("athlete-profile-strip")).toHaveTextContent("RECORD");
    expect(screen.queryByTestId("positional-flow-strip")).not.toBeInTheDocument();
    expect(screen.getByTestId("watch-next-section")).toBeInTheDocument();
    expect(screen.getByTestId("athlete-profile-strip")).toBeInTheDocument();
    expect(screen.getByTestId("home-github-issues-link")).toHaveAttribute(
      "href",
      "https://github.com/rollmetrics/rollmetrics/issues",
    );
    expect(screen.getByTestId("home-my-matches")).toHaveTextContent("Silva vs. Reyes");
    expect(screen.getByTestId("home-film-study")).toHaveTextContent("Terra vs. Oliveira");

    // Film Study athlete filter chip + Scouting Summary Card (#144)
    fireEvent.click(screen.getByTestId("film-study-filter-caio-terra"));
    await waitFor(() => {
      expect(screen.getByTestId("film-study-scouting-card")).toHaveTextContent("Caio Terra");
    });
    expect(screen.getByTestId("film-study-scouting-card")).toHaveTextContent("2-2 pts");
    fireEvent.click(screen.getByTestId("film-study-filter-all"));

    fireEvent.click(screen.getByTestId("home-match-mc9_semifinal"));
    expect(screen.queryByTestId("overview-home")).not.toBeInTheDocument();
    expect(screen.getByLabelText("Match Moments")).toBeInTheDocument();

    // Athlete attribution + Gi color dots on call rows (#48)
    expect(screen.getByTestId("actor-sf-1")).toHaveTextContent("Silva");
    expect(screen.getByTestId("actor-sf-1").querySelector(".gi-dot.white")).not.toBeNull();
    expect(screen.getByTestId("actor-sf-2")).toHaveTextContent("Reyes");
    expect(screen.getByTestId("actor-sf-2").querySelector(".gi-dot.blue")).not.toBeNull();

    // Matching Gi color dots on scoreboard rows
    expect(screen.getByTestId("row-athlete-a").querySelector(".gi-dot.white")).not.toBeNull();
    expect(screen.getByTestId("row-athlete-b").querySelector(".gi-dot.blue")).not.toBeNull();

    const fullText = container.textContent || "";
    expect(fullText).not.toContain("rollmetrics.ai");
    expect(fullText).not.toContain("v0.1.0");
    expect(fullText).not.toContain("SHA256");
    expect(fullText).not.toContain("FFMPEG");
    expect(fullText).not.toContain("Confidence");
  });

  it("renders explicit Penalty on <Athlete> and Won by <Athlete> attribution on active calls", async () => {
    render(<App />);

    await waitFor(() => {
      expect(screen.getByTestId("row-athlete-a")).toHaveTextContent("Jordan Silva");
    });

    expect(screen.getByTestId("match-clock")).toHaveTextContent("05:00");
    expect(screen.getByTestId("pen-b")).toHaveTextContent("0");

    // Click row #2 (+1 PEN · Reyes · Cuff Grip) and verify 4-step Penalty Ladder + calibrated 04:09 clock (#63, #64, #75)
    fireEvent.click(screen.getByText("Cuff Grip"));
    expect(screen.getByTestId("match-clock")).toHaveTextContent("04:09");
    expect(screen.getByTestId("pen-b")).toHaveTextContent("1");
    expect(screen.getByText(/Penalty on Reyes/i)).toBeInTheDocument();
    expect(screen.getByTestId("rule-cite-btn")).toHaveTextContent("IBJJF Art. 6.3.2 (F)");
    // Click IBJJF citation -> inline Rule Peek with rulebook excerpt + Official IBJJF Video link (#146)
    fireEvent.click(screen.getByTestId("rule-cite-btn"));
    expect(screen.getByTestId("rule-peek-box")).toHaveTextContent(
      "Placing fingers inside the opponent's sleeve or pant cuff is a technical penalty.",
    );
    expect(screen.getByTestId("rulebook-link")).toHaveTextContent("IBJJF Rulebook v6.1 →");
    fireEvent.click(screen.getByTestId("rulebook-link"));
    await waitFor(() => {
      expect(screen.getByTestId("rulebook-page")).toBeInTheDocument();
      expect(screen.getByTestId("rulebook-article-highlighted")).toHaveTextContent("6.3.2");
    });
    fireEvent.click(screen.getByTestId("rulebook-back-btn"));
    await waitFor(() => {
      expect(screen.getByTestId("rule-peek-box")).toBeInTheDocument();
    });
    // Click Official IBJJF Video toggle -> embeds youtube-nocookie iframe inline (#215)
    fireEvent.click(screen.getByTestId("ibjjf-video-link"));
    expect(screen.getByTestId("ibjjf-rule-video").querySelector("iframe")).toHaveAttribute(
      "src",
      "https://www.youtube-nocookie.com/embed/RAwwWq7cI_o?rel=0&modestbranding=1",
    );
    expect(screen.getByTestId("penalty-ladder")).toHaveTextContent("Warning (1/4)");
    expect(screen.getByTestId("penalty-ladder")).toHaveTextContent("Reyes");
    // Click Curriculum Peek toggle -> embeds academy reference inline (#215)
    expect(screen.getByTestId("cta-peek-btn")).toHaveTextContent(/Private Academy/i);
    fireEvent.click(screen.getByTestId("cta-peek-btn"));
    expect(screen.getByTestId("cta-peek-box")).toBeInTheDocument();
    expect(screen.getByTestId("cta-peek-video")).toBeInTheDocument();

    // Click row #3 (SUBMISSION · Alex · Armbar) -> calibrated Smoothcomp finish clock 02:11
    fireEvent.click(screen.getByText("Armbar"));
    expect(screen.getByTestId("match-clock")).toHaveTextContent("02:11");
    expect(screen.getByText("SUB")).toBeInTheDocument();
    expect(screen.getByText(/Won by Silva/i)).toBeInTheDocument();
    expect(screen.getByTestId("rule-cite-btn")).toHaveTextContent("IBJJF Art. 2.2.1");
  });

  it("switches matches via dropdown, supports clicking anywhere on scrubber, and shows +2 PTS to Caio", async () => {
    render(<App />);

    await waitFor(() => {
      expect(screen.getByLabelText("Match Selector")).toBeInTheDocument();
    });

    // Click anywhere on scrubber track (at 50% width of 224.7s -> ~112s, after 01:07 penalty)
    const scrubber = screen.getByTestId("scrubber-track");
    const rail = scrubber.querySelector(".scrubber-rail") as HTMLElement;
    vi.spyOn(rail, "getBoundingClientRect").mockReturnValue({
      left: 0,
      width: 200,
      top: 0,
      height: 4,
      right: 200,
      bottom: 4,
      x: 0,
      y: 0,
      toJSON: () => ({}),
    });
    fireEvent.click(scrubber, { clientX: 100 });
    expect(screen.getByTestId("pen-b")).toHaveTextContent("1");

    // Switch via scalable Match Dropdown to Caio Terra vs. Vitor Oliveira
    fireEvent.change(screen.getByLabelText("Match Selector"), {
      target: { value: "caio_vitor_2014" },
    });
    expect(screen.getByTestId("scoreboard-division")).toHaveTextContent("Black Belt · Gi · Adult");
    expect(screen.getByTestId("actor-ct-2")).toHaveTextContent("Caio");
    expect(screen.getByTestId("actor-ct-2").querySelector(".gi-dot.blue")).not.toBeNull();

    fireEvent.click(screen.getByText("Single-Leg Sweep"));
    expect(screen.getByTestId("pts-a")).toHaveTextContent("2");
    expect(screen.getByText(/\+2 PTS to Caio/i)).toBeInTheDocument();
    expect(screen.getByTestId("rule-cite-btn")).toHaveTextContent("IBJJF Art. 4.6");
    expect(screen.getByText("3.0s CONTROL")).toBeInTheDocument();

    // Verify <3.0s hold downgrade bar (#63) + Bow-and-Arrow Choke attribution (#70)
    fireEvent.click(screen.getByText("Turtle Breakdown"));
    expect(screen.getByTestId("hold-downgrade-bar")).toHaveTextContent(
      "Hold 1.8s / 3.0s needed → Advantage",
    );
    fireEvent.click(screen.getByText("Bow-and-Arrow Choke"));
    expect(screen.getByText(/Won by Vitor/i)).toBeInTheDocument();
    expect(screen.getByTestId("rule-cite-btn")).toHaveTextContent("IBJJF Art. 2.2.1");
  });

  it("hides legacy GIF button, opens quiet + Analyze / Live drawer, visual belt selector, and /admin dashboards", async () => {
    render(<App />);

    await waitFor(() => {
      expect(screen.getByTestId("cta-peek-btn")).toBeInTheDocument();
    });
    expect(screen.queryByTestId("highlight-btn")).not.toBeInTheDocument();
    expect(screen.queryByText("3-Panel")).not.toBeInTheDocument();
    expect(screen.getByTestId("cta-peek-btn")).toHaveTextContent("2:02");

    fireEvent.click(screen.getByRole("button", { name: /Analyze or Live Camera/i }));
    expect(screen.getByTestId("upload-match-modal")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("tab", { name: "Live Camera" }));
    expect(screen.getByText("Use Live Camera")).toBeInTheDocument();
    expect(screen.getByText("Simulate Live from Match Video")).toBeInTheDocument();
    fireEvent.click(screen.getByText("Close"));

    // Open Profile, Connection & Model Config modal from top-right User Profile / Settings trigger (#55, #118, #232)
    fireEvent.click(screen.getByTestId("user-profile"));
    await waitFor(() => {
      expect(screen.getByText("Profile, Connection & Model Config")).toBeInTheDocument();
    });
    expect(screen.getByTestId("athlete-profile-section")).toBeInTheDocument();
    expect(screen.getByTestId("profile-avatar-picker")).toBeInTheDocument();
    expect(screen.queryByLabelText("Profile Picture URL")).not.toBeInTheDocument();
    const metaRow = screen.getByTestId("athlete-profile-meta-row");
    expect(metaRow).toContainElement(screen.getByTestId("belt-selector-group"));
    expect(metaRow).toContainElement(screen.getByLabelText("Athlete Academy"));
    expect(metaRow).toContainElement(screen.getByLabelText("Athlete Coach"));
    fireEvent.click(screen.getByTestId("belt-option-blue"));
    expect(screen.getByTestId("belt-option-blue")).toHaveAttribute("aria-checked", "true");
    fireEvent.change(screen.getByLabelText("Athlete Academy"), { target: { value: "Northside BJJ" } });
    fireEvent.change(screen.getByLabelText("Athlete Coach"), { target: { value: "Chris B" } });
    fireEvent.click(screen.getByTestId("save-athlete-profile-btn"));
    await waitFor(() => {
      expect(screen.getByTestId("profile-save-msg")).toHaveTextContent("Profile saved.");
    });
    expect(screen.getByText("Local (Ollama Gemma 4)")).toBeInTheDocument();
    expect(screen.getByText("Cloud (Gemini 4 Neon)")).toBeInTheDocument();
    // Local selected -> only Local Connection visible (never stack both)
    expect(screen.getByText("Local Connection (Ollama)")).toBeInTheDocument();
    expect(screen.queryByTestId("cloud-connection-section")).not.toBeInTheDocument();
    fireEvent.click(screen.getByText("Test Local Connection"));
    await waitFor(() => {
      expect(screen.getByText(/42.5ms/i)).toBeInTheDocument();
    });

    // Offline Desktop Library inside Local settings (#179): no static badge when ready
    expect(screen.getByTestId("offline-desktop-section")).toBeInTheDocument();
    expect(screen.queryByTestId("offline-hardware-badge")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("scan-local-folder-btn"));
    await waitFor(() => {
      expect(screen.getByTestId("local-folder-list")).toHaveTextContent("local_roll.mp4");
    });
    fireEvent.change(screen.getByLabelText("Local Academy Notes Folder"), {
      target: { value: "/Users/test/Notes" },
    });
    fireEvent.click(screen.getByTestId("import-local-academy-btn"));
    await waitFor(() => {
      expect(screen.getByTestId("local-desktop-msg")).toHaveTextContent("Imported 3 note(s)");
    });
    // Switch to Cloud -> only clean Cloud Connection visible, no redundant Academy Library box
    fireEvent.click(screen.getByText("Cloud (Gemini 4 Neon)"));
    await waitFor(() => {
      expect(screen.getByTestId("cloud-connection-section")).toBeInTheDocument();
    });
    expect(screen.queryByText("Local Connection (Ollama)")).not.toBeInTheDocument();
    expect(screen.queryByTestId("academy-library-section")).not.toBeInTheDocument();

    // App Admin (/admin) + internal Curriculum Explorer (/curricula)
    fireEvent.click(screen.getByTestId("open-admin-btn"));
    await waitFor(() => {
      expect(screen.getByTestId("admin-dashboard")).toBeInTheDocument();
    });
    expect(screen.getByTestId("admin-users-table")).toHaveTextContent("coach@example.com");
    expect(screen.getByTestId("admin-teams-table")).toBeInTheDocument();
    expect(screen.getByTestId("admin-curricula-table")).toBeInTheDocument();
    expect(screen.getByTestId("admin-rulesets-table")).toBeInTheDocument();
    expect(screen.getByTestId("github-benchmarks-link")).toHaveAttribute(
      "href",
      "https://github.com/rollmetrics/rollmetrics/tree/main/benchmarks",
    );
    fireEvent.click(screen.getByTestId("open-curricula-btn"));
    await waitFor(() => {
      expect(screen.getByTestId("admin-curricula-view")).toBeInTheDocument();
    });
    expect(window.location.pathname).toBe("/curricula");
    fireEvent.click(screen.getByTestId("curricula-back-btn"));
    await waitFor(() => {
      expect(screen.getByTestId("admin-dashboard")).toBeInTheDocument();
    });
    fireEvent.click(screen.getByText(/Back to App/i));
    await waitFor(() => {
      expect(screen.queryByTestId("admin-dashboard")).not.toBeInTheDocument();
    });

    // One-click Share Breakdown button copies link (#170 Workstream 2.3)
    fireEvent.click(screen.getByTestId("share-match-btn"));
    await waitFor(() => {
      expect(screen.getByTestId("share-match-btn")).toHaveTextContent("Link copied");
    });

    // Overview Home -> Upload Match modal (Camera Roll file + Google Drive import, #170 Workstream 2.2)
    fireEvent.click(screen.getByTestId("brand-home-btn"));
    fireEvent.click(screen.getByTestId("open-upload-modal-btn"));
    expect(screen.getByTestId("upload-match-modal")).toBeInTheDocument();
    const camFile = new File(["video-bytes"], "iphone_clip.mov", { type: "video/quicktime" });
    fireEvent.change(screen.getByTestId("camera-roll-file-input"), {
      target: { files: [camFile] },
    });
    await waitFor(() => {
      expect(screen.queryByTestId("upload-match-modal")).not.toBeInTheDocument();
    });
    fireEvent.click(screen.getByTestId("brand-home-btn"));
    fireEvent.click(screen.getByTestId("open-upload-modal-btn"));
    fireEvent.click(screen.getByRole("tab", { name: "Link (Drive / URL)" }));
    fireEvent.change(screen.getByLabelText("Google Drive Video URL"), {
      target: { value: "https://drive.google.com/file/d/1AbCdEfGhIjKlMnOpQrSt/view" },
    });
    fireEvent.click(screen.getByTestId("import-drive-btn"));
    await waitFor(() => {
      expect(screen.queryByTestId("upload-match-modal")).not.toBeInTheDocument();
    });
  });

  it("renders public /share/{token} breakdown without authentication", async () => {
    window.history.pushState({}, "", "/share/tok_share_abc");
    render(<App />);

    await waitFor(() => {
      expect(screen.getByTestId("shared-breakdown-banner")).toHaveTextContent("Shared Breakdown");
    });
    expect(screen.getByTestId("row-athlete-a")).toHaveTextContent("Jordan Silva");
    expect(screen.queryByTestId("highlight-btn")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("share-open-app-btn"));
    window.history.pushState({}, "", "/");
  });

  it("exercises video transport controls, scrubber drag, error retry, drawer upload/URL/camera, gcs upload, and popstate", async () => {
    const origFetch = globalThis.fetch;
    const gcsPutSpy = vi.fn(async () => new Response("", { status: 200 }));
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.startsWith("https://storage.googleapis.com/")) {
          return gcsPutSpy();
        }
        if (url.includes("/api/uploads/init")) {
          return new Response(
            JSON.stringify({
              upload_id: "upl_gcs_1",
              upload_strategy: "gcs_signed_put",
              upload_url: "https://storage.googleapis.com/example-bucket/test.mov",
              method: "PUT",
              headers: { "Content-Type": "video/quicktime" },
              gcs_object: "uploads/test.mov",
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/uploads/complete")) {
          return new Response(
            JSON.stringify({
              match: {
                ...MOCK_MATCHES[0],
                id: "usr_gcs_1",
                pill: "GCS Phone Clip",
                title: "GCS Phone Clip",
                events: [
                  {
                    ...MOCK_MATCHES[0].events[0],
                    id: "pen2-each",
                    call: "PEN #2 EACH",
                    detail: "Double Stalling",
                    pen_a: 2,
                    pen_b: 2,
                  },
                  {
                    ...MOCK_MATCHES[0].events[1],
                    id: "dq-foul",
                    call: "DQ FOUL",
                    detail: "Illegal Leg Lock",
                    pen_b: 4,
                  },
                ],
              },
              snapshot: {},
            }),
            { status: 200 },
          );
        }
        return origFetch(input, init);
      }),
    );

    const stopTrack = vi.fn();
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: {
        getUserMedia: vi.fn(async () => ({ getTracks: () => [{ stop: stopTrack }] })),
      },
    });

    const { container } = render(<App />);
    await waitFor(() => {
      expect(screen.getByTestId("row-athlete-a")).toBeInTheDocument();
    });

    const videoEl = container.querySelector("video") as HTMLVideoElement & {
      webkitEnterFullscreen?: () => void;
    };
    videoEl.play = vi.fn(() => Promise.reject(new Error("NotAllowedError")));
    videoEl.pause = vi.fn();
    videoEl.webkitEnterFullscreen = vi.fn();

    // Play (hits muted retry fallback), Space key, Mute/Unmute, Fullscreen, Waiting/CanPlay/Error+Retry, TimeUpdate
    fireEvent.click(screen.getByLabelText("Play video"));
    fireEvent.keyDown(window, { code: "Space" });
    fireEvent.click(screen.getByLabelText("Mute video"));
    fireEvent.click(screen.getByLabelText("Unmute video"));
    fireEvent.click(screen.getByLabelText("Toggle fullscreen"));
    expect(videoEl.webkitEnterFullscreen).toHaveBeenCalled();

    fireEvent.loadedMetadata(videoEl);
    fireEvent.waiting(videoEl);
    expect(screen.getByLabelText("Buffering video")).toBeInTheDocument();
    fireEvent.canPlay(videoEl);
    fireEvent.playing(videoEl);
    fireEvent.play(videoEl);
    fireEvent.pause(videoEl);
    fireEvent.timeUpdate(videoEl);
    fireEvent.error(videoEl);
    expect(screen.getByText("Video stream interrupted.")).toBeInTheDocument();
    fireEvent.click(screen.getByText("Retry"));

    // Scrubber pointer drag
    const scrubber = screen.getByTestId("scrubber-track");
    const rail = scrubber.querySelector(".scrubber-rail") as HTMLElement;
    vi.spyOn(rail, "getBoundingClientRect").mockReturnValue({
      left: 0,
      width: 200,
      top: 0,
      height: 4,
      right: 200,
      bottom: 4,
      x: 0,
      y: 0,
      toJSON: () => ({}),
    });
    const pd = new MouseEvent("pointerdown", { bubbles: true, clientX: 50 });
    const pm = new MouseEvent("pointermove", { bubbles: true, clientX: 120 });
    const pu = new MouseEvent("pointerup", { bubbles: true, clientX: 120 });
    fireEvent(scrubber, pd);
    fireEvent(scrubber, pm);
    fireEvent(scrubber, pu);

    // Unified + Add Match modal: Link tab URL analysis, bucket toggle, and Live Camera
    fireEvent.click(screen.getByRole("button", { name: /Analyze or Live Camera/i }));
    fireEvent.click(screen.getByRole("button", { name: "Film Study" }));
    fireEvent.click(screen.getByRole("button", { name: "My Matches" }));
    fireEvent.click(screen.getByRole("tab", { name: "Link (Drive / URL)" }));
    fireEvent.change(screen.getByLabelText("Google Drive Video URL"), {
      target: { value: "https://youtu.be/test123" },
    });
    fireEvent.click(screen.getByTestId("import-drive-btn"));
    await waitFor(() => {
      expect(screen.queryByTestId("upload-match-modal")).not.toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: /Analyze or Live Camera/i }));
    fireEvent.click(screen.getByRole("tab", { name: "Live Camera" }));
    fireEvent.click(screen.getByText("Use Live Camera"));
    await waitFor(() => {
      expect(screen.getByTestId("live-sim-badge")).toHaveTextContent("LIVE CAM");
    });
    fireEvent.click(screen.getByTestId("stop-live-btn"));

    // GCS Signed PUT Upload + PEN #2 EACH + DQ FOUL attribution
    fireEvent.click(screen.getByTestId("brand-home-btn"));
    fireEvent.click(screen.getByTestId("open-upload-modal-btn"));
    expect(screen.queryByTestId("upload-details-form")).not.toBeInTheDocument();
    fireEvent.change(screen.getByTestId("camera-roll-file-input"), {
      target: { files: [new File(["mov"], "phone.mov", { type: "video/quicktime" })] },
    });
    await waitFor(() => {
      expect(gcsPutSpy).toHaveBeenCalledTimes(1);
    });
    await waitFor(() => {
      expect(screen.getByText("Double Stalling")).toBeInTheDocument();
    });
    fireEvent.click(screen.getByText("Double Stalling"));
    expect(screen.getByText(/2nd penalty each/i)).toBeInTheDocument();
    fireEvent.click(screen.getByText("Illegal Leg Lock"));
    expect(screen.getByText(/Disqualification on/i)).toBeInTheDocument();

    // Settings -> Offline Desktop -> Analyze Offline + Save Settings
    fireEvent.click(screen.getByTestId("user-profile"));
    await waitFor(() => {
      expect(screen.getByTestId("scan-local-folder-btn")).toBeInTheDocument();
    });
    fireEvent.click(screen.getByTestId("scan-local-folder-btn"));
    await waitFor(() => {
      expect(screen.getByTestId("analyze-offline-btn")).toBeInTheDocument();
    });
    fireEvent.click(screen.getByTestId("analyze-offline-btn"));
    await waitFor(() => {
      expect(screen.queryByTestId("offline-desktop-section")).not.toBeInTheDocument();
    });

    // Browser popstate across /admin, /privacy, /terms, /
    for (const p of ["/admin", "/privacy", "/terms", "/"]) {
      window.history.pushState({}, "", p);
      fireEvent(window, new PopStateEvent("popstate"));
    }
  });

  it("enforces Cloud Google Sign-In gate, renders signed-in avatar + name, and supports Sign Out", async () => {
    const gisHolder: { cb?: (resp: { credential?: string }) => void } = {};
    const disableAutoSelect = vi.fn();
    const initializeSpy = vi.fn(
      (cfg: { client_id: string; callback: (resp: { credential?: string }) => void }) => {
        gisHolder.cb = cfg.callback;
      },
    );
    const renderButtonSpy = vi.fn((el: HTMLElement) => {
      const btn = document.createElement("button");
      btn.textContent = "Sign in with Google";
      el.appendChild(btn);
    });
    window.google = {
      accounts: {
        id: {
          initialize: initializeSpy,
          renderButton: renderButtonSpy,
          disableAutoSelect,
        },
      },
    };

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        const authHeader = new Headers(init?.headers || {}).get("Authorization") || "";
        if (url.includes("/api/auth/config")) {
          return new Response(
            JSON.stringify({
              environment: "cloud",
              google_client_id: "test-client.apps.googleusercontent.com",
              allow_local_dev_bypass: false,
              auth_required: true,
              public_url: "https://example.com",
              default_profile: "cloud",
            }),
            { status: 200 },
          );
        }
        if (authHeader === "Bearer valid-owner-jwt" && url.includes("/api/auth/me")) {
          return new Response(
            JSON.stringify({
              email: "coach@example.com",
              name: "Jordan Silva",
              picture: "https://lh3.googleusercontent.com/a/owner-avatar",
              auth_mode: "google_id_token",
            }),
            { status: 200 },
          );
        }
        if (authHeader === "Bearer valid-owner-jwt" && url.includes("/api/matches")) {
          return new Response(
            JSON.stringify({
              default_match_id: "mc9_semifinal",
              matches: MOCK_MATCHES,
            }),
            { status: 200 },
          );
        }
        if (authHeader === "Bearer outsider-jwt" && url.includes("/api/auth/me")) {
          return new Response(
            JSON.stringify({
              detail: "Account 'outsider@gmail.com' is outside the authorized RollMetrics allowlist.",
            }),
            { status: 403 },
          );
        }
        return new Response(JSON.stringify({ detail: "Unauthorized" }), { status: 401 });
      }),
    );

    render(<App />);

    // 1) Public Cloud Landing Page + Google Sign-In
    await waitFor(() => {
      expect(screen.getByTestId("cloud-signin-gate")).toBeInTheDocument();
      expect(screen.getByText("Sign in with Google")).toBeInTheDocument();
      expect(initializeSpy).toHaveBeenCalledTimes(1);
    });
    expect(screen.getByAltText("RollMetrics mark")).toHaveAttribute("src", "/logo-mark.svg");
    expect(screen.getAllByText("RollMetrics").length).toBeGreaterThanOrEqual(1);
    expect(screen.queryByPlaceholderText("Google ID token")).not.toBeInTheDocument();
    expect(screen.queryByText(/authorized Google account/i)).not.toBeInTheDocument();
    expect(screen.queryByText("Match Calls")).not.toBeInTheDocument();

    // Concise landing page with GitHub link and Sebastian demo login
    expect(screen.getByTestId("landing-github-cta")).toHaveAttribute(
      "href",
      "https://github.com/rollmetrics/rollmetrics",
    );
    expect(screen.getByTestId("demo-login-btn")).toBeInTheDocument();

    // Public /privacy and /terms accessible without sign-in (#147, #165)
    fireEvent.click(screen.getByRole("button", { name: "Privacy" }));
    const privacyText = screen.getByTestId("privacy-page").textContent || "";
    expect(privacyText).toContain("Privacy Policy");
    expect(privacyText).toContain("we never sell your data");
    for (const forbidden of ["coach@example.com", "Caio Terra", "CTA", "Ollama", "Google", "Gemini"]) {
      expect(privacyText).not.toContain(forbidden);
    }
    fireEvent.click(screen.getByRole("button", { name: "Terms" }));
    const termsText = screen.getByTestId("terms-page").textContent || "";
    expect(termsText).toContain("Terms of Service");
    expect(termsText).toContain("provided as-is without warranties");
    for (const forbidden of ["coach@example.com", "Caio Terra", "CTA", "Ollama", "Google", "Gemini"]) {
      expect(termsText).not.toContain(forbidden);
    }
    fireEvent.click(screen.getByTestId("legal-back-btn"));
    expect(screen.getByTestId("cloud-signin-gate")).toBeInTheDocument();

    // Non-allowlisted 403 account shows exact quiet 1-liner: "This account doesn't have access."
    gisHolder.cb?.({ credential: "outsider-jwt" });
    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent("This account doesn't have access.");
    });

    // 2) Complete Google Sign-In -> signed-in avatar + name top-right + Sign Out button
    expect(gisHolder.cb).toBeDefined();
    gisHolder.cb?.({ credential: "valid-owner-jwt" });

    await waitFor(() => {
      expect(screen.getByTestId("home-film-study")).toBeInTheDocument();
    });
    expect(window.location.pathname).toBe("/me");
    const profileBtn = screen.getByTestId("user-profile");
    expect(profileBtn).toHaveTextContent("Jordan Silva");
    expect(profileBtn.querySelector("img.user-avatar")).toHaveAttribute(
      "src",
      "https://lh3.googleusercontent.com/a/owner-avatar",
    );

    // 3) Click Sign Out -> clears session, calls disableAutoSelect, returns cleanly to Cloud Sign-In gate at /
    fireEvent.click(screen.getByTestId("topbar-signout"));
    expect(disableAutoSelect).toHaveBeenCalledTimes(1);
    expect(window.location.pathname).toBe("/");
    await waitFor(() => {
      expect(screen.getByTestId("cloud-signin-gate")).toBeInTheDocument();
    });
    expect(screen.queryByLabelText("Match Calls")).not.toBeInTheDocument();
    expect(screen.getByText("Sign in with Google")).toBeInTheDocument();
    delete window.google;
  });

  it("simulates live camera from match video over /ws/live with canvas capture and HUD updates", async () => {
    const sentPayloads: Array<Record<string, unknown>> = [];
    const wsHolder: { current?: MockWebSocket } = {};

    class MockWebSocket {
      static OPEN = 1;
      url: string;
      readyState = 1;
      onopen: (() => void) | null = null;
      onmessage: ((e: { data: string }) => void) | null = null;
      onclose: (() => void) | null = null;
      close = vi.fn(() => {
        this.readyState = 3;
        this.onclose?.();
      });
      constructor(url: string) {
        this.url = url;
        wsHolder.current = this;
        window.setTimeout(() => this.onopen?.(), 0);
      }
      send(raw: string) {
        sentPayloads.push(JSON.parse(raw) as Record<string, unknown>);
      }
    }

    vi.stubGlobal("WebSocket", MockWebSocket);
    const drawImageSpy = vi.fn();
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue({
      drawImage: drawImageSpy,
    } as unknown as CanvasRenderingContext2D);
    vi.spyOn(HTMLCanvasElement.prototype, "toDataURL").mockReturnValue(
      "data:image/jpeg;base64,QUJDRA==",
    );
    vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue();
    vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => {});

    const { container } = render(<App />);
    await waitFor(() => {
      expect(screen.getByTestId("row-athlete-a")).toHaveTextContent("Jordan Silva");
    });

    // Verify iOS poster + playsInline + webkit-playsinline + center Play overlay (no crossOrigin breaking iOS Range) (#108, #114)
    const videoEl = container.querySelector("video") as HTMLVideoElement & {
      webkitEnterFullscreen?: () => void;
    };
    expect(videoEl).toHaveAttribute("poster", "/api/matches/mc9_semifinal/poster");
    expect(videoEl).not.toHaveAttribute("crossorigin");
    expect(videoEl).toHaveAttribute("webkit-playsinline", "true");
    expect(screen.getByLabelText("Start playback")).toBeInTheDocument();

    // Verify iOS NotAllowedError -> muted retry fallback & webkitEnterFullscreen fallback (#114)
    const playMock = vi
      .spyOn(HTMLMediaElement.prototype, "play")
      .mockRejectedValueOnce(new DOMException("NotAllowedError", "NotAllowedError"))
      .mockResolvedValue();
    fireEvent.click(screen.getByLabelText("Play video"));
    await waitFor(() => {
      expect(playMock).toHaveBeenCalledTimes(2);
    });
    expect(videoEl.muted).toBe(true);

    const webkitFsSpy = vi.fn();
    videoEl.webkitEnterFullscreen = webkitFsSpy;
    fireEvent.click(screen.getByLabelText("Toggle fullscreen"));
    expect(webkitFsSpy).toHaveBeenCalledTimes(1);
    delete videoEl.webkitEnterFullscreen;

    // Open unified + Add Match modal -> Live Camera tab -> launch Simulate Live from Match Video (#106, #232)
    fireEvent.click(screen.getByRole("button", { name: /Analyze or Live Camera/i }));
    fireEvent.click(screen.getByRole("tab", { name: "Live Camera" }));
    fireEvent.click(screen.getByText("Simulate Live from Match Video"));

    await waitFor(() => {
      expect(screen.getByTestId("live-sim-badge")).toHaveTextContent("LIVE SIM");
    });
    expect(wsHolder.current?.url).toContain("/ws/live");

    // Wait for init + first 1.5s interval canvas frame capture
    await waitFor(
      () => {
        expect(sentPayloads.some((p) => p.type === "init")).toBe(true);
        expect(sentPayloads.some((p) => p.type === "frame" && p.image_b64 === "QUJDRA==")).toBe(true);
      },
      { timeout: 3000 },
    );
    expect(drawImageSpy).toHaveBeenCalled();

    // Stream back a live WebSocket HUD snapshot with +4 Mount, 3.0s CONTROL, and latency telemetry (#107)
    wsHolder.current?.onmessage?.({
      data: JSON.stringify({
        type: "hud",
        latency_ms: 2400,
        model_id: "gemma4:e2b-it-q4_K_M",
        active_stabilization: { kind: "mount", held_sec: 1.8 },
        scoreboard: {
          current_position: "Mount",
          athlete_a: { points: 4, advantages: 0, penalties: 0 },
          athlete_b: { points: 0, advantages: 0, penalties: 0 },
          ended: false,
          timeline: [
            {
              event_id: "live-1",
              timestamp_sec: 32.0,
              match_clock_str: "04:28",
              actor: "A",
              raw_kind: "mount",
              awarded_points: 4,
              position_after: "Mount",
              rule_article: "IBJJF Art. 4.4",
            },
          ],
        },
      }),
    });

    await waitFor(() => {
      expect(screen.getByTestId("pts-a")).toHaveTextContent("4");
    });
    expect(screen.getByText("3.0s CONTROL · 1.8s")).toBeInTheDocument();
    expect(screen.getByTestId("live-telemetry-strip")).toHaveTextContent(
      "Live scoring active",
    );
    expect(screen.getByLabelText("Match Moments")).toHaveTextContent("Mount");

    // Stop Live closes WebSocket cleanly and restores normal mode
    fireEvent.click(screen.getByTestId("stop-live-btn"));
    expect(wsHolder.current?.close).toHaveBeenCalled();
    expect(screen.queryByTestId("live-sim-badge")).not.toBeInTheDocument();
  });

  it("parses and embeds YouTube, hosted MP4, and doc links on-page across Coach Tab and Overview Home (#215)", async () => {
    expect(parseTimestampParam("90")).toBe(90);
    expect(parseTimestampParam("1m30s")).toBe(90);
    expect(parseTimestampParam("1h2m3s")).toBe(3723);
    expect(parseTimestampParam("bad")).toBe(0);
    expect(parseTimestampParam(null)).toBe(0);

    expect(parseReferenceMedia("https://youtu.be/dQw4w9WgXcQ?t=45")).toMatchObject({
      kind: "youtube",
      embedUrl: "https://www.youtube-nocookie.com/embed/dQw4w9WgXcQ?rel=0&modestbranding=1&start=45",
      startSec: 45,
    });
    expect(parseReferenceMedia("https://www.youtube.com/shorts/abcdefghijk")).toMatchObject({
      kind: "youtube",
      embedUrl: "https://www.youtube-nocookie.com/embed/abcdefghijk?rel=0&modestbranding=1",
    });
    expect(parseReferenceMedia("/api/academies/me/video/clip.mp4", 12)).toMatchObject({
      kind: "video",
      videoUrl: "/api/academies/me/video/clip.mp4",
      startSec: 12,
    });
    expect(parseReferenceMedia("https://ibjjf.com/books-videos")).toMatchObject({
      kind: "link",
      originalUrl: "https://ibjjf.com/books-videos",
    });
    expect(parseReferenceMedia("")).toMatchObject({ kind: "link", originalUrl: "" });

    // Direct HTML5 video embed seeks to startSec on loadedmetadata
    const { unmount } = render(
      <EmbeddedReferenceVideo
        url="/api/academies/me/clip.mp4"
        title="Academy Clip"
        startSec={15}
        resolveVideoUrl={(u) => `${u}?token=abc`}
        testId="direct-mp4-embed"
      />,
    );
    const vidEl = screen.getByTestId("direct-mp4-embed").querySelector("video") as HTMLVideoElement;
    expect(vidEl).toHaveAttribute("src", "/api/academies/me/clip.mp4?token=abc");
    fireEvent.loadedMetadata(vidEl);
    expect(vidEl.currentTime).toBe(15);
    unmount();

    // Non-video link renders fallback anchor
    const { unmount: unmountLink } = render(
      <EmbeddedReferenceVideo
        url="https://ibjjf.com/books-videos"
        title="IBJJF Docs"
        testId="doc-link-embed"
      />,
    );
    expect(screen.getByTestId("doc-link-embed")).toHaveTextContent("IBJJF Docs");
    unmountLink();

    // Verify Coach Tab inline embed + Overview Home Gameplan & Film Study Scouting modals
    render(<App />);
    await waitFor(() => {
      expect(screen.getByTestId("row-athlete-a")).toHaveTextContent("Jordan Silva");
    });

    // Inline Match Coaching Summary video expand
    fireEvent.click(screen.getByTestId("moments-coach-toggle"));
    const coachBtn = screen.getByTestId("coach-video-btn-jordan-silva-0");
    fireEvent.click(coachBtn);
    expect(screen.getByTestId("coach-video-embed-jordan-silva-0")).toBeInTheDocument();
    fireEvent.click(coachBtn);
    expect(screen.queryByTestId("coach-video-embed-jordan-silva-0")).not.toBeInTheDocument();

    // Overview Home -> Watch Next suggestion opens shared reference-video-modal and records watch history
    fireEvent.click(screen.getByTestId("brand-home-btn"));
    await waitFor(() => {
      expect(screen.getByTestId("overview-home")).toBeInTheDocument();
    });
    fireEvent.click(screen.getByTestId("watch-next-video-btn-0"));
    expect(screen.getByTestId("reference-video-modal")).toBeInTheDocument();
    expect(screen.getByTestId("reference-modal-video")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("close-reference-modal-btn"));
    expect(screen.queryByTestId("reference-video-modal")).not.toBeInTheDocument();

    // Film Study Scouting Card -> opens shared reference-video-modal
    fireEvent.click(screen.getByTestId("film-study-filter-caio-terra"));
    await waitFor(() => {
      expect(screen.getByTestId("film-study-scouting-card")).toBeInTheDocument();
    });
    fireEvent.click(screen.getByTestId("scouting-video-btn-0"));
    expect(screen.getByTestId("reference-video-modal")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("close-reference-modal-btn"));
    expect(screen.queryByTestId("reference-video-modal")).not.toBeInTheDocument();
  });

  it("exercises v0.3.0 inline moment editing, share revoke, upload ruleset/trim/tap-to-identify, auto-tag, export zip, and team coach roster", async () => {
    render(<App />);
    await waitFor(() => {
      expect(screen.getByTestId("row-athlete-a")).toHaveTextContent("Jordan Silva");
    });

    // 1. Share + Revoke Share link
    fireEvent.click(screen.getByTestId("share-match-btn"));
    await waitFor(() => {
      expect(screen.getByTestId("revoke-share-btn")).toBeInTheDocument();
    });
    fireEvent.click(screen.getByTestId("revoke-share-btn"));
    await waitFor(() => {
      expect(screen.queryByTestId("revoke-share-btn")).not.toBeInTheDocument();
    });

    // 2. Moment Feedback (Feedback -> note -> Submit -> Feedback saved, plus Cancel)
    expect(screen.queryByTestId("add-moment-btn")).not.toBeInTheDocument();
    expect(screen.queryByTestId("film-ruleset-select")).not.toBeInTheDocument();
    expect(screen.queryByTestId("match-ruleset-pill")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("moment-feedback-btn"));
    expect(screen.getByTestId("moment-feedback-form")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(screen.queryByTestId("moment-feedback-form")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("moment-feedback-btn"));
    fireEvent.change(screen.getByLabelText("Moment Feedback Note"), {
      target: { value: "Check pass timing" },
    });
    fireEvent.click(screen.getByTestId("submit-feedback-btn"));
    await waitFor(() => {
      expect(screen.getByTestId("moment-feedback-saved")).toHaveTextContent("Feedback saved");
    });

    // 3. Settings modal -> No Export Data (.zip) link & View-as-User hides CTA option
    fireEvent.click(screen.getByTestId("user-profile"));
    await waitFor(() => {
      expect(screen.getByTestId("athlete-profile-section")).toBeInTheDocument();
    });
    expect(screen.queryByTestId("export-data-zip-link")).not.toBeInTheDocument();
    expect(screen.queryByTestId("academy-library-section")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("toggle-preview-user-btn"));
    const currSelect = screen.getByTestId("profile-curriculum-select") as HTMLSelectElement;
    expect(Array.from(currSelect.options).map((o) => o.value)).toEqual(["osjj-roadmap"]);
    fireEvent.click(screen.getByTestId("toggle-preview-user-btn"));
    fireEvent.click(screen.getByRole("button", { name: "Close" }));

    // 4. Overview Home -> Longitudinal Progress Strip + Upload Modal (Ruleset + bucket-aware labels) + Player Tap-to-Identify
    fireEvent.click(screen.getByTestId("brand-home-btn"));
    await waitFor(() => {
      expect(screen.getByTestId("longitudinal-progress-strip")).toBeInTheDocument();
      expect(screen.queryByTestId("team-coach-roster")).not.toBeInTheDocument();
    });

    fireEvent.click(screen.getByTestId("open-upload-modal-btn"));
    // Match metadata fields stay hidden until an upload or link import starts
    expect(screen.queryByTestId("upload-details-form")).not.toBeInTheDocument();
    expect(screen.queryByTestId("upload-ruleset-select")).not.toBeInTheDocument();
    // Switch to Live Camera tab and verify ADCC live ruleset selector
    fireEvent.click(screen.getByRole("tab", { name: "Live Camera" }));
    const liveRulesetSelect = screen.getByTestId("live-ruleset-select") as HTMLSelectElement;
    fireEvent.change(liveRulesetSelect, { target: { value: "adcc" } });
    expect(liveRulesetSelect.value).toBe("adcc");
    fireEvent.click(screen.getByRole("button", { name: "Close" }));

    // Resizable right-hand Moments panel handle on desktop (#233) + read-only ruleset pill (#267) + no Pin A/B (#291)
    fireEvent.click(screen.getByTestId("home-match-mc9_semifinal"));
    await waitFor(() => {
      expect(screen.getByTestId("rail-resize-handle")).toBeInTheDocument();
      expect(screen.queryByTestId("match-ruleset-pill")).not.toBeInTheDocument();
    });
    expect(screen.queryByTestId("tap-to-identify-toggle")).not.toBeInTheDocument();
    const resizeHandle = screen.getByTestId("rail-resize-handle");
    fireEvent.pointerDown(resizeHandle, { clientX: 800 });
    fireEvent(window, new MouseEvent("pointermove", { clientX: 740 }));
    fireEvent(window, new MouseEvent("pointerup"));
  }, 15000);

  it("prevents ghost LandingPage mount during auth boot, caches /api/bootstrap with ETag 304 SWR, dedupes Encyclopedia Vault, and lazy-loads Reel modal", async () => {
    const lsMap = new Map<string, string>();
    vi.stubGlobal("localStorage", {
      getItem: (k: string) => lsMap.get(k) ?? null,
      setItem: (k: string, v: string) => {
        lsMap.set(k, v);
      },
      removeItem: (k: string) => {
        lsMap.delete(k);
      },
    });

    let resolveBootstrap: (() => void) | null = null;
    let bootstrapCalls = 0;
    let vaultStatsCalls = 0;
    let vaultMatchesCalls = 0;
    let keyframeCalls = 0;

    setStoredToken("owner-session-jwt");
    window.history.pushState({}, "", "/me");

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        const hdrs = new Headers(init?.headers || {});
        if (url.includes("/keyframe")) {
          keyframeCalls += 1;
          return new Response("", { status: 200 });
        }
        if (url.includes("/api/auth/config")) {
          return new Response(
            JSON.stringify({
              environment: "cloud",
              google_client_id: "cloud-cid.apps.googleusercontent.com",
              allow_local_dev_bypass: false,
              auth_required: true,
              public_url: "https://rollmetrics.ca",
              default_profile: "cloud",
              app_version: "0.1.0",
              build_sha: "iter100",
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/bootstrap")) {
          bootstrapCalls += 1;
          if (hdrs.get("If-None-Match") === 'W/"boot-v1"') {
            return new Response(null, { status: 304 });
          }
          await new Promise<void>((r) => {
            resolveBootstrap = r;
          });
          return new Response(
            JSON.stringify({
              user: {
                email: "coach@example.com",
                name: "Coach Athlete",
                picture: "",
                auth_mode: "session_jwt",
                role: "admin",
                is_admin: true,
                academy_id: "cta",
                academy_name: "Private Academy Curriculum",
              },
              default_match_id: "mc9_semifinal",
              matches: MOCK_MATCHES,
              personal_summary: {
                user_email: "coach@example.com",
                match_count: 1,
                record: { wins: 1, losses: 0, draws: 0, subs: 1, decisions: 0, label: "1-0 (1 SUB)" },
                points_scored: 0,
                points_allowed: 0,
                recurring_positions: ["Closed Guard"],
                summary_line: "1 match logged (1-0).",
                top_cta_priorities: [],
              },
            }),
            { status: 200, headers: { ETag: 'W/"boot-v1"' } },
          );
        }
        if (url.includes("/api/admin/overview")) {
          return new Response(
            JSON.stringify({
              environment: "cloud",
              app_version: "0.1.0",
              build_sha: "iter100",
              scoreboard_eval: { benchmark_id: "v1", evaluated_at: "", total_matches: 1, calibration: 1, heldout: 0, leakage_gate: "ok", splits: { calibration: [], heldout: [] } },
              knowledge_eval: { version: "v0.1.0", total_docs: 1, ibjjf_docs: 1, cta_docs: 0, suites: { ibjjf_rules: "1/1", match_timelines: "1/1", cta_recall_at_3: "1/1" } },
              users_and_usage: [{ email: "coach@example.com", name: "Coach Athlete", role: "admin", my_matches: 1, film_study: 1, uploaded_videos: 0, analyses_run: 1, live_sessions: 0, last_seen: "now" }],
              teams: [],
              curricula: [],
              rulesets: [],
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/admin/encyclopedia/stats")) {
          vaultStatsCalls += 1;
          return new Response(
            JSON.stringify({
              available: true,
              total_videos: 10,
              total_matches: 25,
              gcs_ingested_raw: 12,
              gcs_ingested_masked: 10,
              gcs_segmented: 8,
              ocr_labels: 6,
              annotated_matches: 4,
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/admin/encyclopedia/matches/vault-1") && init?.method === "PATCH") {
          return new Response(JSON.stringify({ match_id: "vault-1" }), { status: 200 });
        }
        if (url.includes("/api/admin/encyclopedia/matches")) {
          vaultMatchesCalls += 1;
          return new Response(
            JSON.stringify({
              count: 1,
              items: [
                {
                  match_id: "vault-1",
                  video_id: "vid1",
                  url: "https://youtube.com/watch?v=abc",
                  start_sec: 0,
                  end_sec: 300,
                  duration_sec: 300,
                  athlete_a: "Alpha",
                  athlete_b: "Beta",
                  event_name: "Worlds",
                  event_year: 2024,
                  belt: "black",
                  uniform: "gi",
                  source: "IBJJF",
                  footage_type: "broadcast_scoreboard",
                  tier: 1,
                  gcs_raw_uri: "gs://vault/raw.mp4",
                  gcs_masked_uri: "gs://vault/mask.mp4",
                  gcs_segmented_uri: "gs://vault/seg.mp4",
                  gcs_annotation_uri: "",
                  active_bout_start_sec: 10,
                  active_bout_end_sec: 280,
                  crop_box_json: "[0,0,100,100]",
                  tags: "sweep,armbar",
                  notes: "clean bout",
                  title_raw: "Alpha vs Beta",
                  has_ocr: true,
                  ocr_winner: "A",
                  ocr_method: "PTS",
                  ocr_events: 3,
                  has_annotation: true,
                  annotation_summary: "Verified 4-layer sequence",
                },
              ],
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/media/highlight-reel/plan/")) {
          return new Response(
            JSON.stringify({
              match_id: "mc9_semifinal",
              athlete_a_name: "Jordan Silva",
              athlete_b_name: "Marco Reyes",
              total_duration_sec: 6,
              clips: [],
            }),
            { status: 200 },
          );
        }
        return new Response(JSON.stringify({ ok: true }), { status: 200 });
      }),
    );

    const { unmount } = render(<App />);

    // Wait a tick so /api/auth/config resolves while /api/bootstrap is still pending
    await new Promise((r) => setTimeout(r, 40));
    expect(screen.queryByTestId("cloud-signin-gate")).not.toBeInTheDocument();
    expect(screen.getByLabelText("Loading RollMetrics")).toBeInTheDocument();

    // Resolve /api/bootstrap -> transitions directly to /me with 0 keyframe prefetches
    expect(resolveBootstrap).not.toBeNull();
    resolveBootstrap!();
    await waitFor(() => {
      expect(screen.getByTestId("overview-home")).toBeInTheDocument();
    });
    expect(screen.getByTestId("athlete-profile-strip")).toHaveTextContent("1-0");
    expect(screen.queryByTestId("watch-next-section")).not.toBeInTheDocument();
    expect(keyframeCalls).toBe(0);
    unmount();

    // Warm reload on /me paints synchronously from localStorage SWR cache and hits 304 ETag
    const { unmount: unmountWarm } = render(<App />);
    expect(screen.getByTestId("home-my-matches")).toHaveTextContent("Silva vs. Reyes");
    await waitFor(() => {
      expect(bootstrapCalls).toBe(2);
    });

    // Navigate to /admin -> EncyclopediaVaultPanel fires stats & matches strictly once on mount
    window.history.pushState({}, "", "/admin");
    fireEvent(window, new PopStateEvent("popstate"));
    await waitFor(() => {
      expect(screen.getByTestId("admin-encyclopedia-table")).toHaveTextContent("Alpha vs Beta");
    });
    expect(vaultStatsCalls).toBe(1);
    expect(vaultMatchesCalls).toBe(1);

    // Edit & save metadata row in EncyclopediaVaultPanel -> refreshes cleanly
    fireEvent.click(screen.getByRole("button", { name: "Edit" }));
    fireEvent.change(screen.getByPlaceholderText("tags (comma separated)"), {
      target: { value: "sweep,updated" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => {
      expect(vaultMatchesCalls).toBe(2);
    });

    // Return to player, verify keyframes stay gated until video loadedData, and open lazy HighlightReelModal
    fireEvent.click(screen.getByTestId("admin-back-btn"));
    await waitFor(() => {
      expect(screen.getByTestId("rail-tab-reel")).toBeInTheDocument();
    });
    expect(keyframeCalls).toBe(0);
    const playerVideo = document.querySelector(".video-frame video") as HTMLVideoElement;
    fireEvent.loadedData(playerVideo);
    fireEvent.click(screen.getByTestId("rail-tab-reel"));
    await waitFor(() => {
      expect(screen.getByTestId("open-highlight-reel-btn")).toBeInTheDocument();
    });
    fireEvent.click(screen.getByTestId("open-highlight-reel-btn"));
    await waitFor(() => {
      expect(screen.getByTestId("highlight-reel-modal")).toBeInTheDocument();
    });
    fireEvent.click(screen.getByTestId("close-highlight-reel-btn"));

    unmountWarm();
    setStoredToken("");

    // Logged-out / with has_session: false skips /api/auth/me completely (zero 401 console errors)
    let authMeProbes = 0;
    window.history.pushState({}, "", "/");
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/api/auth/config")) {
          return new Response(
            JSON.stringify({
              environment: "cloud",
              google_client_id: "cloud-cid.apps.googleusercontent.com",
              allow_local_dev_bypass: false,
              has_session: false,
              auth_required: true,
              public_url: "https://rollmetrics.ca",
              default_profile: "cloud",
              app_version: "0.1.0",
              build_sha: "iter200",
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/auth/me")) {
          authMeProbes += 1;
          return new Response(JSON.stringify({ detail: "Unauthorized" }), { status: 401 });
        }
        return new Response(JSON.stringify({ ok: true }), { status: 200 });
      }),
    );

    const { unmount: unmountLoggedOut } = render(<App />);
    await waitFor(() => {
      expect(screen.getByTestId("cloud-signin-gate")).toBeInTheDocument();
    });
    expect(authMeProbes).toBe(0);
    expect(screen.getByRole("region", { name: "Sample match analysis output" })).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "White Gi" })).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "Blue Gi" })).toBeInTheDocument();
    const previewVid = document.querySelector('[data-testid="landing-video-preview"] video') as HTMLVideoElement;
    previewVid.play = vi.fn().mockResolvedValue(undefined);
    previewVid.pause = vi.fn();
    fireEvent.loadedMetadata(previewVid);
    fireEvent.timeUpdate(previewVid);
    fireEvent.click(previewVid);
    Object.defineProperty(previewVid, "paused", { value: false, configurable: true });
    Object.defineProperty(document, "hidden", { value: true, configurable: true });
    document.dispatchEvent(new Event("visibilitychange"));
    Object.defineProperty(document, "hidden", { value: false, configurable: true });
    fireEvent.click(previewVid);
    unmountLoggedOut();
  }, 15000);

  it("renders open-source IBJJF text curriculum references without CTA video timestamps or broken local links", async () => {
    expect(parseReferenceMedia("local://bjj-curricula/ibjjf-adult-gi/white/armbar", 122)).toMatchObject({
      kind: "text",
      startSec: 0,
    });

    const { unmount } = render(
      <EmbeddedReferenceVideo
        url="local://bjj-curricula/ibjjf-adult-gi/white/armbar"
        title="IBJJF Gi (White): Straight Armbar"
        excerpt="Climb high guard, pivot 90 degrees, and pinch knees."
        testId="ibjjf-text-ref"
      />,
    );
    const refEl = screen.getByTestId("ibjjf-text-ref");
    expect(refEl).toHaveAttribute("data-media-kind", "text");
    expect(refEl).toHaveTextContent("Climb high guard");
    expect(refEl).toHaveTextContent("IBJJF Gi Curriculum");
    expect(refEl.querySelector("iframe")).toBeNull();
    expect(refEl.querySelector("a")).toBeNull();
    unmount();

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/api/auth/config")) {
          return new Response(
            JSON.stringify({
              environment: "local",
              google_client_id: "",
              allow_local_dev_bypass: true,
              auth_required: false,
              public_url: "https://example.com",
              default_profile: "local",
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/auth/me")) {
          return new Response(
            JSON.stringify({
              email: "athlete@example.com",
              name: "Public Athlete",
              academy_id: "osjj-roadmap",
              academy_name: "Open Source Jiu-Jitsu & Roadmap",
              role: "member",
              is_admin: false,
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/matches")) {
          const openMatch: ShowcaseMatch = {
            ...MOCK_MATCHES[0],
            events: MOCK_MATCHES[0].events.map((ev) => ({
              ...ev,
              cta_url: "local://bjj-curricula/ibjjf-adult-gi/white/armbar",
              cta_info: {
                title: "IBJJF Gi (White): Closed Guard Armbar",
                excerpt: "Control cross-sleeve, pivot perpendicular, and clamp knees.",
                video_url: "",
                start_sec: 0,
                source_kind: "text",
                doc_url: "local://bjj-curricula/ibjjf-adult-gi/white/armbar",
              },
            })),
          };
          return new Response(
            JSON.stringify({ default_match_id: "mc9_semifinal", matches: [openMatch] }),
            { status: 200 },
          );
        }
        return new Response(JSON.stringify({}), { status: 200 });
      }),
    );

    render(<App />);
    await waitFor(() => {
      expect(screen.getByTestId("cta-peek-btn")).toBeInTheDocument();
    });
    const peekBtn = screen.getByTestId("cta-peek-btn");
    expect(peekBtn).toHaveTextContent("IBJJF Gi Curriculum");
    expect(peekBtn).not.toHaveTextContent("2:02");
    expect(peekBtn).not.toHaveTextContent("Open Source Jiu-Jitsu & Roadmap");
    fireEvent.click(peekBtn);
    expect(screen.getByTestId("cta-peek-box")).toHaveTextContent("IBJJF Gi (White): Closed Guard Armbar");
    expect(screen.getByTestId("cta-peek-video")).toHaveAttribute("data-media-kind", "text");
  });

  it("streams direct GCS signed video URLs, prefetches on match-card hover, and falls back to proxy on error", async () => {
    const directUrl = "https://storage.googleapis.com/rollmetrics-media-store/matches/mc9_semifinal.mp4?X-Goog-Signature=abc";
    const prefetchRanges: string[] = [];
    window.history.pushState({}, "", "/me");

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        const rawHeaders = init?.headers;
        const rangeVal =
          rawHeaders instanceof Headers
            ? rawHeaders.get("Range")
            : rawHeaders && typeof rawHeaders === "object"
              ? (rawHeaders as Record<string, string>).Range || (rawHeaders as Record<string, string>).range
              : "";
        if (rangeVal) {
          prefetchRanges.push(`${url}|${rangeVal}`);
          return new Response(new Uint8Array(16), { status: 206 });
        }
        if (url.includes("/api/auth/config")) {
          return new Response(
            JSON.stringify({
              environment: "local",
              google_client_id: "",
              allow_local_dev_bypass: true,
              auth_required: false,
              public_url: "https://rollmetrics.ca",
              default_profile: "cloud",
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/auth/me")) {
          return new Response(
            JSON.stringify({
              email: "coach@example.com",
              name: "Jordan Silva",
              role: "admin",
              is_admin: true,
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/matches")) {
          return new Response(
            JSON.stringify({
              default_match_id: "mc9_semifinal",
              matches: [
                { ...MOCK_MATCHES[0], direct_video_url: directUrl },
                { ...MOCK_MATCHES[1] },
              ],
            }),
            { status: 200 },
          );
        }
        return new Response(JSON.stringify({}), { status: 200 });
      }),
    );

    const { container } = render(<App />);
    await waitFor(() => {
      expect(screen.getByTestId("home-match-mc9_semifinal")).toBeInTheDocument();
      expect(document.querySelector('link[rel="preconnect"][href="https://storage.googleapis.com"]')).not.toBeNull();
    });

    // Hovering / pressing a match card prefetches the first 512 KiB range once
    const myCard = screen.getByTestId("home-match-mc9_semifinal");
    fireEvent.mouseOver(myCard);
    fireEvent.mouseOver(myCard);
    expect(prefetchRanges).toEqual([`${directUrl}|bytes=0-524287`]);

    // Hovering a Film Study card without direct_video_url prefetches the proxy endpoint
    const studyCard = screen.getByTestId("home-match-caio_vitor_2014");
    fireEvent.mouseOver(studyCard);
    expect(prefetchRanges.some((r) => r.includes("/api/matches/caio_vitor_2014/video|bytes=0-524287"))).toBe(true);

    // Clicking opens player directly against GCS signed URL with crossOrigin="anonymous"
    fireEvent.click(myCard);
    await waitFor(() => {
      const v = container.querySelector(".video-frame video");
      expect(v).toHaveAttribute("src", directUrl);
      expect(v).toHaveAttribute("crossorigin", "anonymous");
    });

    // Error on direct signed URL seamlessly falls back to /api/matches/{id}/video proxy
    fireEvent.error(container.querySelector(".video-frame video") as HTMLVideoElement);
    await waitFor(() => {
      const v = container.querySelector(".video-frame video");
      expect(v?.getAttribute("src")).toContain("/api/matches/mc9_semifinal/video");
      expect(v?.getAttribute("crossorigin")).toBeNull();
    });
  });

  it("renders a clean empty private library for a brand-new user with zero leaked matches", async () => {
    window.history.pushState({}, "", "/");
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/api/auth/config")) {
          return new Response(
            JSON.stringify({
              environment: "local",
              google_client_id: "",
              allow_local_dev_bypass: true,
              auth_required: false,
              public_url: "https://rollmetrics.ca",
              default_profile: "cloud",
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/auth/me")) {
          return new Response(
            JSON.stringify({
              email: "brandnew@example.com",
              name: "Brand New Grappler",
              role: "member",
              is_admin: false,
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/matches")) {
          return new Response(JSON.stringify({ default_match_id: "", matches: [] }), { status: 200 });
        }
        return new Response(JSON.stringify({}), { status: 200 });
      }),
    );

    render(<App />);
    await waitFor(() => {
      expect(screen.getByTestId("empty-my-matches")).toBeInTheDocument();
      expect(screen.getByTestId("empty-film-study")).toBeInTheDocument();
    });
    expect(screen.queryByTestId("home-match-mc9_semifinal")).not.toBeInTheDocument();
  });

  it("hides gi/metadata fields on import panel until uploading starts, applies mid-import edits, and embeds YouTube player", async () => {
    let resolveAnalyzeUrl!: (resp: Response) => void;
    const analyzeUrlPending = new Promise<Response>((resolve) => {
      resolveAnalyzeUrl = resolve;
    });
    const patchPayloads: Array<Record<string, unknown>> = [];

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        const method = (init?.method || "GET").toUpperCase();
        if (url.includes("/api/auth/config")) {
          return new Response(
            JSON.stringify({ auth_required: false, environment: "local", google_client_id: "" }),
            { status: 200 },
          );
        }
        if (url.includes("/api/auth/me")) {
          return new Response(
            JSON.stringify({
              email: "owner@example.com",
              name: "Alex",
              belt: "white",
              academy_id: "cta",
              academy_name: "Private Academy Curriculum",
              is_admin: true,
              is_owner: true,
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/matches/") && method === "PATCH") {
          const parsed = JSON.parse(String(init?.body || "{}")) as Record<string, unknown>;
          patchPayloads.push(parsed);
          return new Response(
            JSON.stringify({
              ok: true,
              match: {
                ...MOCK_MATCHES[0],
                id: "yt_roll_1",
                title: String(parsed.title || "May 6, 2019"),
                pill: String(parsed.title || "May 6, 2019"),
                belt: String(parsed.belt || "purple"),
                belt_label: "Purple Belt · No-Gi",
                video_url: "https://www.youtube.com/watch?v=R8atiz8c5qI",
              },
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/matches")) {
          return new Response(
            JSON.stringify({ default_match_id: "mc9_semifinal", matches: MOCK_MATCHES }),
            { status: 200 },
          );
        }
        if (url.includes("/api/system/status")) {
          return new Response(
            JSON.stringify({
              active_profile: "cloud",
              cloud_available: true,
              local_available: false,
              environment: "cloud",
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/analyze/url")) {
          return analyzeUrlPending;
        }
        return new Response(JSON.stringify({}), { status: 200 });
      }),
    );

    render(<App />);
    await waitFor(() => {
      expect(screen.getByTestId("topbar-add-match-btn")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByTestId("topbar-add-match-btn"));
    expect(screen.getByTestId("upload-match-modal")).toBeInTheDocument();
    expect(screen.queryByTestId("upload-details-form")).not.toBeInTheDocument();
    expect(screen.queryByLabelText("Uniform")).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("tab", { name: "Link (Drive / URL)" }));
    expect(screen.queryByTestId("upload-details-form")).not.toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("Google Drive Video URL"), {
      target: { value: "https://youtu.be/R8atiz8c5qI?si=adJxs2PUABDEAk8b" },
    });
    fireEvent.click(screen.getByTestId("import-drive-btn"));

    await waitFor(() => {
      expect(screen.getByTestId("upload-bg-banner")).toBeInTheDocument();
    });
    expect(screen.queryByTestId("upload-details-form")).not.toBeInTheDocument();
    expect(screen.queryByLabelText("Athlete A Gi")).not.toBeInTheDocument();

    resolveAnalyzeUrl(
      new Response(
        JSON.stringify({
          match: {
            ...MOCK_MATCHES[0],
            id: "yt_roll_1",
            title: "May 6, 2019",
            pill: "May 6, 2019",
            video_url: "https://www.youtube.com/watch?v=R8atiz8c5qI",
          },
          video_url: "https://www.youtube.com/watch?v=R8atiz8c5qI",
        }),
        { status: 200 },
      ),
    );

    await waitFor(() => {
      expect(screen.queryByTestId("upload-match-modal")).not.toBeInTheDocument();
      expect(screen.getByTestId("match-youtube-player")).toBeInTheDocument();
    });
    expect(screen.getByTestId("match-youtube-player")).toHaveAttribute(
      "src",
      expect.stringContaining("youtube-nocookie.com/embed/R8atiz8c5qI"),
    );
    expect(patchPayloads.length).toBe(0);
  });

  it("shows clear error message and Share Feedback button that submits bug report automatically", async () => {
    const bugPayloads: Array<Record<string, unknown>> = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.includes("/api/auth/config")) {
          return new Response(
            JSON.stringify({ auth_required: false, environment: "local", google_client_id: "" }),
            { status: 200 },
          );
        }
        if (url.includes("/api/auth/me")) {
          return new Response(
            JSON.stringify({
              email: "owner@example.com",
              name: "Alex",
              belt: "white",
              academy_id: "cta",
              academy_name: "Private Academy Curriculum",
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/matches")) {
          return new Response(
            JSON.stringify({ default_match_id: "mc9_semifinal", matches: MOCK_MATCHES }),
            { status: 200 },
          );
        }
        if (url.includes("/api/analyze/url")) {
          return new Response(
            JSON.stringify({
              detail:
                "AI video analysis is temporarily unavailable right now. Please try again shortly or share feedback so we can fix it.",
            }),
            { status: 503, headers: { "X-RollMetrics-Error-Id": "err_test123456" } },
          );
        }
        if (url.includes("/api/feedback/bug-report")) {
          bugPayloads.push(JSON.parse(String(init?.body || "{}")) as Record<string, unknown>);
          return new Response(
            JSON.stringify({ ok: true, report_id: "bug_1", delivery: "smtp" }),
            { status: 200 },
          );
        }
        return new Response(JSON.stringify({}), { status: 200 });
      }),
    );

    render(<App />);
    await waitFor(() => {
      expect(screen.getByTestId("topbar-add-match-btn")).toBeInTheDocument();
    });
    fireEvent.click(screen.getByTestId("topbar-add-match-btn"));
    fireEvent.click(screen.getByRole("tab", { name: "Link (Drive / URL)" }));
    fireEvent.change(screen.getByLabelText("Google Drive Video URL"), {
      target: { value: "https://youtu.be/R8atiz8c5qI" },
    });
    fireEvent.click(screen.getByTestId("import-drive-btn"));

    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent("temporarily unavailable");
      expect(screen.getByTestId("share-feedback-btn")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByTestId("share-feedback-btn"));
    await waitFor(() => {
      expect(screen.getByTestId("share-feedback-sent")).toHaveTextContent("Feedback sent");
    });
    expect(bugPayloads).toHaveLength(1);
    expect(bugPayloads[0]).toMatchObject({
      error_id: "err_test123456",
    });
  });

  it("streams live XHR upload progress with top progress bar and sends rich diagnostics on XHR failure", async () => {
    const bugPayloads: Array<Record<string, unknown>> = [];
    let xhrMode: "success" | "error" = "error";
    const origXhr = globalThis.XMLHttpRequest;

    class FakeXHR {
      status = 0;
      readyState = 4;
      responseText = "";
      upload: { onprogress?: (ev: { lengthComputable: boolean; loaded: number; total: number }) => void } = {};
      onload?: () => void;
      onerror?: () => void;
      onabort?: () => void;
      headers: Record<string, string> = {};
      open(_method: string, _url: string) {}
      setRequestHeader(k: string, v: string) {
        this.headers[k] = v;
      }
      send(_file: File) {
        this.upload.onprogress?.({ lengthComputable: true, loaded: 5 * 1024 * 1024, total: 10 * 1024 * 1024 });
        if (xhrMode === "error") {
          this.status = 0;
          this.onerror?.();
        } else {
          this.status = 200;
          this.onload?.();
        }
      }
    }

    (window as unknown as { __RM_USE_XHR_IN_TEST__?: boolean }).__RM_USE_XHR_IN_TEST__ = true;
    vi.stubGlobal("XMLHttpRequest", FakeXHR);
    const origFetch = globalThis.fetch;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.includes("/api/uploads/init")) {
          return new Response(
            JSON.stringify({
              upload_id: "upl_xhr_test1",
              upload_strategy: "gcs_signed_put",
              upload_url: "https://storage.googleapis.com/rollmetrics-media-store/uploads/test.mov?sig=1",
              headers: { "Content-Type": "video/quicktime" },
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/uploads/complete")) {
          return new Response(
            JSON.stringify({
              upload_id: "upl_xhr_test1",
              status: "completed",
              match: {
                id: "custom_xhr_ok",
                pill: "Silva vs. Test",
                title: "XHR Upload Match",
                belt: "white",
                belt_label: "White Belt · Gi",
                bucket: "film_study",
                regulation_sec: 300,
                video_duration_sec: 120,
                video_start_sec: 0,
                video_end_sec: 120,
                athlete_a: { name: "Jordan Silva", belt: "white", gi: "white" },
                athlete_b: { name: "Opponent", belt: "white", gi: "blue" },
                winner: "A",
                win_label: "SUB",
                events: [],
              },
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/feedback/bug-report")) {
          bugPayloads.push(JSON.parse(String(init?.body || "{}")) as Record<string, unknown>);
          return new Response(JSON.stringify({ ok: true, report_id: "bug_xhr_1", delivery: "smtp" }), {
            status: 200,
          });
        }
        return origFetch(input, init);
      }),
    );

    try {
      render(<App />);
      await waitFor(() => {
        expect(screen.getByTestId("topbar-add-match-btn")).toBeInTheDocument();
      });
      fireEvent.click(screen.getByTestId("topbar-add-match-btn"));

      // 1) Simulate iOS XHR upload interruption -> verify actionable error + rich bug report payload
      const badFile = new File([new Uint8Array(1024)], "iphone_roll.mov", { type: "video/quicktime" });
      Object.defineProperty(badFile, "size", { value: 10 * 1024 * 1024 });
      fireEvent.change(screen.getByTestId("camera-roll-file-input"), { target: { files: [badFile] } });

      await waitFor(() => {
        expect(screen.getByRole("alert")).toHaveTextContent("Upload interrupted");
      });
      fireEvent.click(screen.getByTestId("share-feedback-btn"));
      await waitFor(() => {
        expect(screen.getByTestId("share-feedback-sent")).toHaveTextContent("Feedback sent");
      });

      expect(bugPayloads).toHaveLength(1);
      const ctx = bugPayloads[0].context as Record<string, unknown>;
      expect(ctx.file_name).toBe("iphone_roll.mov");
      expect(ctx.file_type).toBe("video/quicktime");
      expect(ctx.file_size_mb).toBe(10);
      expect(ctx.upload_id).toBe("upl_xhr_test1");
      expect(ctx.upload_strategy).toBe("gcs_signed_put");
      expect(ctx.http_status).toBe(0);
      expect(Array.isArray(ctx.breadcrumbs)).toBe(true);
      expect((ctx.breadcrumbs as string[]).some((b) => b.includes("xhr.onerror"))).toBe(true);

      // 2) Simulate successful XHR upload -> completes and opens the newly uploaded match
      xhrMode = "success";
      fireEvent.change(screen.getByTestId("camera-roll-file-input"), { target: { files: [badFile] } });
      await waitFor(() => {
        expect(screen.queryByTestId("upload-match-modal")).not.toBeInTheDocument();
      });
    } finally {
      delete (window as unknown as { __RM_USE_XHR_IN_TEST__?: boolean }).__RM_USE_XHR_IN_TEST__;
      vi.stubGlobal("XMLHttpRequest", origXhr);
    }
  });

  it("shows ready highlight reel inline on match pages and shared links, and supports one-click inline creation", async () => {
    const origFetch = globalThis.fetch;
    const readyReel = {
      job_id: "cached_r1",
      match_id: "caio_vitor_2014",
      status: "completed" as const,
      progress: 100,
      stage: "Ready",
      cached: true,
      filename: "reel_caio_vitor_2014_abc.mp4",
      url: "/api/media/reels/reel_caio_vitor_2014_abc.mp4",
      download_url: "/api/media/reels/reel_caio_vitor_2014_abc.mp4?download=1",
      aspect_ratio: "9:16" as const,
      clip_count: 5,
      duration_sec: 44.5,
    };

    const writeTextSpy = vi.fn(async () => {});
    Object.defineProperty(navigator, "clipboard", {
      value: { writeText: writeTextSpy },
      configurable: true,
    });

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.includes("/api/bootstrap") || url.includes("/api/matches")) {
          const resp = await origFetch(input, init);
          if (resp.ok && !url.includes("/share")) {
            const payload = await resp.json();
            if (Array.isArray(payload.matches)) {
              payload.matches = payload.matches.map((m: { id: string }) =>
                m.id === "caio_vitor_2014"
                  ? { ...m, highlight_reel: readyReel }
                  : { ...m, highlight_reel: null },
              );
            }
            return new Response(JSON.stringify(payload), { status: 200 });
          }
          return resp;
        }
        if (url.includes("/api/media/highlight-reel") && init?.method === "POST") {
          return new Response(
            JSON.stringify({
              ...readyReel,
              job_id: "inline_made_1",
              match_id: "mc9_semifinal",
              filename: "reel_mc9_semifinal_new.mp4",
              url: "/api/media/reels/reel_mc9_semifinal_new.mp4",
              download_url: "/api/media/reels/reel_mc9_semifinal_new.mp4?download=1",
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/share/tok_reel_share")) {
          const base = await origFetch("/api/share/tok_share_abc", init);
          const payload = await base.json();
          payload.match.highlight_reel = {
            ...readyReel,
            url: "/api/share/tok_reel_share/reel",
            download_url: "/api/share/tok_reel_share/reel?download=1",
          };
          return new Response(JSON.stringify(payload), { status: 200 });
        }
        return origFetch(input, init);
      }),
    );

    try {
      window.history.pushState({}, "", "/m/caio_vitor_2014");
      const { unmount } = render(<App />);

      // 1. Ready highlight reel banner is visible immediately on Moments without clip-count clutter
      await waitFor(() => {
        expect(screen.getByTestId("inline-reel-banner")).toBeInTheDocument();
      });
      expect(screen.getByTestId("inline-reel-banner")).toHaveTextContent("Watch Highlight Reel");
      expect(screen.getByTestId("inline-reel-banner")).not.toHaveTextContent("5 clips");

      // 2. Clicking Watch opens the inline Reel tab with the ready video player
      fireEvent.click(screen.getByTestId("inline-reel-watch-btn"));
      await waitFor(() => {
        expect(screen.getByTestId("inline-reel-video")).toBeInTheDocument();
      });
      expect(screen.getByTestId("inline-reel-video")).toHaveAttribute(
        "src",
        "/api/media/reels/reel_caio_vitor_2014_abc.mp4",
      );
      expect(screen.getByTestId("inline-reel-download-btn")).toHaveAttribute(
        "download",
        "reel_caio_vitor_2014_abc.mp4",
      );

      // 3. Sharing while on Reel tab appends ?tab=reel so recipients land right on the reel
      fireEvent.click(screen.getByTestId("share-match-btn"));
      await waitFor(() => {
        expect(writeTextSpy).toHaveBeenCalledWith(expect.stringContaining("?tab=reel"));
      });

      // 4. Switch to a match without a reel yet and create one inline in a single click
      fireEvent.change(screen.getByLabelText("Match Selector"), { target: { value: "mc9_semifinal" } });
      await waitFor(() => {
        expect(screen.getByTestId("inline-reel-make-btn")).toBeInTheDocument();
      });
      fireEvent.click(screen.getByTestId("inline-reel-make-btn"));
      await waitFor(() => {
        expect(screen.getByTestId("inline-reel-video")).toHaveAttribute(
          "src",
          "/api/media/reels/reel_mc9_semifinal_new.mp4",
        );
      });
      unmount();

      // 5. Public shared link with ?tab=reel lands straight on the ready inline reel without login
      window.history.pushState({}, "", "/share/tok_reel_share?tab=reel");
      render(<App />);
      await waitFor(() => {
        expect(screen.getByTestId("inline-reel-video")).toBeInTheDocument();
      });
      expect(screen.getByTestId("inline-reel-video")).toHaveAttribute(
        "src",
        "/api/share/tok_reel_share/reel",
      );
      expect(screen.getByTestId("inline-reel-download-btn")).toHaveAttribute(
        "href",
        "/api/share/tok_reel_share/reel?download=1",
      );
      expect(screen.queryByTestId("open-highlight-reel-btn")).not.toBeInTheDocument();
    } finally {
      window.history.pushState({}, "", "/");
      vi.stubGlobal("fetch", origFetch);
    }
  });

  it("renders synchronized BJJ position ribbon, active pill, and clickable breakdown chips", async () => {
    const origFetch = globalThis.fetch;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.includes("/api/bootstrap") || url.includes("/api/matches")) {
          const resp = await origFetch(input, init);
          if (resp.ok && !url.includes("/share")) {
            const payload = await resp.json();
            if (Array.isArray(payload.matches)) {
              payload.matches = payload.matches.map((m: { id: string }) =>
                m.id === "caio_vitor_2014"
                  ? {
                      ...m,
                      position_segments: [
                        {
                          t_start: 0,
                          t_end: 60,
                          duration_sec: 60,
                          state: "standing",
                          label: "Standing",
                          category: "neutral",
                          dominant_side: "neutral",
                          confidence: 0.95,
                        },
                        {
                          t_start: 60,
                          t_end: 300,
                          duration_sec: 240,
                          state: "mount",
                          label: "Mount",
                          category: "dominant",
                          dominant_side: "A",
                          confidence: 0.92,
                        },
                      ],
                      position_summary: {
                        total_duration_sec: 300,
                        segment_count: 2,
                        dominant_position: "mount",
                        dominant_position_label: "Mount",
                        top_control_pct_a: 80,
                        top_control_pct_b: 0,
                        time_by_position: [
                          { state: "mount", label: "Mount", category: "dominant", duration_sec: 240, pct: 80 },
                          { state: "standing", label: "Standing", category: "neutral", duration_sec: 60, pct: 20 },
                        ],
                      },
                    }
                  : m,
              );
            }
            return new Response(JSON.stringify(payload), { status: 200 });
          }
          return resp;
        }
        return origFetch(input, init);
      }),
    );

    try {
      window.history.pushState({}, "", "/m/caio_vitor_2014");
      render(<App />);

      await waitFor(() => {
        expect(screen.getByTestId("scrubber-position-band")).toBeInTheDocument();
      });
      expect(screen.getByTestId("position-band-seg-0")).toBeInTheDocument();
      expect(screen.getByTestId("position-band-seg-1")).toBeInTheDocument();
      expect(screen.getByTestId("active-position-pill")).toHaveTextContent("Standing");

      fireEvent.click(screen.getByTestId("moments-coach-toggle"));
      await waitFor(() => {
        expect(screen.getByTestId("position-breakdown-strip")).toBeInTheDocument();
      });
      expect(screen.getByTestId("position-chip-mount")).toHaveTextContent("Mount");
      expect(screen.getByTestId("position-chip-mount")).toHaveTextContent("80%");

      fireEvent.click(screen.getByTestId("position-chip-mount"));
      await waitFor(() => {
        expect(screen.getByTestId("active-position-pill")).toHaveTextContent("Mount");
      });
    } finally {
      window.history.pushState({}, "", "/");
      vi.stubGlobal("fetch", origFetch);
    }
  });

  it("renders optional pre-upload Trim Start/End inputs inside Add Match modal", async () => {
    render(<App />);
    await waitFor(() => {
      expect(screen.getByRole("button", { name: /Analyze or Live Camera/i })).toBeInTheDocument();
    });
    fireEvent.click(screen.getByRole("button", { name: /Analyze or Live Camera/i }));
    await waitFor(() => {
      expect(screen.getByTestId("upload-trim-row")).toBeInTheDocument();
    });
    const startInput = screen.getByTestId("upload-trim-start") as HTMLInputElement;
    const endInput = screen.getByTestId("upload-trim-end") as HTMLInputElement;
    fireEvent.change(startInput, { target: { value: "0:45" } });
    fireEvent.change(endInput, { target: { value: "5:30" } });
    expect(startInput.value).toBe("0:45");
    expect(endInput.value).toBe("5:30");
  });
});

