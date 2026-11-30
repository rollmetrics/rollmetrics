import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { AnnotationStudioView } from "../views/AnnotationStudioView";

describe("AnnotationStudioView", () => {
  it("loads queue, bumps scores, auto-falls back to YouTube embed on remote error, and saves annotation", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.includes("/api/admin/annotations/queue")) {
        return new Response(
          JSON.stringify({
            queue: "matside",
            total: 2,
            completed: 0,
            items: [
              {
                match_id: "ibjjf--13g1yyFzRw",
                queue: "matside",
                title: "Alpha vs Beta",
                event_name: "IBJJF Open",
                belt: "purple",
                uniform: "nogi",
                youtube_url: "https://www.youtube.com/watch?v=-13g1yyFzRw",
                start_sec: 5,
                end_sec: 125,
                athlete_a_appearance: "Black Rashguard",
                athlete_b_appearance: "White Rashguard",
                pts_a: 0,
                adv_a: 0,
                pen_a: 0,
                pts_b: 0,
                adv_b: 0,
                pen_b: 0,
                winner: "B",
                method: "points",
                notes: "",
                moments: [{ video_sec: 42, label: "sweep" }],
                human_annotated: false,
                source_badge: "AI Draft",
              },
              {
                match_id: "ibjjf--5kbClfJLEU",
                queue: "matside",
                title: "Gamma vs Delta",
                event_name: "IBJJF Open",
                belt: "black",
                uniform: "gi",
                youtube_url: "https://youtu.be/-5kbClfJLEU",
                start_sec: 6,
                end_sec: 440,
                athlete_a_appearance: "White Gi",
                athlete_b_appearance: "Blue Gi",
                pts_a: 2,
                adv_a: 1,
                pen_a: 0,
                pts_b: 0,
                adv_b: 0,
                pen_b: 0,
                winner: "A",
                method: "points",
                notes: "",
                moments: [],
                human_annotated: false,
                source_badge: "AI Draft",
              },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/api/admin/annotations/ibjjf--13g1yyFzRw") && init?.method === "POST") {
        return new Response(JSON.stringify({ status: "saved", annotation: { match_id: "ibjjf--13g1yyFzRw" } }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response("{}", { status: 200 });
    });
    vi.stubGlobal("fetch", fetchMock);

    const onBack = vi.fn();
    render(<AnnotationStudioView onBack={onBack} />);

    await waitFor(() => expect(screen.getByTestId("pts-a-val")).toHaveTextContent("0"));
    fireEvent.click(screen.getByTestId("btn-a-plus2"));
    expect(screen.getByTestId("pts-a-val")).toHaveTextContent("2");

    // Trigger video error -> switches cleanly to inline YouTube iframe for remote Cloud Run playback
    fireEvent.error(screen.getByTestId("annotate-mp4-video"));
    await waitFor(() => expect(screen.getByTestId("annotate-youtube-iframe")).toBeInTheDocument());

    // Click AI-detected moment chip to seek YouTube embed
    fireEvent.click(screen.getByText(/0:42 · sweep/));
    fireEvent.click(screen.getByText("A +3"));
    expect(screen.getByTestId("pts-a-val")).toHaveTextContent("5");

    // Save & advance to match #2
    fireEvent.click(screen.getByTestId("save-annotation-btn"));
    await waitFor(() => expect(screen.getByText(/Saved ibjjf--13g1yyFzRw/)).toBeInTheDocument());

    fireEvent.click(screen.getByTestId("annotate-back-btn"));
    expect(onBack).toHaveBeenCalledTimes(1);
    vi.unstubAllGlobals();
  });
});
