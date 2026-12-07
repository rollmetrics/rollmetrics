import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AdminCurriculaView } from "../views/AdminCurriculaView";

describe("AdminCurriculaView", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("switches exclusively between Private Academy Curriculum hierarchy + transcript and IBJJF Gi text", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes("/api/admin/curricula/cta-001")) {
        return new Response(
          JSON.stringify({
            doc_id: "cta-001",
            curriculum_id: "cta",
            curriculum_label: "Private Academy Curriculum",
            visibility: "private",
            title: "50/50 Back Take vs Standing Partner",
            section_slug: "50-50",
            section_name: "50/50",
            section_order: 2,
            lesson_id: "50-50.guard",
            lesson_title: "50/50 GUARD AND PASSES",
            lesson_order: 1,
            video_order: 1,
            duration_sec: 274,
            position: "open_guard",
            belt: "white",
            timestamp_sec: 0,
            source_url: "/api/academies/cta/videos/50-50/back_take.mp4?sig=abc",
            description: "Transition from 50/50 to back control when opponent back-steps.",
            micro_details: ["Switch pant grips above the knees before extending legs."],
            key_grips: [{ hand: "both_hands", target: "front_of_thighs", detail: "Grip above knees." }],
            common_mistakes: ["Grabbing below the knees prevents pulling them onto your lap."],
            segments: [
              {
                start_sec: 21,
                end_sec: 81,
                timestamp_label: "00:21-01:21",
                title: "50/50 Entry",
                coaching_cues: ["Frame hip and swing leg over."],
              },
            ],
            transcript: [
              {
                timestamp_sec: 21,
                timestamp_label: "00:21",
                speaker: "Caio Terra",
                text: "Frame him with my foot so I can bring my knee in.",
              },
              {
                timestamp_sec: 40,
                timestamp_label: "00:40",
                speaker: "Caio Terra",
                text: "Place his far hand on the mat at 90 degrees.",
              },
            ],
            text: "Transition from 50/50 to back control.",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/api/admin/curricula/ibjjf-001")) {
        return new Response(
          JSON.stringify({
            doc_id: "ibjjf-001",
            curriculum_id: "ibjjf-adult-gi",
            curriculum_label: "IBJJF Gi Curriculum",
            visibility: "public",
            title: "Scissor Sweep",
            section_slug: "sweeps",
            section_name: "Sweeps",
            lesson_title: "Closed Guard Sweeps",
            position: "closed_guard",
            belt: "white",
            points: 2,
            legality_v61: { white: "legal", blue: "legal", purple: "legal", brown: "legal", black: "legal" },
            timestamp_sec: 0,
            source_url: "local://bjj-curricula/ibjjf-adult-gi/white/scissor-sweep",
            description: "Control cross sleeve and collar before loading shin.",
            text: "Full closed guard scissor sweep breakdown.",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("curriculum=ibjjf-adult-gi")) {
        return new Response(
          JSON.stringify({
            active_curriculum: "ibjjf-adult-gi",
            count: 1,
            total_cta: 1,
            total_ibjjf: 1,
            items: [
              {
                doc_id: "ibjjf-001",
                curriculum_id: "ibjjf-adult-gi",
                curriculum_label: "IBJJF Gi Curriculum",
                visibility: "public",
                title: "Scissor Sweep",
                section_slug: "sweeps",
                section_name: "Sweeps",
                lesson_title: "Closed Guard Sweeps",
                position: "closed_guard",
                belt: "white",
                points: 2,
                legality_v61: { white: "legal", blue: "legal" },
                timestamp_sec: 0,
                source_url: "local://bjj-curricula/ibjjf-adult-gi/white/scissor-sweep",
                description: "Control cross sleeve and collar before loading shin.",
                text: "Full closed guard scissor sweep breakdown.",
              },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/api/admin/curricula")) {
        return new Response(
          JSON.stringify({
            active_curriculum: "cta",
            count: 1,
            total_cta: 1,
            total_ibjjf: 1,
            items: [
              {
                doc_id: "cta-001",
                curriculum_id: "cta",
                curriculum_label: "Private Academy Curriculum",
                visibility: "private",
                title: "50/50 Back Take vs Standing Partner",
                section_slug: "50-50",
                section_name: "50/50",
                section_order: 2,
                lesson_id: "50-50.guard",
                lesson_title: "50/50 GUARD AND PASSES",
                lesson_order: 1,
                video_order: 1,
                duration_sec: 274,
                position: "open_guard",
                belt: "white",
                timestamp_sec: 0,
                source_url: "/api/academies/cta/videos/50-50/back_take.mp4?sig=abc",
                description: "Transition from 50/50 to back control when opponent back-steps.",
                transcript_count: 2,
                segment_count: 1,
                text: "Transition from 50/50 to back control.",
              },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response("{}", { status: 200 });
    });
    vi.stubGlobal("fetch", fetchMock);

    Object.defineProperty(window, "innerWidth", { value: 1440, configurable: true });
    const onBack = vi.fn();
    render(<AdminCurriculaView onBack={onBack} />);

    // Renders CTO organized by Section -> Lesson -> Video
    await waitFor(() => {
      expect(screen.getByTestId("cta-section-50-50")).toBeInTheDocument();
      expect(screen.getByTestId("curricula-item-cta-001")).toBeInTheDocument();
    });
    expect(screen.getByTestId("curricula-description")).toHaveTextContent("Transition from 50/50");
    await waitFor(() => {
      expect(screen.getByTestId("transcript-line-0")).toHaveTextContent("Frame him with my foot");
    });

    // Clicking transcript line seeks video, collapsible right accordions & sidebars work
    const videoEl = screen.getByTestId("curricula-video-player") as HTMLVideoElement;
    vi.spyOn(videoEl, "play").mockResolvedValue(undefined);
    fireEvent.click(screen.getByTestId("transcript-line-1"));
    expect(videoEl.currentTime).toBe(40);

    // Expand collapsible right-hand accordions (Chapters, Key Details, Key Grips, Common Mistakes)
    fireEvent.click(screen.getByTestId("accordion-toggle-chapters"));
    fireEvent.click(screen.getByTestId("curricula-segment-0"));
    expect(videoEl.currentTime).toBe(21);
    fireEvent.click(screen.getByTestId("accordion-toggle-details"));
    expect(screen.getByTestId("curricula-right-rail")).toHaveTextContent("Switch pant grips");
    fireEvent.click(screen.getByTestId("accordion-toggle-grips"));
    expect(screen.getByTestId("curricula-right-rail")).toHaveTextContent("Grip above knees.");
    fireEvent.click(screen.getByTestId("accordion-toggle-mistakes"));
    expect(screen.getByTestId("curricula-right-rail")).toHaveTextContent("Grabbing below the knees");

    // Collapse & reopen left and right sidebars
    fireEvent.click(screen.getByTestId("toggle-left-sidebar-btn"));
    expect(screen.queryByTestId("curricula-tree")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("toggle-left-sidebar-btn"));
    expect(screen.getByTestId("curricula-tree")).toBeInTheDocument();

    fireEvent.click(screen.getByTestId("toggle-right-sidebar-btn"));
    expect(screen.queryByTestId("curricula-right-rail")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("toggle-right-sidebar-btn"));
    expect(screen.getByTestId("curricula-right-rail")).toBeInTheDocument();

    const centerBtn = screen.getByTestId("curricula-center-audio-btn");
    expect(centerBtn).toHaveTextContent("Center Audio: ON");
    fireEvent.click(centerBtn);
    expect(centerBtn).toHaveTextContent("Center Audio: OFF");

    // Switch exclusively to IBJJF Gi Open Source via top dropdown
    fireEvent.change(screen.getByTestId("curricula-switcher"), {
      target: { value: "ibjjf-adult-gi" },
    });
    await waitFor(() => {
      expect(screen.getByTestId("ibjjf-domain-sweeps")).toBeInTheDocument();
      expect(screen.getByTestId("curricula-detail-pane")).toHaveTextContent("Scissor Sweep");
    });
    expect(screen.queryByTestId("curricula-transcript-panel")).not.toBeInTheDocument();
    expect(screen.getByTestId("ibjjf-legality-strip")).toHaveTextContent("+2 PTS");

    fireEvent.click(screen.getByTestId("curricula-belt-white"));
    fireEvent.change(screen.getByTestId("curricula-search-input"), { target: { value: "scissor" } });

    fireEvent.click(screen.getByTestId("curricula-back-btn"));
    expect(onBack).toHaveBeenCalledTimes(1);
  });

  it("displays admin-required error cleanly for non-admin sessions", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response(JSON.stringify({ detail: "Admin access required." }), { status: 403 })),
    );
    render(<AdminCurriculaView onBack={() => {}} />);
    await waitFor(() => {
      expect(screen.getByTestId("curricula-error")).toHaveTextContent("Admin access required");
    });
  });
});
