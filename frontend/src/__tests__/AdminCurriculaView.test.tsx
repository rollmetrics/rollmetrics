import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AdminCurriculaView } from "../views/AdminCurriculaView";

describe("AdminCurriculaView", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("loads private CTA video lessons and IBJJF text lessons with search and filters", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes("/api/admin/curricula")) {
        return new Response(
          JSON.stringify({
            count: 2,
            total_cta: 1,
            total_ibjjf: 1,
            items: [
              {
                doc_id: "cta-001",
                curriculum_id: "cta",
                curriculum_label: "Caio Terra Online",
                visibility: "private",
                title: "CTA Closed Guard Armbar",
                position: "closed_guard",
                belt: "white",
                timestamp_sec: 45,
                source_url: "/api/academies/cta/videos/closed_guard/armbar.mp4?sig=abc",
                text: "Clamp top shoulder and pivot hips 45 degrees.",
              },
              {
                doc_id: "ibjjf-001",
                curriculum_id: "ibjjf-adult-gi",
                curriculum_label: "IBJJF Gi Curriculum",
                visibility: "public",
                title: "IBJJF Scissor Sweep",
                position: "closed_guard",
                belt: "white",
                timestamp_sec: 0,
                source_url: "local://bjj-curricula/ibjjf-adult-gi/white/scissor-sweep",
                text: "Control cross sleeve and collar before loading shin.",
              },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response("{}", { status: 200 });
    });
    vi.stubGlobal("fetch", fetchMock);

    const onBack = vi.fn();
    render(<AdminCurriculaView onBack={onBack} />);

    await waitFor(() => {
      expect(screen.getByTestId("curricula-item-cta-001")).toBeInTheDocument();
    });
    expect(screen.getByTestId("curricula-detail-pane")).toHaveTextContent("Clamp top shoulder");

    fireEvent.click(screen.getByTestId("curricula-item-ibjjf-001"));
    expect(screen.getByTestId("curricula-detail-pane")).toHaveTextContent("IBJJF Scissor Sweep");

    fireEvent.click(screen.getByTestId("curricula-filter-cta"));
    fireEvent.click(screen.getByTestId("curricula-filter-ibjjf"));
    fireEvent.click(screen.getByTestId("curricula-filter-all"));
    fireEvent.change(screen.getByTestId("curricula-search-input"), { target: { value: "armbar" } });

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
