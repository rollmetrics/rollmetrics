import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { HighlightReelModal } from "../components/HighlightReelModal";
import { api } from "../api";
import type { ShowcaseMatch } from "../types";

const SAMPLE_MATCH: ShowcaseMatch = {
  id: "mc9_semifinal",
  pill: "MC9",
  title: "MC9 Semifinal",
  belt: "blue",
  belt_label: "Blue Belt",
  ruleset: "ibjjf_v6",
  regulation_sec: 360,
  video_duration_sec: 120,
  video_start_sec: 0,
  video_end_sec: 120,
  winner: "A",
  win_label: "Won by Points",
  video_url: "/api/matches/mc9_semifinal/video",
  athlete_a: { name: "Alex", belt: "blue", gi: "white" },
  athlete_b: { name: "Rival", belt: "blue", gi: "blue" },
  events: [],
};

describe("HighlightReelModal", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  afterEach(() => {
    cleanup();
  });

  it("loads auto-selected clips, toggles options, renders reel, and shows preview", async () => {
    const planSpy = vi.spyOn(api, "planHighlightReel").mockResolvedValue({
      match_id: "mc9_semifinal",
      athlete_a_name: "Alex",
      athlete_b_name: "Rival",
      total_duration_sec: 12.0,
      clips: [
        {
          event_id: "e1",
          start_sec: 18,
          end_sec: 24,
          duration_sec: 6,
          actor: "A",
          actor_name: "Alex",
          call: "GUARD PASS (+3)",
          detail: "Knee cut pass",
          score_label: "3 - 0",
          priority: 75,
          selected: true,
        },
        {
          event_id: "e2",
          start_sec: 60,
          end_sec: 66,
          duration_sec: 6,
          actor: "B",
          actor_name: "Rival",
          call: "SWEEP (+2)",
          detail: "Scissor sweep",
          score_label: "3 - 2",
          priority: 65,
          selected: true,
        },
      ],
    });

    const createSpy = vi.spyOn(api, "createHighlightReel").mockResolvedValue({
      job_id: "reel_abc123",
      match_id: "mc9_semifinal",
      status: "completed",
      progress: 100,
      stage: "Ready",
      cached: false,
      filename: "reel_mc9_semifinal_abc.mp4",
      url: "/api/media/reels/reel_mc9_semifinal_abc.mp4",
      download_url: "/api/media/reels/reel_mc9_semifinal_abc.mp4?download=1",
      aspect_ratio: "9:16",
      clip_count: 1,
      duration_sec: 6.0,
    });

    const onClose = vi.fn();
    render(<HighlightReelModal match={SAMPLE_MATCH} onClose={onClose} />);

    await waitFor(() => {
      expect(screen.getByTestId("reel-clip-list")).toBeInTheDocument();
    });
    expect(planSpy).toHaveBeenCalledWith("mc9_semifinal", {
      athlete_filter: "both",
      include_all: false,
    });
    expect(screen.getByTestId("reel-total-duration")).toHaveTextContent("Est. 12.0s");

    // Uncheck second clip
    fireEvent.click(screen.getByTestId("reel-clip-checkbox-1"));
    expect(screen.getByTestId("reel-total-duration")).toHaveTextContent("Est. 6.0s");

    // Switch to 16:9 and back to 9:16, and pick a soundtrack vibe
    fireEvent.click(screen.getByTestId("reel-aspect-169"));
    fireEvent.click(screen.getByTestId("reel-aspect-916"));
    fireEvent.click(screen.getByTestId("reel-music-gritty_phonk"));

    // Generate reel
    fireEvent.click(screen.getByTestId("reel-generate-btn"));

    await waitFor(() => {
      expect(screen.getByTestId("reel-preview-box")).toBeInTheDocument();
    });
    expect(createSpy).toHaveBeenCalledTimes(1);
    expect(createSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        music_track: "gritty_phonk",
        show_overlays: false,
      }),
    );
    expect(screen.getByTestId("reel-download-btn")).toHaveAttribute(
      "download",
      "reel_mc9_semifinal_abc.mp4",
    );

    fireEvent.click(screen.getByTestId("close-highlight-reel-btn"));
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("loads previously saved reels immediately without regenerating", async () => {
    const savedVertical = {
      job_id: "cached_v1",
      match_id: "mc9_semifinal",
      status: "completed" as const,
      progress: 100,
      stage: "Ready from cache",
      cached: true,
      filename: "reel_mc9_semifinal_v1.mp4",
      url: "/api/media/reels/reel_mc9_semifinal_v1.mp4",
      download_url: "/api/media/reels/reel_mc9_semifinal_v1.mp4?download=1",
      aspect_ratio: "9:16" as const,
      clip_count: 2,
      duration_sec: 12.0,
    };
    const savedLandscape = {
      ...savedVertical,
      job_id: "cached_v2",
      filename: "reel_mc9_semifinal_v2.mp4",
      url: "/api/media/reels/reel_mc9_semifinal_v2.mp4",
      download_url: "/api/media/reels/reel_mc9_semifinal_v2.mp4?download=1",
      aspect_ratio: "16:9" as const,
    };
    vi.spyOn(api, "planHighlightReel").mockResolvedValue({
      match_id: "mc9_semifinal",
      athlete_a_name: "Alex",
      athlete_b_name: "Rival",
      total_duration_sec: 12.0,
      clips: [],
      saved_reels: [savedVertical, savedLandscape],
    });
    const createSpy = vi.spyOn(api, "createHighlightReel");
    const onReelReady = vi.fn();

    render(<HighlightReelModal match={SAMPLE_MATCH} onClose={vi.fn()} onReelReady={onReelReady} />);

    await waitFor(() => {
      expect(screen.getByTestId("reel-preview-box")).toBeInTheDocument();
    });
    expect(createSpy).not.toHaveBeenCalled();
    expect(onReelReady).toHaveBeenCalledWith("mc9_semifinal", savedVertical);
    expect(screen.getByTestId("reel-saved-list")).toBeInTheDocument();
    fireEvent.click(screen.getByText("16:9 · 12.0s"));
    expect(screen.getByTestId("reel-preview-video")).toHaveAttribute(
      "src",
      "/api/media/reels/reel_mc9_semifinal_v2.mp4",
    );
  });

  it("displays an error banner if reel generation fails", async () => {
    vi.spyOn(api, "planHighlightReel").mockResolvedValue({
      match_id: "mc9_semifinal",
      athlete_a_name: "Alex",
      athlete_b_name: "Rival",
      total_duration_sec: 6.0,
      clips: [
        {
          event_id: "e1",
          start_sec: 10,
          end_sec: 16,
          duration_sec: 6,
          actor: "A",
          actor_name: "Alex",
          call: "SUBMISSION",
          detail: "Armbar",
          score_label: "0 - 0",
          priority: 100,
          selected: true,
        },
      ],
    });
    vi.spyOn(api, "createHighlightReel").mockRejectedValue(new Error("Render server busy"));

    render(<HighlightReelModal match={SAMPLE_MATCH} onClose={vi.fn()} />);
    await waitFor(() => {
      expect(screen.getByTestId("reel-clip-list")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByTestId("reel-generate-btn"));
    await waitFor(() => {
      expect(screen.getByTestId("reel-error")).toHaveTextContent("Render server busy");
    });
  });

  it("nudges clip start/end trim and clears stale preview when athlete filter changes", async () => {
    vi.spyOn(api, "planHighlightReel").mockResolvedValue({
      match_id: "mc9_semifinal",
      athlete_a_name: "Alex",
      athlete_b_name: "Rival",
      total_duration_sec: 6.0,
      clips: [
        {
          event_id: "e1",
          start_sec: 20,
          end_sec: 26,
          duration_sec: 6,
          actor: "A",
          actor_name: "Alex",
          call: "GUARD PASS (+3)",
          detail: "Knee cut pass",
          score_label: "3 - 0",
          priority: 75,
          selected: true,
        },
      ],
    });
    const createSpy = vi.spyOn(api, "createHighlightReel").mockResolvedValue({
      job_id: "reel_trim_1",
      match_id: "mc9_semifinal",
      status: "completed",
      progress: 100,
      stage: "Ready",
      cached: false,
      filename: "reel_trimmed.mp4",
      url: "/api/media/reels/reel_trimmed.mp4",
      download_url: "/api/media/reels/reel_trimmed.mp4?download=1",
      aspect_ratio: "9:16",
      clip_count: 1,
      duration_sec: 8.0,
    });

    render(<HighlightReelModal match={SAMPLE_MATCH} onClose={vi.fn()} />);

    await waitFor(() => {
      expect(screen.getByTestId("reel-clip-list")).toBeInTheDocument();
    });
    expect(screen.getByTestId("reel-clip-time-0")).toHaveTextContent("0:20 - 0:26");
    expect(screen.getByTestId("reel-total-duration")).toHaveTextContent("Est. 6.0s");

    // Nudge start -1s (19s) and end +1s (27s) -> 8.0s total
    fireEvent.click(screen.getByTestId("reel-clip-trim-toggle-0"));
    fireEvent.click(screen.getByTestId("reel-clip-trim-start-minus-0"));
    fireEvent.click(screen.getByTestId("reel-clip-trim-end-plus-0"));
    expect(screen.getByTestId("reel-clip-time-0")).toHaveTextContent("0:19 - 0:27");
    expect(screen.getByTestId("reel-total-duration")).toHaveTextContent("Est. 8.0s");

    // Generate and confirm trimmed bounds are sent
    fireEvent.click(screen.getByTestId("reel-generate-btn"));
    await waitFor(() => {
      expect(screen.getByTestId("reel-preview-box")).toBeInTheDocument();
    });
    expect(createSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        clips: [
          expect.objectContaining({
            event_id: "e1",
            start_sec: 19,
            end_sec: 27,
          }),
        ],
      }),
    );

    // Changing athlete filter clears stale preview immediately
    fireEvent.click(screen.getByTestId("reel-filter-a"));
    await waitFor(() => {
      expect(screen.queryByTestId("reel-preview-box")).not.toBeInTheDocument();
    });
  });

  it("shows YouTube source guidance and YouTube link on render error", async () => {
    vi.spyOn(api, "planHighlightReel").mockResolvedValue({
      match_id: "mc9_semifinal",
      athlete_a_name: "Alex",
      athlete_b_name: "Rival",
      total_duration_sec: 6.0,
      video_source: "youtube",
      youtube_url: "https://www.youtube.com/watch?v=9Mmnn5v4GGc",
      clips: [
        {
          event_id: "e1",
          start_sec: 10,
          end_sec: 16,
          duration_sec: 6,
          actor: "A",
          actor_name: "Alex",
          call: "+2 PTS",
          detail: "Takedown",
          score_label: "2 - 0",
          priority: 80,
          selected: true,
        },
      ],
    });
    vi.spyOn(api, "createHighlightReel").mockRejectedValue(
      new Error("YouTube blocked server-side download for this video."),
    );

    render(<HighlightReelModal match={SAMPLE_MATCH} onClose={vi.fn()} />);

    await waitFor(() => {
      expect(screen.getByTestId("reel-source-notice")).toBeInTheDocument();
    });
    expect(screen.getByTestId("reel-source-notice")).toHaveTextContent(
      /YouTube match: RollMetrics will fetch the source video automatically/i,
    );
    expect(screen.getByTestId("reel-generate-btn")).not.toBeDisabled();

    fireEvent.click(screen.getByTestId("reel-generate-btn"));
    await waitFor(() => {
      expect(screen.getByTestId("reel-error")).toBeInTheDocument();
    });
    expect(screen.getByTestId("reel-error-youtube-link")).toHaveAttribute(
      "href",
      "https://www.youtube.com/watch?v=9Mmnn5v4GGc",
    );
  });

  it("disables generate and explains when source MP4 is unavailable", async () => {
    vi.spyOn(api, "planHighlightReel").mockResolvedValue({
      match_id: "mc9_semifinal",
      athlete_a_name: "Alex",
      athlete_b_name: "Rival",
      total_duration_sec: 6.0,
      video_source: "unavailable",
      clips: [
        {
          event_id: "e1",
          start_sec: 10,
          end_sec: 16,
          duration_sec: 6,
          actor: "A",
          actor_name: "Alex",
          call: "+2 PTS",
          detail: "Takedown",
          score_label: "2 - 0",
          priority: 80,
          selected: true,
        },
      ],
    });

    render(<HighlightReelModal match={SAMPLE_MATCH} onClose={vi.fn()} />);

    await waitFor(() => {
      expect(screen.getByTestId("reel-source-notice")).toBeInTheDocument();
    });
    expect(screen.getByTestId("reel-source-notice")).toHaveTextContent(
      /Source MP4 is unavailable for this match/i,
    );
    expect(screen.getByTestId("reel-generate-btn")).toBeDisabled();
  });

  it("attaches an MP4 via GCS resumable upload on a YouTube match and renders immediately", async () => {
    vi.spyOn(api, "planHighlightReel").mockResolvedValue({
      match_id: "mc9_semifinal",
      athlete_a_name: "Alex",
      athlete_b_name: "Rival",
      total_duration_sec: 6.0,
      video_source: "youtube",
      youtube_url: "https://www.youtube.com/watch?v=7IAgX1R-Da8",
      clips: [
        {
          event_id: "e1",
          start_sec: 10,
          end_sec: 16,
          duration_sec: 6,
          actor: "A",
          actor_name: "Alex",
          call: "+2 PTS",
          detail: "Takedown",
          score_label: "2 - 0",
          priority: 80,
          selected: true,
        },
      ],
    });
    const initSpy = vi.spyOn(api, "initAttachMatchVideo").mockResolvedValue({
      upload_id: "att_123",
      upload_strategy: "gcs_resumable",
      upload_url: "https://storage.googleapis.com/upload/resumable/att_123",
      method: "PUT",
      headers: { "Content-Type": "video/mp4" },
      gcs_object: "uploads/abc123/att_123.mp4",
      chunk_size_bytes: 8 * 1024 * 1024,
    });
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(new Response(null, { status: 200 }));
    const attachSpy = vi.spyOn(api, "attachMatchVideo").mockResolvedValue({
      match: { ...SAMPLE_MATCH, video_url: "/api/matches/mc9_semifinal/video", video_path: "" },
      video_source: "gcs",
      youtube_url: "https://www.youtube.com/watch?v=7IAgX1R-Da8",
    });
    const createSpy = vi.spyOn(api, "createHighlightReel").mockResolvedValue({
      job_id: "reel_attached_1",
      match_id: "mc9_semifinal",
      status: "completed",
      progress: 100,
      stage: "Ready",
      cached: false,
      filename: "reel_attached_1.mp4",
      url: "/api/media/reels/reel_attached_1.mp4",
      download_url: "/api/media/reels/reel_attached_1.mp4?download=1",
      aspect_ratio: "9:16",
      clip_count: 1,
      duration_sec: 6.0,
    });

    render(<HighlightReelModal match={SAMPLE_MATCH} onClose={vi.fn()} />);

    await waitFor(() => {
      expect(screen.getByTestId("reel-attach-btn")).toBeInTheDocument();
    });
    const input = screen.getByTestId("reel-attach-input") as HTMLInputElement;
    const file = new File([new Uint8Array([1, 2, 3, 4])], "match.mp4", { type: "video/mp4" });
    fireEvent.change(input, { target: { files: [file] } });

    await waitFor(() => {
      expect(screen.getByTestId("reel-preview-box")).toBeInTheDocument();
    });
    expect(initSpy).toHaveBeenCalledWith("mc9_semifinal", {
      filename: "match.mp4",
      content_type: "video/mp4",
      size_bytes: 4,
    });
    expect(fetchSpy).toHaveBeenCalledWith(
      "https://storage.googleapis.com/upload/resumable/att_123",
      expect.objectContaining({ method: "PUT" }),
    );
    expect(attachSpy).toHaveBeenCalledWith("mc9_semifinal", {
      gcs_object: "uploads/abc123/att_123.mp4",
    });
    expect(createSpy).toHaveBeenCalledWith(
      expect.objectContaining({ match_id: "mc9_semifinal", video_path: "" }),
    );
    expect(screen.getByTestId("reel-attach-success")).toHaveTextContent(/Source MP4 attached/i);
  });

  it("falls back to multipart upload when init returns multipart strategy and handles signed PUT errors", async () => {
    vi.spyOn(api, "planHighlightReel").mockResolvedValue({
      match_id: "mc9_semifinal",
      athlete_a_name: "Alex",
      athlete_b_name: "Rival",
      total_duration_sec: 6.0,
      video_source: "unavailable",
      clips: [
        {
          event_id: "e1",
          start_sec: 10,
          end_sec: 16,
          duration_sec: 6,
          actor: "A",
          actor_name: "Alex",
          call: "+2 PTS",
          detail: "Takedown",
          score_label: "2 - 0",
          priority: 80,
          selected: true,
        },
      ],
    });
    vi.spyOn(api, "initAttachMatchVideo")
      .mockResolvedValueOnce({
        upload_id: "att_local",
        upload_strategy: "multipart",
        upload_url: "/api/matches/mc9_semifinal/attach-video-file",
        method: "POST",
        headers: {},
        gcs_object: "",
      })
      .mockResolvedValueOnce({
        upload_id: "att_signed",
        upload_strategy: "gcs_signed_put",
        upload_url: "https://storage.googleapis.com/signed-put/fail",
        method: "PUT",
        headers: { "Content-Type": "video/mp4" },
        gcs_object: "uploads/abc/att_signed.mp4",
      });
    const fileSpy = vi.spyOn(api, "attachMatchVideoFile").mockResolvedValue({
      match: { ...SAMPLE_MATCH, video_path: "/tmp/mc9_semifinal.mp4" },
      video_source: "local",
    });
    vi.spyOn(api, "createHighlightReel").mockRejectedValue(new Error("Temporary ffmpeg hiccup"));
    vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response(null, { status: 500 }));

    render(<HighlightReelModal match={SAMPLE_MATCH} onClose={vi.fn()} />);

    await waitFor(() => {
      expect(screen.getByTestId("reel-attach-btn")).toBeInTheDocument();
    });
    const input = screen.getByTestId("reel-attach-input") as HTMLInputElement;
    const file = new File([new Uint8Array([1, 2, 3])], "local.mp4", { type: "video/mp4" });
    fireEvent.change(input, { target: { files: [file] } });

    await waitFor(() => {
      expect(screen.getByTestId("reel-error")).toHaveTextContent(/Temporary ffmpeg hiccup/i);
    });
    expect(fileSpy).toHaveBeenCalledWith("mc9_semifinal", file);

    // Retry from error banner triggers signed PUT failure path cleanly
    fireEvent.change(input, { target: { files: [file] } });
    await waitFor(() => {
      expect(screen.getByTestId("reel-error")).toHaveTextContent(/Direct upload failed \(500\)/i);
    });
  });
});
