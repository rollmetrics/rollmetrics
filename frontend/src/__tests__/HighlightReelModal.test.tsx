import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { HighlightReelModal } from "../components/HighlightReelModal";
import { api } from "../api";
import { pickGooglePhotosVideo, requestGooglePhotosAccessToken } from "../googlePhotos";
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
    delete window.google;
    document
      .querySelectorAll('script[src*="accounts.google.com/gsi/client"]')
      .forEach((el) => el.remove());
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

  it("keeps advanced controls collapsed by default for effortless one-click creation", async () => {
    vi.spyOn(api, "planHighlightReel").mockResolvedValue({
      match_id: "mc9_semifinal",
      athlete_a_name: "Alex",
      athlete_b_name: "Rival",
      total_duration_sec: 14.0,
      clips: [
        {
          event_id: "e1",
          start_sec: 10,
          end_sec: 24,
          duration_sec: 14,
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

    render(<HighlightReelModal match={SAMPLE_MATCH} onClose={vi.fn()} />);

    await waitFor(() => {
      expect(screen.getByTestId("reel-quick-stage")).toBeInTheDocument();
    });
    expect(screen.getByTestId("reel-generate-btn")).toHaveTextContent("Make Highlight Reel");
    const customize = screen.getByTestId("reel-customize-details") as HTMLDetailsElement;
    expect(customize.open).toBe(false);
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

  it("sends force_remake=true when clicking Remake on a ready reel", async () => {
    const savedVertical = {
      job_id: "cached_v1",
      match_id: "mc9_semifinal",
      status: "completed" as const,
      progress: 100,
      stage: "Ready",
      cached: true,
      filename: "reel_mc9_semifinal_v1.mp4",
      url: "/api/media/reels/reel_mc9_semifinal_v1.mp4",
      download_url: "/api/media/reels/reel_mc9_semifinal_v1.mp4?download=1",
      aspect_ratio: "9:16" as const,
      clip_count: 1,
      duration_sec: 12.0,
    };
    vi.spyOn(api, "planHighlightReel").mockResolvedValue({
      match_id: "mc9_semifinal",
      athlete_a_name: "Alex",
      athlete_b_name: "Rival",
      total_duration_sec: 12.0,
      clips: [
        {
          event_id: "e1",
          start_sec: 10,
          end_sec: 22,
          duration_sec: 12,
          actor: "A",
          actor_name: "Alex",
          call: "GUARD PASS (+3)",
          detail: "Knee cut",
          score_label: "3 - 0",
          priority: 75,
          selected: true,
        },
      ],
      saved_reels: [savedVertical],
    });
    const createSpy = vi.spyOn(api, "createHighlightReel").mockResolvedValue({
      ...savedVertical,
      cached: false,
      created_at: 1700000100,
      soundtrack_source: "lyria-3.5",
    });

    render(<HighlightReelModal match={SAMPLE_MATCH} onClose={vi.fn()} />);

    await waitFor(() => {
      expect(screen.getByTestId("reel-preview-box")).toBeInTheDocument();
    });
    fireEvent.click(screen.getByTestId("reel-generate-btn"));

    await waitFor(() => {
      expect(createSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          match_id: "mc9_semifinal",
          force_remake: true,
        }),
      );
    });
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
      expect(screen.getByTestId("reel-generate-btn")).not.toBeDisabled();
    });
    expect(screen.getByTestId("reel-source-notice")).toHaveTextContent(
      /attach a local MP4/i,
    );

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

  it("attaches a video from Google Photos via lazy auth config, picker polling, and auto-renders reel", async () => {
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
    const authConfigSpy = vi.spyOn(api, "getAuthConfig").mockResolvedValue({
      environment: "cloud",
      google_client_id: "client-123.apps.googleusercontent.com",
      allow_local_dev_bypass: false,
      auth_required: true,
      public_url: "https://rollmetrics.ca",
      default_profile: "cloud",
    });
    const initTokenClient = vi.fn((cfg: {
      client_id: string;
      scope: string;
      callback: (resp: { access_token?: string }) => void;
    }) => ({
      requestAccessToken: () => {
        cfg.callback({ access_token: "ya29.photos-token-123" });
      },
    }));
    window.google = { accounts: { oauth2: { initTokenClient } } };
    const openSpy = vi.spyOn(window, "open").mockReturnValue(null);
    const createSessionSpy = vi.spyOn(api, "createGooglePhotosSession").mockResolvedValue({
      session_id: "sess_photos_1",
      picker_uri: "https://photospicker.google.com/v1/session/sess_photos_1",
    });
    const pollSessionSpy = vi
      .spyOn(api, "pollGooglePhotosSession")
      .mockResolvedValueOnce({
        session_id: "sess_photos_1",
        media_items_set: false,
        item: null,
      })
      .mockResolvedValueOnce({
        session_id: "sess_photos_1",
        media_items_set: true,
        item: {
          id: "item_1",
          type: "VIDEO",
          filename: "semifinal_mat_cam.mp4",
          mime_type: "video/mp4",
          base_url: "https://lh3.googleusercontent.com/lr/video-123",
        },
      });
    const attachPhotosSpy = vi.spyOn(api, "attachMatchVideoGooglePhotos").mockResolvedValue({
      match: {
        ...SAMPLE_MATCH,
        video_url: "/api/matches/mc9_semifinal/video",
        video_path: "/tmp/semifinal_mat_cam.mp4",
      },
      video_source: "gcs",
      youtube_url: "https://www.youtube.com/watch?v=7IAgX1R-Da8",
    });
    const createReelSpy = vi.spyOn(api, "createHighlightReel").mockResolvedValue({
      job_id: "reel_photos_1",
      match_id: "mc9_semifinal",
      status: "completed",
      progress: 100,
      stage: "Ready",
      cached: false,
      filename: "reel_photos_1.mp4",
      url: "/api/media/reels/reel_photos_1.mp4",
      download_url: "/api/media/reels/reel_photos_1.mp4?download=1",
      aspect_ratio: "9:16",
      clip_count: 1,
      duration_sec: 6.0,
    });

    render(<HighlightReelModal match={SAMPLE_MATCH} onClose={vi.fn()} />);

    await waitFor(() => {
      expect(screen.getAllByTestId("reel-attach-btn")).toHaveLength(1);
      expect(screen.getAllByTestId("reel-attach-photos-btn")).toHaveLength(1);
      expect(screen.getAllByTestId("reel-attach-drive-btn")).toHaveLength(1);
    });

    fireEvent.click(screen.getByTestId("reel-attach-photos-btn"));

    await waitFor(() => {
      expect(screen.getByTestId("reel-photos-picker-link")).toHaveAttribute(
        "href",
        "https://photospicker.google.com/v1/session/sess_photos_1",
      );
    });
    expect(screen.getByTestId("reel-attach-progress")).toHaveTextContent(
      "Select a video in Google Photos, then return here.",
    );
    expect(openSpy).toHaveBeenCalledWith(
      "https://photospicker.google.com/v1/session/sess_photos_1",
      "_blank",
      "noopener,noreferrer",
    );

    Object.defineProperty(document, "visibilityState", {
      value: "visible",
      configurable: true,
    });
    await act(async () => {
      document.dispatchEvent(new Event("visibilitychange"));
    });
    await waitFor(() => {
      expect(pollSessionSpy).toHaveBeenCalledTimes(1);
    });

    await act(async () => {
      document.dispatchEvent(new Event("visibilitychange"));
    });

    await waitFor(() => {
      expect(screen.getByTestId("reel-preview-box")).toBeInTheDocument();
    });
    expect(authConfigSpy).toHaveBeenCalledTimes(1);
    expect(initTokenClient).toHaveBeenCalledWith(
      expect.objectContaining({
        client_id: "client-123.apps.googleusercontent.com",
        scope: "https://www.googleapis.com/auth/photospicker.mediaitems.readonly",
      }),
    );
    expect(createSessionSpy).toHaveBeenCalledWith("ya29.photos-token-123");
    expect(attachPhotosSpy).toHaveBeenCalledWith("mc9_semifinal", {
      access_token: "ya29.photos-token-123",
      base_url: "https://lh3.googleusercontent.com/lr/video-123",
      filename: "semifinal_mat_cam.mp4",
    });
    expect(createReelSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        match_id: "mc9_semifinal",
        video_path: "/tmp/semifinal_mat_cam.mp4",
      }),
    );
    expect(screen.getByTestId("reel-attach-success")).toHaveTextContent(
      "Source MP4 attached. Your existing timestamps are preserved.",
    );
  });

  it("shows errors when Google Photos client ID is missing or OAuth fails", async () => {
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
    vi.spyOn(api, "getAuthConfig")
      .mockResolvedValueOnce({
        environment: "local",
        google_client_id: "",
        allow_local_dev_bypass: true,
        auth_required: false,
        public_url: "http://localhost:8090",
        default_profile: "cloud",
      })
      .mockResolvedValueOnce({
        environment: "cloud",
        google_client_id: "client-oauth-err.apps.googleusercontent.com",
        allow_local_dev_bypass: false,
        auth_required: true,
        public_url: "https://rollmetrics.ca",
        default_profile: "cloud",
      });

    render(<HighlightReelModal match={SAMPLE_MATCH} onClose={vi.fn()} />);

    await waitFor(() => {
      expect(screen.getByTestId("reel-attach-photos-btn")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByTestId("reel-attach-photos-btn"));
    await waitFor(() => {
      expect(screen.getByTestId("reel-error")).toHaveTextContent(
        "Google Photos import is not configured on this server.",
      );
    });
    expect(screen.getAllByTestId("reel-attach-photos-btn")).toHaveLength(1);

    window.google = {
      accounts: {
        oauth2: {
          initTokenClient: (cfg) => ({
            requestAccessToken: () => {
              cfg.error_callback?.({ type: "popup_closed", message: "Popup closed by user." });
            },
          }),
        },
      },
    };

    fireEvent.click(screen.getByTestId("reel-attach-photos-btn"));
    await waitFor(() => {
      expect(screen.getByTestId("reel-error")).toHaveTextContent("Popup closed by user.");
    });
  });

  it("cancels Google Photos picker cleanly while waiting and on modal unmount", async () => {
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
    const authConfigSpy = vi.spyOn(api, "getAuthConfig");
    window.google = {
      accounts: {
        oauth2: {
          initTokenClient: (cfg) => ({
            requestAccessToken: () => {
              cfg.callback({ access_token: "ya29.cancel-token" });
            },
          }),
        },
      },
    };
    vi.spyOn(window, "open").mockReturnValue(null);
    vi.spyOn(api, "createGooglePhotosSession").mockResolvedValue({
      session_id: "sess_cancel",
      picker_uri: "https://photospicker.google.com/v1/session/sess_cancel",
    });
    const attachSpy = vi.spyOn(api, "attachMatchVideoGooglePhotos");

    const { unmount } = render(
      <HighlightReelModal
        match={SAMPLE_MATCH}
        onClose={vi.fn()}
        googleClientId="prop-client-id.apps.googleusercontent.com"
      />,
    );

    await waitFor(() => {
      expect(screen.getByTestId("reel-attach-photos-btn")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByTestId("reel-attach-photos-btn"));
    await waitFor(() => {
      expect(screen.getByTestId("reel-photos-cancel-btn")).toBeInTheDocument();
    });
    expect(authConfigSpy).not.toHaveBeenCalled();

    fireEvent.click(screen.getByTestId("reel-photos-cancel-btn"));
    await waitFor(() => {
      expect(screen.queryByTestId("reel-attach-progress")).not.toBeInTheDocument();
    });
    expect(screen.queryByTestId("reel-error")).not.toBeInTheDocument();
    expect(attachSpy).not.toHaveBeenCalled();

    // Start again and unmount mid-wait to verify unmount cancellation
    fireEvent.click(screen.getByTestId("reel-attach-photos-btn"));
    await waitFor(() => {
      expect(screen.getByTestId("reel-photos-picker-link")).toBeInTheDocument();
    });
    unmount();
    expect(attachSpy).not.toHaveBeenCalled();
  });

  it("attaches a Google Drive video link via inline form and auto-renders reel", async () => {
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
    let resolveDrive: ((val: {
      match: ShowcaseMatch;
      video_source: "local" | "gcs" | "youtube" | "unavailable";
      youtube_url?: string;
    }) => void) | null = null;
    const attachDriveSpy = vi.spyOn(api, "attachMatchVideoGoogleDrive").mockImplementation(
      () =>
        new Promise((resolve) => {
          resolveDrive = resolve;
        }),
    );
    const createReelSpy = vi.spyOn(api, "createHighlightReel").mockResolvedValue({
      job_id: "reel_drive_1",
      match_id: "mc9_semifinal",
      status: "completed",
      progress: 100,
      stage: "Ready",
      cached: false,
      filename: "reel_drive_1.mp4",
      url: "/api/media/reels/reel_drive_1.mp4",
      download_url: "/api/media/reels/reel_drive_1.mp4?download=1",
      aspect_ratio: "9:16",
      clip_count: 1,
      duration_sec: 6.0,
    });

    render(<HighlightReelModal match={SAMPLE_MATCH} onClose={vi.fn()} />);

    await waitFor(() => {
      expect(screen.getByTestId("reel-attach-drive-btn")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByTestId("reel-attach-drive-btn"));
    expect(screen.getByTestId("reel-attach-drive-form")).toBeInTheDocument();
    expect(screen.getByTestId("reel-attach-drive-input")).toHaveAttribute(
      "placeholder",
      "Paste shared Google Drive video link...",
    );

    // Cancel closes and clears the inline form
    fireEvent.change(screen.getByTestId("reel-attach-drive-input"), {
      target: { value: "https://drive.google.com/file/d/draft/view" },
    });
    fireEvent.click(screen.getByTestId("reel-attach-drive-cancel"));
    expect(screen.queryByTestId("reel-attach-drive-form")).not.toBeInTheDocument();

    // Re-open, enter Drive link, and submit
    fireEvent.click(screen.getByTestId("reel-attach-drive-btn"));
    expect(screen.getByTestId("reel-attach-drive-input")).toHaveValue("");
    fireEvent.change(screen.getByTestId("reel-attach-drive-input"), {
      target: { value: "  https://drive.google.com/file/d/1AbCdEfGhIjKlMnOp/view?usp=sharing  " },
    });
    fireEvent.click(screen.getByTestId("reel-attach-drive-submit"));

    await waitFor(() => {
      expect(screen.getByTestId("reel-attach-progress")).toHaveTextContent(
        "Downloading video from Google Drive...",
      );
    });
    expect(attachDriveSpy).toHaveBeenCalledWith("mc9_semifinal", {
      drive_url: "https://drive.google.com/file/d/1AbCdEfGhIjKlMnOp/view?usp=sharing",
    });

    await act(async () => {
      resolveDrive?.({
        match: { ...SAMPLE_MATCH, video_path: "/tmp/mc9_drive.mp4" },
        video_source: "local",
        youtube_url: "https://www.youtube.com/watch?v=7IAgX1R-Da8",
      });
    });

    await waitFor(() => {
      expect(screen.getByTestId("reel-preview-box")).toBeInTheDocument();
    });
    expect(screen.queryByTestId("reel-attach-drive-form")).not.toBeInTheDocument();
    expect(screen.getByTestId("reel-attach-success")).toHaveTextContent(
      "Source MP4 attached. Your existing timestamps are preserved.",
    );
    expect(createReelSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        match_id: "mc9_semifinal",
        video_path: "/tmp/mc9_drive.mp4",
      }),
    );
  });

  it("validates empty Google Drive link and displays API errors cleanly", async () => {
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
    const attachDriveSpy = vi
      .spyOn(api, "attachMatchVideoGoogleDrive")
      .mockRejectedValue(
        new Error(
          "Could not download from Google Drive. Make sure link sharing is set to 'Anyone with the link'.",
        ),
      );

    render(<HighlightReelModal match={SAMPLE_MATCH} onClose={vi.fn()} />);

    await waitFor(() => {
      expect(screen.getByTestId("reel-attach-drive-btn")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByTestId("reel-attach-drive-btn"));
    fireEvent.click(screen.getByTestId("reel-attach-drive-submit"));

    await waitFor(() => {
      expect(screen.getByTestId("reel-error")).toHaveTextContent(
        "Paste a shared Google Drive video link.",
      );
    });
    expect(attachDriveSpy).not.toHaveBeenCalled();
    expect(screen.getAllByTestId("reel-attach-drive-form")).toHaveLength(1);

    fireEvent.change(screen.getByTestId("reel-attach-drive-input"), {
      target: { value: "https://drive.google.com/file/d/private123/view" },
    });
    fireEvent.click(screen.getByTestId("reel-attach-drive-submit"));

    await waitFor(() => {
      expect(screen.getByTestId("reel-error")).toHaveTextContent(
        /Make sure link sharing is set to 'Anyone with the link'/i,
      );
    });
  });

  it("calls attachMatchVideoGooglePhotos and attachMatchVideoGoogleDrive API endpoints with exact contract", async () => {
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            match: SAMPLE_MATCH,
            video_source: "gcs",
            youtube_url: "https://www.youtube.com/watch?v=abc",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            match: SAMPLE_MATCH,
            video_source: "local",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      );

    const photosRes = await api.attachMatchVideoGooglePhotos("mc9_semifinal", {
      access_token: "ya29.token",
      base_url: "https://lh3.googleusercontent.com/lr/abc",
      filename: "clip.mp4",
    });
    expect(photosRes.video_source).toBe("gcs");
    expect(fetchSpy).toHaveBeenNthCalledWith(
      1,
      "/api/matches/mc9_semifinal/attach-video/google-photos",
      expect.objectContaining({
        method: "POST",
        body: JSON.stringify({
          access_token: "ya29.token",
          base_url: "https://lh3.googleusercontent.com/lr/abc",
          filename: "clip.mp4",
        }),
      }),
    );

    const driveRes = await api.attachMatchVideoGoogleDrive("mc9_semifinal", {
      drive_url: "https://drive.google.com/file/d/12345/view",
    });
    expect(driveRes.video_source).toBe("local");
    expect(fetchSpy).toHaveBeenNthCalledWith(
      2,
      "/api/matches/mc9_semifinal/attach-video/google-drive",
      expect.objectContaining({
        method: "POST",
        body: JSON.stringify({
          drive_url: "https://drive.google.com/file/d/12345/view",
        }),
      }),
    );
  });
});

describe("googlePhotos helper", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  afterEach(() => {
    delete window.google;
    document
      .querySelectorAll('script[src*="accounts.google.com/gsi/client"]')
      .forEach((el) => el.remove());
  });

  it("injects the GIS script, handles load/error, and rejects when oauth2 is unavailable or denied", async () => {
    // Script injection error path
    const errPromise = requestGooglePhotosAccessToken("cid-1");
    const injectedErr = document.querySelector(
      'script[src*="accounts.google.com/gsi/client"]',
    ) as HTMLScriptElement;
    expect(injectedErr).toBeTruthy();
    injectedErr.onerror?.(new Event("error"));
    await expect(errPromise).rejects.toThrow("Could not load Google sign-in script.");
    injectedErr.remove();

    // Script injection load with missing oauth2
    const missingPromise = requestGooglePhotosAccessToken("cid-2");
    const injectedOk = document.querySelector(
      'script[src*="accounts.google.com/gsi/client"]',
    ) as HTMLScriptElement;
    injectedOk.onload?.(new Event("load"));
    await expect(missingPromise).rejects.toThrow(
      "Google Photos sign-in is not available in this browser.",
    );

    // Existing script element waits for load event and handles callback error
    const existingPromise = requestGooglePhotosAccessToken("cid-3");
    window.google = {
      accounts: {
        oauth2: {
          initTokenClient: (cfg) => ({
            requestAccessToken: () => {
              cfg.callback({ error: "access_denied" });
            },
          }),
        },
      },
    };
    injectedOk.dispatchEvent(new Event("load"));
    await expect(existingPromise).rejects.toThrow("access_denied");
  });

  it("handles missing picker session, timer polling, timeout, and cancellation in pickGooglePhotosVideo", async () => {
    window.google = {
      accounts: {
        oauth2: {
          initTokenClient: (cfg) => ({
            requestAccessToken: () => {
              cfg.callback({ access_token: "ya29.helper-token" });
            },
          }),
        },
      },
    };
    vi.spyOn(window, "open").mockReturnValue(null);

    // Already cancelled before start
    await expect(
      pickGooglePhotosVideo({ clientId: "cid", isCancelled: () => true }),
    ).resolves.toBeNull();

    // Missing picker_uri / session_id
    vi.spyOn(api, "createGooglePhotosSession").mockResolvedValueOnce({
      session_id: "",
      picker_uri: "",
    });
    await expect(
      pickGooglePhotosVideo({ clientId: "cid", isCancelled: () => false }),
    ).rejects.toThrow("Google Photos did not return a picker session.");

    // Timeout while polling via interval
    vi.spyOn(api, "createGooglePhotosSession").mockResolvedValueOnce({
      session_id: "sess_timeout",
      picker_uri: "https://photospicker.google.com/v1/session/sess_timeout",
    });
    vi.spyOn(api, "pollGooglePhotosSession").mockResolvedValue({
      session_id: "sess_timeout",
      media_items_set: false,
      item: null,
    });
    await expect(
      pickGooglePhotosVideo({
        clientId: "cid",
        isCancelled: () => false,
        pollIntervalMs: 5,
        timeoutMs: 25,
      }),
    ).rejects.toThrow("Timed out waiting for a video selection in Google Photos.");

    // Timer-driven happy path without visibilitychange
    vi.spyOn(api, "createGooglePhotosSession").mockResolvedValueOnce({
      session_id: "sess_ok",
      picker_uri: "https://photospicker.google.com/v1/session/sess_ok",
    });
    vi.spyOn(api, "pollGooglePhotosSession").mockResolvedValueOnce({
      session_id: "sess_ok",
      media_items_set: true,
      item: {
        id: "vid_1",
        type: "VIDEO",
        filename: "finals.mp4",
        mime_type: "video/mp4",
        base_url: "https://lh3.googleusercontent.com/lr/finals",
      },
    });
    const onPickerReady = vi.fn();
    const res = await pickGooglePhotosVideo({
      clientId: "cid",
      isCancelled: () => false,
      onPickerReady,
      pollIntervalMs: 5,
      timeoutMs: 500,
    });
    expect(onPickerReady).toHaveBeenCalledWith(
      "https://photospicker.google.com/v1/session/sess_ok",
    );
    expect(res).toEqual({
      accessToken: "ya29.helper-token",
      item: {
        id: "vid_1",
        type: "VIDEO",
        filename: "finals.mp4",
        mime_type: "video/mp4",
        base_url: "https://lh3.googleusercontent.com/lr/finals",
      },
    });
  });

  it("shares a rendered highlight reel via 1-tap Share button with clipboard fallback", async () => {
    vi.spyOn(api, "planHighlightReel").mockResolvedValue({
      match_id: "mc9_semifinal",
      athlete_a_name: "Alex",
      athlete_b_name: "Rival",
      total_duration_sec: 12.0,
      video_source: "local",
      clips: [
        {
          event_id: "e1",
          start_sec: 10,
          end_sec: 22,
          duration_sec: 12,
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
    vi.spyOn(api, "createHighlightReel").mockResolvedValue({
      job_id: "job_ready",
      match_id: "mc9_semifinal",
      status: "completed",
      cached: false,
      progress: 100,
      stage: "Ready",
      filename: "reel_9x16.mp4",
      aspect_ratio: "9:16",
      clip_count: 1,
      duration_sec: 12,
      url: "/api/matches/mc9_semifinal/media/reel_9x16.mp4",
      download_url: "/api/matches/mc9_semifinal/media/reel_9x16.mp4?download=1",
    });
    const createShareSpy = vi.spyOn(api, "createShareLink").mockResolvedValue({
      token: "tok123",
      match_id: "mc9_semifinal",
      share_path: "/share/tok123",
      share_url: "https://rollmetrics.ca/share/tok123",
    });
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, "clipboard", {
      value: { writeText },
      configurable: true,
    });

    render(<HighlightReelModal match={SAMPLE_MATCH} onClose={vi.fn()} />);

    await waitFor(() => {
      expect(screen.getByTestId("reel-generate-btn")).not.toBeDisabled();
    });
    fireEvent.click(screen.getByTestId("reel-generate-btn"));

    await waitFor(() => {
      expect(screen.getByTestId("reel-share-btn")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByTestId("reel-share-btn"));
    await waitFor(() => {
      expect(createShareSpy).toHaveBeenCalledWith("mc9_semifinal");
      expect(screen.getByTestId("reel-share-btn")).toHaveTextContent("Link Copied");
    });
    expect(writeText).toHaveBeenCalledWith(expect.stringContaining("/share/tok123?tab=reel"));
  });
});

