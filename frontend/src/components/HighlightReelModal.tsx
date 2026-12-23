import { type FormEvent, useEffect, useMemo, useRef, useState } from "react";
import { api, withAuthUrl } from "../api";
import { pickGooglePhotosVideo } from "../googlePhotos";
import {
  acquireUploadWakeLock,
  formatUploadProgressLabel,
  putFileResumable,
} from "../upload";
import type {
  HighlightAspectRatio,
  HighlightAthleteFilter,
  HighlightMusicTrack,
  HighlightReelClip,
  HighlightReelJobResponse,
  ShowcaseMatch,
} from "../types";

const MUSIC_TRACK_OPTIONS: { id: HighlightMusicTrack; label: string }[] = [
  { id: "boom_bap", label: "90s Boom-Bap" },
  { id: "gritty_phonk", label: "Dark Phonk" },
  { id: "kinetic_drive", label: "Kinetic Drive" },
  { id: "none", label: "No Music" },
];

interface HighlightReelModalProps {
  match: ShowcaseMatch;
  onClose: () => void;
  onReelReady?: (matchId: string, reel: HighlightReelJobResponse) => void;
  googleClientId?: string;
  defaultCustomizeOpen?: boolean;
}

function fmtSec(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const mins = Math.floor(s / 60);
  const rem = s % 60;
  return `${mins}:${rem.toString().padStart(2, "0")}`;
}

function withReelVersion(url: string, createdAt?: number): string {
  if (!url || !createdAt || !Number.isFinite(createdAt) || createdAt <= 0 || url.includes("v=")) {
    return url;
  }
  const sep = url.includes("?") ? "&" : "?";
  return `${url}${sep}v=${Math.round(createdAt)}`;
}

export function HighlightReelModal({
  match,
  onClose,
  onReelReady,
  googleClientId,
  defaultCustomizeOpen = false,
}: HighlightReelModalProps) {
  const [athleteFilter, setAthleteFilter] = useState<HighlightAthleteFilter>("both");
  const [aspectRatio, setAspectRatio] = useState<HighlightAspectRatio>("9:16");
  const [smartCrop, setSmartCrop] = useState<boolean>(true);
  const [keepAudio, setKeepAudio] = useState<boolean>(true);
  const [showOverlays, setShowOverlays] = useState<boolean>(false);
  const [showWatermark, setShowWatermark] = useState<boolean>(true);
  const [musicTrack, setMusicTrack] = useState<HighlightMusicTrack>("boom_bap");
  const [includeAll, setIncludeAll] = useState<boolean>(false);

  const [clips, setClips] = useState<HighlightReelClip[]>([]);
  const [expandedClipIdx, setExpandedClipIdx] = useState<number | null>(null);
  const [savedReels, setSavedReels] = useState<HighlightReelJobResponse[]>([]);
  const [videoSource, setVideoSource] = useState<
    "local" | "gcs" | "youtube" | "unavailable" | null
  >(null);
  const [youtubeUrl, setYoutubeUrl] = useState<string>("");
  const [loadingPlan, setLoadingPlan] = useState<boolean>(true);
  const [planError, setPlanError] = useState<string>("");

  const [job, setJob] = useState<HighlightReelJobResponse | null>(null);
  const [submitting, setSubmitting] = useState<boolean>(false);
  const [renderError, setRenderError] = useState<string>("");
  const [attaching, setAttaching] = useState<boolean>(false);
  const [attachProgress, setAttachProgress] = useState<number>(0);
  const [attachStage, setAttachStage] = useState<string>("");
  const [attachedNotice, setAttachedNotice] = useState<string>("");
  const [shareStatus, setShareStatus] = useState<string>("");
  const [attachedVideoPath, setAttachedVideoPath] = useState<string | null>(null);
  const [resolvedGoogleClientId, setResolvedGoogleClientId] = useState<string>(
    googleClientId?.trim() || "",
  );
  const [photosPickerUri, setPhotosPickerUri] = useState<string>("");
  const [driveFormOpen, setDriveFormOpen] = useState<boolean>(false);
  const [driveUrl, setDriveUrl] = useState<string>("");
  const attachInputRef = useRef<HTMLInputElement | null>(null);
  const pollTimerRef = useRef<number | null>(null);
  const photosCancelRef = useRef<boolean>(false);
  const photosAbortRef = useRef<AbortController | null>(null);
  const mountedRef = useRef<boolean>(true);
  const onReelReadyRef = useRef(onReelReady);
  onReelReadyRef.current = onReelReady;

  const clearPoll = () => {
    if (pollTimerRef.current !== null) {
      window.clearTimeout(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  };

  useEffect(() => {
    let cancelled = false;
    clearPoll();
    setJob(null);
    setRenderError("");
    setAttachedNotice("");
    setAttachedVideoPath(null);
    setDriveFormOpen(false);
    setDriveUrl("");
    setLoadingPlan(true);
    setPlanError("");
    api
      .planHighlightReel(match.id, {
        athlete_filter: athleteFilter,
        include_all: includeAll,
      })
      .then((res) => {
        if (cancelled) return;
        setClips(res.clips || []);
        const reels = res.saved_reels || [];
        setSavedReels(reels);
        setVideoSource(res.video_source ?? null);
        setYoutubeUrl(res.youtube_url || "");
        if (reels.length > 0) {
          setJob({ ...reels[0], cached: true });
          onReelReadyRef.current?.(match.id, reels[0]);
        }
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setPlanError((err as Error)?.message || "Could not load highlight clips.");
      })
      .finally(() => {
        if (!cancelled) setLoadingPlan(false);
      });
    return () => {
      cancelled = true;
    };
  }, [match.id, athleteFilter, includeAll]);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      photosCancelRef.current = true;
      photosAbortRef.current?.abort();
      photosAbortRef.current = null;
      clearPoll();
    };
  }, []);

  const selectedClips = useMemo(() => clips.filter((c) => c.selected), [clips]);
  const totalSelectedDuration = useMemo(
    () =>
      Math.round(
        selectedClips.reduce((acc, c) => acc + Math.max(0.5, c.end_sec - c.start_sec), 0) * 10,
      ) / 10,
    [selectedClips],
  );

  const toggleClip = (idx: number) => {
    setClips((prev) =>
      prev.map((clip, i) => (i === idx ? { ...clip, selected: !clip.selected } : clip)),
    );
  };

  const nudgeClipTrim = (idx: number, edge: "start" | "end", deltaSec: number) => {
    const maxSec =
      Number.isFinite(match.video_duration_sec) && match.video_duration_sec > 0
        ? match.video_duration_sec
        : Number.POSITIVE_INFINITY;
    setClips((prev) =>
      prev.map((clip, i) => {
        if (i !== idx) return clip;
        let nextStart = clip.start_sec;
        let nextEnd = clip.end_sec;
        if (edge === "start") {
          nextStart = Math.max(0, Math.min(clip.end_sec - 1, clip.start_sec + deltaSec));
        } else {
          nextEnd = Math.min(maxSec, Math.max(clip.start_sec + 1, clip.end_sec + deltaSec));
        }
        nextStart = Math.round(nextStart * 10) / 10;
        nextEnd = Math.round(nextEnd * 10) / 10;
        const nextDur = Math.round(Math.max(1, nextEnd - nextStart) * 10) / 10;
        return {
          ...clip,
          start_sec: nextStart,
          end_sec: nextEnd,
          duration_sec: nextDur,
        };
      }),
    );
  };

  const rememberCompletedReel = (completed: HighlightReelJobResponse) => {
    if (completed.status !== "completed" || !completed.url) return;
    setSavedReels((prev) => [
      completed,
      ...prev.filter((r) => r.filename !== completed.filename),
    ]);
    onReelReadyRef.current?.(match.id, completed);
  };

  const pollJob = (jobId: string) => {
    clearPoll();
    if (!mountedRef.current) return;
    pollTimerRef.current = window.setTimeout(async () => {
      if (!mountedRef.current) return;
      try {
        const next = await api.getHighlightReelJob(jobId);
        if (!mountedRef.current) return;
        setJob(next);
        if (next.status === "queued" || next.status === "rendering") {
          pollJob(jobId);
        } else if (next.status === "completed") {
          rememberCompletedReel(next);
        } else if (next.status === "failed") {
          setRenderError(next.error || "Highlight reel render failed.");
        }
      } catch (err) {
        if (!mountedRef.current) return;
        setRenderError((err as Error)?.message || "Failed to check render progress.");
      }
    }, 800);
  };

  const handleGenerate = async (videoPathOverride?: string, forceRemake = false) => {
    if (selectedClips.length === 0) {
      setRenderError("Select at least one clip to generate a highlight reel.");
      return;
    }
    clearPoll();
    setSubmitting(true);
    setRenderError("");
    setJob(null);
    const resolvedVideoPath =
      videoPathOverride !== undefined ? videoPathOverride : (attachedVideoPath ?? match.video_path);
    try {
      const created = await api.createHighlightReel({
        match_id: match.id,
        video_path: resolvedVideoPath,
        aspect_ratio: aspectRatio,
        athlete_filter: athleteFilter,
        smart_crop: smartCrop,
        keep_audio: keepAudio,
        show_overlays: showOverlays,
        show_watermark: showWatermark,
        music_track: musicTrack,
        include_all: includeAll,
        ...(forceRemake ? { force_remake: true } : {}),
        clips: clips.map((c) => ({
          event_id: c.event_id,
          start_sec: c.start_sec,
          end_sec: c.end_sec,
          actor: c.actor,
          actor_name: c.actor_name,
          call: c.call,
          detail: c.detail,
          score_label: c.score_label,
          selected: c.selected,
        })),
      });
      setJob(created);
      if (created.status === "queued" || created.status === "rendering") {
        pollJob(created.job_id);
      } else if (created.status === "completed") {
        rememberCompletedReel(created);
      } else if (created.status === "failed") {
        setRenderError(created.error || "Highlight reel render failed.");
      }
    } catch (err) {
      setRenderError((err as Error)?.message || "Could not start highlight reel render.");
    } finally {
      setSubmitting(false);
    }
  };

  const applyAttachedVideoResult = (attached: {
    match: ShowcaseMatch;
    video_source: "local" | "gcs" | "youtube" | "unavailable";
    youtube_url?: string;
  }) => {
    const nextVideoPath = attached.match?.video_path || "";
    setVideoSource(attached.video_source);
    if (attached.youtube_url) {
      setYoutubeUrl(attached.youtube_url);
    }
    setAttachedVideoPath(nextVideoPath);
    setAttachProgress(100);
    setAttachedNotice("Source MP4 attached. Your existing timestamps are preserved.");
    setAttaching(false);
    if (selectedClips.length > 0) {
      void handleGenerate(nextVideoPath);
    }
  };

  const handleCancelGooglePhotos = () => {
    photosCancelRef.current = true;
    photosAbortRef.current?.abort();
    photosAbortRef.current = null;
    setPhotosPickerUri("");
    setAttaching(false);
    setAttachProgress(0);
    setAttachStage("");
  };

  const handleAttachGooglePhotos = async () => {
    clearPoll();
    photosAbortRef.current?.abort();
    const controller = new AbortController();
    photosAbortRef.current = controller;
    photosCancelRef.current = false;
    setDriveFormOpen(false);
    setAttaching(true);
    setAttachProgress(10);
    setAttachStage("Connecting to Google Photos...");
    setPhotosPickerUri("");
    setRenderError("");
    setAttachedNotice("");
    const releaseWakeLock = acquireUploadWakeLock();
    try {
      let clientId = (googleClientId || resolvedGoogleClientId).trim();
      if (!clientId) {
        const authCfg = await api.getAuthConfig();
        if (!mountedRef.current || photosCancelRef.current || controller.signal.aborted) return;
        clientId = authCfg?.google_client_id?.trim() || "";
        if (clientId) {
          setResolvedGoogleClientId(clientId);
        }
      }
      if (!clientId) {
        throw new Error("Google Photos import is not configured on this server.");
      }

      const picked = await pickGooglePhotosVideo({
        clientId,
        isCancelled: () =>
          photosCancelRef.current || !mountedRef.current || controller.signal.aborted,
        signal: controller.signal,
        onPickerReady: (pickerUri) => {
          if (!mountedRef.current || photosCancelRef.current || controller.signal.aborted) return;
          setPhotosPickerUri(pickerUri);
          setAttachProgress(25);
          setAttachStage("Select a video in Google Photos, then return here.");
        },
      });

      if (!mountedRef.current || photosCancelRef.current || controller.signal.aborted || !picked) {
        return;
      }

      const filename = picked.item.filename || "google_photos_match.mp4";
      setPhotosPickerUri("");
      setAttachProgress(60);
      setAttachStage(`Importing ${filename} from Google Photos...`);

      const attached = await api.attachMatchVideoGooglePhotos(match.id, {
        access_token: picked.accessToken,
        base_url: picked.item.base_url,
        filename,
      });

      if (!mountedRef.current || photosCancelRef.current || controller.signal.aborted) return;
      applyAttachedVideoResult(attached);
    } catch (err) {
      if (mountedRef.current && !photosCancelRef.current && !controller.signal.aborted) {
        setRenderError((err as Error)?.message || "Could not attach video from Google Photos.");
      }
    } finally {
      releaseWakeLock();
      if (photosAbortRef.current === controller) {
        photosAbortRef.current = null;
      }
      if (mountedRef.current && photosAbortRef.current === null) {
        setPhotosPickerUri("");
        setAttaching(false);
      }
    }
  };

  const handleAttachGoogleDrive = async (e?: FormEvent) => {
    e?.preventDefault();
    const trimmedUrl = driveUrl.trim();
    if (!trimmedUrl) {
      setRenderError("Paste a shared Google Drive video link.");
      return;
    }
    clearPoll();
    setAttaching(true);
    setAttachProgress(35);
    setAttachStage("Downloading video from Google Drive...");
    setPhotosPickerUri("");
    setRenderError("");
    setAttachedNotice("");
    const releaseWakeLock = acquireUploadWakeLock();
    try {
      const attached = await api.attachMatchVideoGoogleDrive(match.id, {
        drive_url: trimmedUrl,
      });
      if (!mountedRef.current) return;
      setDriveUrl("");
      setDriveFormOpen(false);
      applyAttachedVideoResult(attached);
    } catch (err) {
      if (mountedRef.current) {
        setRenderError((err as Error)?.message || "Could not attach video from Google Drive.");
      }
    } finally {
      releaseWakeLock();
      if (mountedRef.current) {
        setAttaching(false);
      }
    }
  };

  const handleAttachFile = async (file: File) => {
    clearPoll();
    setDriveFormOpen(false);
    setAttaching(true);
    setAttachProgress(0);
    setAttachStage("Preparing video upload...");
    setPhotosPickerUri("");
    setRenderError("");
    setAttachedNotice("");
    const releaseWakeLock = acquireUploadWakeLock();
    try {
      const init = await api.initAttachMatchVideo(match.id, {
        filename: file.name,
        content_type: file.type || "video/mp4",
        size_bytes: file.size,
      });
      let attached: {
        match: ShowcaseMatch;
        video_source: "local" | "gcs" | "youtube" | "unavailable";
        youtube_url?: string;
      };
      if (init.upload_strategy === "gcs_resumable") {
        await putFileResumable({
          url: init.upload_url,
          headers: init.headers,
          file,
          chunkSizeBytes: init.chunk_size_bytes,
          onProgress: ({ loaded, total, pct, etaSec }) => {
            if (!mountedRef.current) return;
            setAttachProgress(pct);
            setAttachStage(formatUploadProgressLabel(loaded, total, pct, etaSec));
          },
          onStatus: (_state, msg) => {
            if (mountedRef.current) setAttachStage(msg);
          },
        });
        if (mountedRef.current) {
          setAttachProgress(96);
          setAttachStage("Linking MP4 to match...");
        }
        attached = await api.attachMatchVideo(match.id, { gcs_object: init.gcs_object });
      } else if (init.upload_strategy === "gcs_signed_put") {
        setAttachStage(`Uploading ${file.name}...`);
        const putResp = await fetch(init.upload_url, {
          method: "PUT",
          headers: init.headers,
          body: file,
        });
        if (!putResp.ok) {
          throw new Error(`Direct upload failed (${putResp.status})`);
        }
        if (mountedRef.current) {
          setAttachProgress(96);
          setAttachStage("Linking MP4 to match...");
        }
        attached = await api.attachMatchVideo(match.id, { gcs_object: init.gcs_object });
      } else {
        setAttachProgress(45);
        setAttachStage(`Uploading ${file.name}...`);
        attached = await api.attachMatchVideoFile(match.id, file);
      }

      if (!mountedRef.current) return;
      applyAttachedVideoResult(attached);
    } catch (err) {
      if (mountedRef.current) {
        setRenderError((err as Error)?.message || "Could not attach source video.");
      }
    } finally {
      releaseWakeLock();
      if (mountedRef.current) {
        setAttaching(false);
      }
      if (attachInputRef.current) {
        attachInputRef.current.value = "";
      }
    }
  };

  const isRendering = submitting || job?.status === "queued" || job?.status === "rendering";
  const isReady = job?.status === "completed" && Boolean(job.url);
  const needsSourceAttach =
    !loadingPlan &&
    !planError &&
    !attaching &&
    !isRendering &&
    !isReady &&
    !renderError &&
    (videoSource === "youtube" || videoSource === "unavailable");

  const renderSoundtrackRow = () => (
    <div className="highlight-control-group">
      <span className="highlight-control-label">Music</span>
      <div className="highlight-pill-row">
        {MUSIC_TRACK_OPTIONS.map((opt) => (
          <button
            key={opt.id}
            type="button"
            className={`mini-btn ${musicTrack === opt.id ? "active-pill" : ""}`}
            data-testid={`reel-music-${opt.id}`}
            onClick={() => setMusicTrack(opt.id)}
          >
            {opt.label}
          </button>
        ))}
      </div>
    </div>
  );

  const renderAttachActions = (opts?: { showYoutubeLink?: boolean; disabled?: boolean }) => {
    const isDisabled = Boolean(opts?.disabled || attaching || isRendering);
    return (
      <>
        <div className="highlight-banner-actions">
          <button
            type="button"
            className="mini-btn highlight-attach-btn"
            data-testid="reel-attach-btn"
            disabled={isDisabled}
            onClick={() => attachInputRef.current?.click()}
          >
            Attach MP4
          </button>
          <button
            type="button"
            className="mini-btn highlight-attach-btn"
            data-testid="reel-attach-photos-btn"
            disabled={isDisabled}
            onClick={() => void handleAttachGooglePhotos()}
          >
            Google Photos
          </button>
          <button
            type="button"
            className={`mini-btn highlight-attach-btn ${driveFormOpen ? "active-pill" : ""}`}
            data-testid="reel-attach-drive-btn"
            disabled={isDisabled}
            onClick={() => setDriveFormOpen((prev) => !prev)}
          >
            Google Drive
          </button>
          {opts?.showYoutubeLink && youtubeUrl && (
            <a
              href={youtubeUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="highlight-error-link"
              data-testid="reel-error-youtube-link"
            >
              Open YouTube source
            </a>
          )}
        </div>
        {driveFormOpen && (
          <form
            className="highlight-drive-row"
            data-testid="reel-attach-drive-form"
            onSubmit={(e) => void handleAttachGoogleDrive(e)}
          >
            <input
              type="text"
              inputMode="url"
              autoComplete="off"
              spellCheck={false}
              className="highlight-drive-input"
              aria-label="Google Drive video link"
              placeholder="Paste shared Google Drive video link..."
              data-testid="reel-attach-drive-input"
              value={driveUrl}
              disabled={isDisabled}
              onChange={(e) => setDriveUrl(e.target.value)}
            />
            <div className="highlight-drive-actions">
              <button
                type="submit"
                className="mini-btn highlight-attach-btn"
                data-testid="reel-attach-drive-submit"
                disabled={isDisabled}
              >
                Attach
              </button>
              <button
                type="button"
                className="mini-btn"
                data-testid="reel-attach-drive-cancel"
                disabled={isDisabled}
                onClick={() => {
                  setDriveFormOpen(false);
                  setDriveUrl("");
                }}
              >
                Cancel
              </button>
            </div>
          </form>
        )}
      </>
    );
  };

  return (
    <div className="overlay-backdrop" onClick={onClose}>
      <div
        className="lightbox-card highlight-reel-modal"
        data-testid="highlight-reel-modal"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="lightbox-header">
          <div style={{ minWidth: 0 }}>
            <div className="lightbox-title">Highlight Reel</div>
            <div className="reference-modal-sub">
              {match.athlete_a.name} vs {match.athlete_b.name}
            </div>
          </div>
          <button
            type="button"
            className="mini-btn"
            data-testid="close-highlight-reel-btn"
            onClick={onClose}
          >
            Close
          </button>
        </div>

        <input
          ref={attachInputRef}
          type="file"
          accept="video/mp4,video/quicktime,video/webm,.mp4,.mov,.m4v,.mkv,.webm"
          style={{ display: "none" }}
          data-testid="reel-attach-input"
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) {
              void handleAttachFile(file);
            }
          }}
        />

        {loadingPlan && (
          <div className="highlight-empty-state">Selecting top match moments...</div>
        )}

        {!loadingPlan && planError && (
          <div className="highlight-error-banner" role="alert">
            {planError}
          </div>
        )}

        {attaching && (
          <div className="highlight-progress-box" data-testid="reel-attach-progress">
            <div className="highlight-progress-meta">
              <span>{attachStage || "Uploading MP4..."}</span>
              <span>{attachProgress}%</span>
            </div>
            <div className="upload-progress-track">
              <div
                className="upload-progress-fill"
                style={{ width: `${Math.max(5, attachProgress)}%` }}
              />
            </div>
            {photosPickerUri && (
              <div className="highlight-photos-actions">
                <a
                  href={photosPickerUri}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="mini-btn highlight-attach-btn"
                  data-testid="reel-photos-picker-link"
                >
                  Open Google Photos
                </a>
                <button
                  type="button"
                  className="mini-btn"
                  data-testid="reel-photos-cancel-btn"
                  onClick={handleCancelGooglePhotos}
                >
                  Cancel
                </button>
              </div>
            )}
          </div>
        )}

        {attachedNotice && !attaching && !renderError && (
          <div className="highlight-success-banner" data-testid="reel-attach-success">
            {attachedNotice}
          </div>
        )}

        {isRendering && (
          <div className="highlight-progress-box" data-testid="reel-progress-box">
            <div className="highlight-progress-meta">
              <span>{job?.stage || "Making your highlight reel..."}</span>
              <span>{job?.progress ?? 5}%</span>
            </div>
            <div className="upload-progress-track">
              <div
                className="upload-progress-fill"
                style={{ width: `${Math.max(5, job?.progress ?? 5)}%` }}
              />
            </div>
          </div>
        )}

        {needsSourceAttach && videoSource === "unavailable" && (
          <div className="highlight-error-banner" role="alert" data-testid="reel-source-notice">
            <div>
              Source MP4 is unavailable for this match. Attach the video file to make a highlight
              reel.
            </div>
            {renderAttachActions()}
          </div>
        )}

        {renderError && (
          <div className="highlight-error-banner" role="alert" data-testid="reel-error">
            <div>{renderError}</div>
            {renderAttachActions({ showYoutubeLink: true, disabled: attaching || isRendering })}
          </div>
        )}

        {isReady && job && (
          <div className="highlight-preview-box" data-testid="reel-preview-box">
            <video
              key={`${job.filename}-${job.created_at ?? ""}`}
              controls
              playsInline
              preload="metadata"
              className={`highlight-preview-video ${job.aspect_ratio === "9:16" ? "vertical" : "landscape"}`}
              data-testid="reel-preview-video"
              src={withAuthUrl(withReelVersion(job.url, job.created_at))}
            />
            <div className="highlight-preview-actions">
              <a
                href={withAuthUrl(job.download_url)}
                download={job.filename}
                className="inline-reel-download-btn"
                data-testid="reel-download-btn"
              >
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                  <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                  <polyline points="7 10 12 15 17 10" />
                  <line x1="12" y1="15" x2="12" y2="3" />
                </svg>
                <span>Download</span>
              </a>
              <button
                type="button"
                className="inline-reel-edit-btn"
                data-testid="reel-share-btn"
                disabled={shareStatus === "sharing"}
                onClick={async () => {
                  setShareStatus("sharing");
                  try {
                    const res = await api.createShareLink(match.id);
                    void api.trackFunnelEvent("reel_shared", match.id);
                    const origin = typeof window !== "undefined" ? window.location.origin : "";
                    const base = origin.startsWith("http") ? `${origin}${res.share_path}` : res.share_url;
                    const reelShareUrl = `${base}?tab=reel`;
                    const shareTitle = `${match.athlete_a.name} vs. ${match.athlete_b.name} | RollMetrics`;
                    if (typeof navigator !== "undefined" && typeof navigator.share === "function") {
                      await navigator.share({
                        title: shareTitle,
                        text: `Watch the RollMetrics match highlight reel: ${match.athlete_a.name} vs. ${match.athlete_b.name}`,
                        url: reelShareUrl,
                      });
                      setShareStatus("shared");
                    } else {
                      await navigator.clipboard?.writeText?.(reelShareUrl).catch(() => {});
                      setShareStatus("copied");
                    }
                  } catch {
                    setShareStatus("error");
                  } finally {
                    window.setTimeout(() => {
                      if (mountedRef.current) setShareStatus("");
                    }, 2400);
                  }
                }}
              >
                {shareStatus === "copied"
                  ? "Link Copied"
                  : shareStatus === "shared"
                    ? "Shared"
                    : shareStatus === "sharing"
                      ? "Sharing..."
                      : "Share"}
              </button>
              <button
                type="button"
                className="inline-reel-edit-btn"
                data-testid="reel-generate-btn"
                disabled={attaching || isRendering || loadingPlan || selectedClips.length === 0}
                onClick={() => void handleGenerate(undefined, true)}
              >
                Remake
              </button>
            </div>
          </div>
        )}

        {!loadingPlan && !planError && !isReady && (
          <div className="highlight-quick-stage" data-testid="reel-quick-stage">
            <div className="highlight-quick-summary">
              {clips.length > 0
                ? "Auto-cuts the best moments into a vertical highlight reel."
                : "No highlight moments detected yet."}
            </div>

            <button
              type="button"
              className="highlight-primary-cta"
              data-testid="reel-generate-btn"
              disabled={
                attaching ||
                isRendering ||
                loadingPlan ||
                selectedClips.length === 0 ||
                videoSource === "unavailable"
              }
              onClick={() => void handleGenerate()}
            >
              {attaching
                ? "Attaching MP4..."
                : isRendering
                  ? "Making Reel..."
                  : "Make Highlight Reel"}
            </button>
          </div>
        )}

        {needsSourceAttach && videoSource === "youtube" && (
          <div className="highlight-info-banner" data-testid="reel-source-notice">
            <div>Optional: attach a local MP4 for faster rendering.</div>
            {renderAttachActions()}
          </div>
        )}

        {!loadingPlan && !planError && (
          <details
            className="highlight-customize-details"
            data-testid="reel-customize-details"
            open={defaultCustomizeOpen || undefined}
          >
            <summary className="highlight-advanced-summary" data-testid="reel-customize-toggle">
              Customize clips & options
            </summary>
            <div className="highlight-customize-body">
              {renderSoundtrackRow()}

              <div className="highlight-control-group">
                <span className="highlight-control-label">Format</span>
                <div className="highlight-pill-row">
                  <button
                    type="button"
                    className={`mini-btn ${aspectRatio === "9:16" ? "active-pill" : ""}`}
                    data-testid="reel-aspect-916"
                    onClick={() => setAspectRatio("9:16")}
                  >
                    9:16 Vertical
                  </button>
                  <button
                    type="button"
                    className={`mini-btn ${aspectRatio === "16:9" ? "active-pill" : ""}`}
                    data-testid="reel-aspect-169"
                    onClick={() => setAspectRatio("16:9")}
                  >
                    16:9 Landscape
                  </button>
                </div>
              </div>

              <div className="highlight-control-group">
                <span className="highlight-control-label">Focus Athlete</span>
                <div className="highlight-pill-row">
                  <button
                    type="button"
                    className={`mini-btn ${athleteFilter === "both" ? "active-pill" : ""}`}
                    data-testid="reel-filter-both"
                    onClick={() => setAthleteFilter("both")}
                  >
                    Both
                  </button>
                  <button
                    type="button"
                    className={`mini-btn ${athleteFilter === "A" ? "active-pill" : ""}`}
                    data-testid="reel-filter-a"
                    onClick={() => setAthleteFilter("A")}
                  >
                    {match.athlete_a.name}
                  </button>
                  <button
                    type="button"
                    className={`mini-btn ${athleteFilter === "B" ? "active-pill" : ""}`}
                    data-testid="reel-filter-b"
                    onClick={() => setAthleteFilter("B")}
                  >
                    {match.athlete_b.name}
                  </button>
                </div>
              </div>

              <div className="highlight-clips-section">
                <div className="highlight-clips-header">
                  <span>
                    Clips ({selectedClips.length}/{clips.length})
                  </span>
                  <span data-testid="reel-total-duration">
                    Est. {totalSelectedDuration.toFixed(1)}s
                  </span>
                </div>
                <div className="highlight-clip-list" data-testid="reel-clip-list">
                  {clips.map((clip, idx) => (
                    <div
                      key={`${clip.event_id}-${idx}`}
                      className={`highlight-clip-row ${clip.selected ? "selected" : ""}`}
                    >
                      <input
                        type="checkbox"
                        checked={clip.selected}
                        aria-label={`Include ${clip.call}`}
                        data-testid={`reel-clip-checkbox-${idx}`}
                        onChange={() => toggleClip(idx)}
                      />
                      <div className="highlight-clip-main">
                        <div className="highlight-clip-top">
                          <strong>{clip.call}</strong>
                          <div className="highlight-clip-top-right">
                            <span
                              className="highlight-clip-time"
                              data-testid={`reel-clip-time-${idx}`}
                            >
                              {fmtSec(clip.start_sec)} - {fmtSec(clip.end_sec)}
                            </span>
                            <span className="highlight-clip-dur">
                              {clip.duration_sec.toFixed(1)}s
                            </span>
                            <button
                              type="button"
                              className="highlight-trim-btn"
                              data-testid={`reel-clip-trim-toggle-${idx}`}
                              aria-expanded={expandedClipIdx === idx}
                              onClick={() =>
                                setExpandedClipIdx((prev) => (prev === idx ? null : idx))
                              }
                            >
                              {expandedClipIdx === idx ? "Done" : "Trim"}
                            </button>
                          </div>
                        </div>
                        {expandedClipIdx === idx && (
                          <div className="highlight-clip-trim-row">
                            <span className="highlight-trim-group">
                              <span className="highlight-trim-label">In</span>
                              <button
                                type="button"
                                className="highlight-trim-btn"
                                data-testid={`reel-clip-trim-start-minus-${idx}`}
                                aria-label={`Trim clip ${idx + 1} start earlier by 1 second`}
                                onClick={() => nudgeClipTrim(idx, "start", -1)}
                              >
                                -1s
                              </button>
                              <button
                                type="button"
                                className="highlight-trim-btn"
                                data-testid={`reel-clip-trim-start-plus-${idx}`}
                                aria-label={`Trim clip ${idx + 1} start later by 1 second`}
                                onClick={() => nudgeClipTrim(idx, "start", 1)}
                              >
                                +1s
                              </button>
                            </span>
                            <span className="highlight-trim-group">
                              <span className="highlight-trim-label">Out</span>
                              <button
                                type="button"
                                className="highlight-trim-btn"
                                data-testid={`reel-clip-trim-end-minus-${idx}`}
                                aria-label={`Trim clip ${idx + 1} end earlier by 1 second`}
                                onClick={() => nudgeClipTrim(idx, "end", -1)}
                              >
                                -1s
                              </button>
                              <button
                                type="button"
                                className="highlight-trim-btn"
                                data-testid={`reel-clip-trim-end-plus-${idx}`}
                                aria-label={`Trim clip ${idx + 1} end later by 1 second`}
                                onClick={() => nudgeClipTrim(idx, "end", 1)}
                              >
                                +1s
                              </button>
                            </span>
                          </div>
                        )}
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {savedReels.length > 1 && (
                <div className="highlight-saved-bar" data-testid="reel-saved-list">
                  <span className="highlight-control-label">Saved Reels</span>
                  <div className="highlight-pill-row">
                    {savedReels.map((reel) => (
                      <button
                        key={reel.filename}
                        type="button"
                        className={`mini-btn ${job?.filename === reel.filename ? "active-pill" : ""}`}
                        onClick={() => setJob({ ...reel, cached: true })}
                      >
                        {reel.aspect_ratio} · {reel.duration_sec.toFixed(1)}s
                      </button>
                    ))}
                  </div>
                </div>
              )}

              <div className="highlight-toggles" data-testid="reel-options-details">
                <label className="highlight-toggle-item">
                  <input
                    type="checkbox"
                    checked={smartCrop}
                    data-testid="reel-toggle-crop"
                    onChange={(e) => setSmartCrop(e.target.checked)}
                  />
                  <span>Follow action</span>
                </label>
                <label className="highlight-toggle-item">
                  <input
                    type="checkbox"
                    checked={keepAudio}
                    data-testid="reel-toggle-audio"
                    onChange={(e) => setKeepAudio(e.target.checked)}
                  />
                  <span>Keep mat audio</span>
                </label>
                <label className="highlight-toggle-item">
                  <input
                    type="checkbox"
                    checked={showOverlays}
                    data-testid="reel-toggle-overlays"
                    onChange={(e) => setShowOverlays(e.target.checked)}
                  />
                  <span>Move tags</span>
                </label>
                <label className="highlight-toggle-item">
                  <input
                    type="checkbox"
                    checked={showWatermark}
                    data-testid="reel-toggle-watermark"
                    onChange={(e) => setShowWatermark(e.target.checked)}
                  />
                  <span>RollMetrics watermark</span>
                </label>
                <label className="highlight-toggle-item">
                  <input
                    type="checkbox"
                    checked={includeAll}
                    data-testid="reel-toggle-all"
                    onChange={(e) => setIncludeAll(e.target.checked)}
                  />
                  <span>Include all moments</span>
                </label>
              </div>
            </div>
          </details>
        )}
      </div>
    </div>
  );
}
