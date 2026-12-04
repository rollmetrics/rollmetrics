export const DEFAULT_RESUMABLE_CHUNK_BYTES = 8 * 1024 * 1024; // 8 MiB (multiple of 256 KiB)
const ROLLING_WINDOW_MS = 8000;
const MIN_ETA_ELAPSED_MS = 1500;
const MIN_ETA_BYTES = 256 * 1024;

export interface UploadProgressInfo {
  loaded: number;
  total: number;
  pct: number;
  etaSec: number | null;
}

export interface ResumableUploadOptions {
  url: string;
  headers: Record<string, string>;
  file: File;
  chunkSizeBytes?: number;
  maxRetries?: number;
  retryBaseDelayMs?: number;
  onProgress?: (info: UploadProgressInfo) => void;
  onStatus?: (state: "uploading" | "paused" | "resuming", message: string) => void;
  onBreadcrumb?: (msg: string) => void;
  onHttpStatus?: (status: number, snippet: string) => void;
}

export function formatUploadEta(seconds: number | null): string {
  if (seconds === null || !Number.isFinite(seconds) || seconds <= 0) {
    return "";
  }
  const rounded = Math.ceil(seconds);
  if (rounded < 60) {
    return `~${rounded}s left`;
  }
  const mins = Math.floor(rounded / 60);
  const secs = rounded % 60;
  if (mins < 60) {
    return secs > 0 ? `~${mins}m ${secs}s left` : `~${mins}m left`;
  }
  const hours = Math.floor(mins / 60);
  const remMins = mins % 60;
  return remMins > 0 ? `~${hours}h ${remMins}m left` : `~${hours}h left`;
}

export function formatUploadProgressLabel(
  loadedBytes: number,
  totalBytes: number,
  pct: number,
  etaSec: number | null,
): string {
  const mbLoaded = (loadedBytes / (1024 * 1024)).toFixed(1);
  const mbTotal = (totalBytes / (1024 * 1024)).toFixed(1);
  const eta = formatUploadEta(etaSec);
  const base = `Uploading ${mbLoaded} / ${mbTotal} MB (${pct}%)`;
  return eta ? `${base} · ${eta}` : base;
}

export function computeUploadPct(loadedBytes: number, totalBytes: number, isFinalized = false): number {
  if (isFinalized) return 100;
  if (totalBytes <= 0) return 0;
  const frac = Math.max(0, Math.min(1, loadedBytes / totalBytes));
  if (loadedBytes >= totalBytes) return 99;
  return Math.min(99, Math.round(frac * 100));
}

export function createUploadSpeedTracker() {
  let samples: Array<{ t: number; bytes: number }> = [];

  return {
    reset() {
      samples = [];
    },
    record(bytes: number, nowMs: number = Date.now()) {
      const clamped = Math.max(0, bytes);
      if (samples.length > 0 && clamped < samples[samples.length - 1].bytes) {
        samples = [{ t: nowMs, bytes: clamped }];
        return;
      }
      samples.push({ t: nowMs, bytes: clamped });
      const cutoff = nowMs - ROLLING_WINDOW_MS;
      while (samples.length > 2 && samples[1].t <= cutoff) {
        samples.shift();
      }
    },
    estimateRemainingSec(loadedBytes: number, totalBytes: number, nowMs: number = Date.now()): number | null {
      if (totalBytes <= 0 || loadedBytes >= totalBytes || samples.length < 2) {
        return null;
      }
      const first = samples[0];
      const elapsedMs = nowMs - first.t;
      const deltaBytes = loadedBytes - first.bytes;
      if (elapsedMs < MIN_ETA_ELAPSED_MS || deltaBytes < MIN_ETA_BYTES) {
        return null;
      }
      const bytesPerSec = deltaBytes / (elapsedMs / 1000);
      if (bytesPerSec <= 0) return null;
      return (totalBytes - loadedBytes) / bytesPerSec;
    },
  };
}

export function parseGcsRangeHeader(rangeHeader: string | null): number | null {
  if (!rangeHeader) return null;
  const match = /bytes=\d+-(\d+)/i.exec(rangeHeader.trim());
  if (!match) return null;
  const lastByte = Number.parseInt(match[1], 10);
  if (!Number.isFinite(lastByte) || lastByte < 0) return null;
  return lastByte + 1;
}

export function acquireUploadWakeLock(onBreadcrumb?: (msg: string) => void): () => void {
  if (typeof navigator === "undefined" || typeof document === "undefined") {
    return () => {};
  }
  const wakeLockApi = (
    navigator as Navigator & {
      wakeLock?: {
        request: (type: "screen") => Promise<{ release: () => Promise<void> }>;
      };
    }
  ).wakeLock;
  if (!wakeLockApi || typeof wakeLockApi.request !== "function") {
    return () => {};
  }

  let released = false;
  let sentinel: { release: () => Promise<void> } | null = null;

  const requestLock = async () => {
    if (released || document.visibilityState === "hidden") return;
    try {
      sentinel = await wakeLockApi.request("screen");
      onBreadcrumb?.("wakeLock acquired");
    } catch {
      // Ignore if browser or Low Power Mode denies Wake Lock
    }
  };

  const handleVisibility = () => {
    if (!released && document.visibilityState === "visible") {
      void requestLock();
    }
  };

  document.addEventListener("visibilitychange", handleVisibility);
  void requestLock();

  return () => {
    released = true;
    document.removeEventListener("visibilitychange", handleVisibility);
    if (sentinel) {
      void sentinel.release().catch(() => {});
      sentinel = null;
    }
  };
}

function waitForForegroundAndOnline(
  onStatus?: (state: "uploading" | "paused" | "resuming", message: string) => void,
  onBreadcrumb?: (msg: string) => void,
): Promise<boolean> {
  const isHidden = typeof document !== "undefined" && document.visibilityState === "hidden";
  const isOffline = typeof navigator !== "undefined" && navigator.onLine === false;
  if (!isHidden && !isOffline) {
    return Promise.resolve(false);
  }

  const pauseMsg = isOffline
    ? "Connection paused. Upload will resume automatically when back online."
    : "Upload paused in background. Return to this tab to resume.";
  onStatus?.("paused", pauseMsg);
  onBreadcrumb?.(`waiting for resume (hidden=${isHidden}, offline=${isOffline})`);

  return new Promise<boolean>((resolve) => {
    const check = () => {
      const stillHidden = typeof document !== "undefined" && document.visibilityState === "hidden";
      const stillOffline = typeof navigator !== "undefined" && navigator.onLine === false;
      if (!stillHidden && !stillOffline) {
        cleanup();
        onBreadcrumb?.("resumed foreground/online");
        resolve(true);
      }
    };
    const cleanup = () => {
      if (typeof document !== "undefined") {
        document.removeEventListener("visibilitychange", check);
      }
      if (typeof window !== "undefined") {
        window.removeEventListener("online", check);
        window.removeEventListener("focus", check);
      }
    };
    if (typeof document !== "undefined") {
      document.addEventListener("visibilitychange", check);
    }
    if (typeof window !== "undefined") {
      window.addEventListener("online", check);
      window.addEventListener("focus", check);
    }
  });
}

function queryGcsResumableOffset(
  url: string,
  totalBytes: number,
  onHttpStatus?: (status: number, snippet: string) => void,
): Promise<{ done: boolean; offset: number }> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("PUT", url, true);
    xhr.setRequestHeader("Content-Range", `bytes */${totalBytes}`);
    xhr.onload = () => {
      onHttpStatus?.(xhr.status, (xhr.responseText || "").slice(0, 300));
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve({ done: true, offset: totalBytes });
        return;
      }
      if (xhr.status === 308) {
        const range = xhr.getResponseHeader("Range");
        const nextOffset = parseGcsRangeHeader(range);
        resolve({ done: false, offset: nextOffset ?? 0 });
        return;
      }
      reject(new Error(`Resumable status check failed (${xhr.status})`));
    };
    xhr.onerror = () => {
      onHttpStatus?.(xhr.status, "");
      reject(new Error("Network error while checking upload resume position."));
    };
    xhr.onabort = () => {
      reject(new Error("Upload aborted."));
    };
    xhr.send();
  });
}

function sendSingleResumableChunk(
  url: string,
  contentType: string,
  chunk: Blob,
  start: number,
  end: number,
  total: number,
  onChunkProgress: (chunkLoaded: number) => void,
  onHttpStatus?: (status: number, snippet: string) => void,
): Promise<{ status: number; rangeHeader: string | null }> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("PUT", url, true);
    if (contentType) {
      xhr.setRequestHeader("Content-Type", contentType);
    }
    xhr.setRequestHeader("Content-Range", `bytes ${start}-${end}/${total}`);
    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable && ev.total > 0) {
        onChunkProgress(Math.min(chunk.size, ev.loaded));
      }
    };
    xhr.onload = () => {
      onHttpStatus?.(xhr.status, (xhr.responseText || "").slice(0, 300));
      resolve({
        status: xhr.status,
        rangeHeader: xhr.getResponseHeader("Range"),
      });
    };
    xhr.onerror = () => {
      onHttpStatus?.(xhr.status, "");
      const err = new Error("Chunk network interruption") as Error & { retryable?: boolean };
      err.retryable = true;
      reject(err);
    };
    xhr.onabort = () => {
      reject(new Error("Upload aborted."));
    };
    xhr.send(chunk);
  });
}

export async function putFileResumable(opts: ResumableUploadOptions): Promise<void> {
  const {
    url,
    headers,
    file,
    chunkSizeBytes = DEFAULT_RESUMABLE_CHUNK_BYTES,
    maxRetries = 6,
    retryBaseDelayMs = 1000,
    onProgress,
    onStatus,
    onBreadcrumb,
    onHttpStatus,
  } = opts;

  const contentType = headers["Content-Type"] || file.type || "video/mp4";
  const total = file.size;

  const isTestEnv = (import.meta as unknown as { env?: { MODE?: string } }).env?.MODE === "test";
  const forceXhrInTest = Boolean(
    typeof window !== "undefined" &&
      (window as unknown as { __RM_USE_XHR_IN_TEST__?: boolean }).__RM_USE_XHR_IN_TEST__,
  );
  if ((isTestEnv && !forceXhrInTest) || typeof XMLHttpRequest === "undefined") {
    const resp = await fetch(url, { method: "PUT", headers, body: file });
    if (!resp.ok) throw new Error(`Direct upload failed (${resp.status})`);
    onProgress?.({ loaded: total, total, pct: 100, etaSec: 0 });
    return;
  }

  if (total <= 0) {
    const resp = await fetch(url, { method: "PUT", headers, body: file });
    if (!resp.ok) throw new Error(`Direct upload failed (${resp.status})`);
    onProgress?.({ loaded: 0, total: 0, pct: 100, etaSec: 0 });
    return;
  }

  const alignedChunk = Math.max(256 * 1024, Math.floor(chunkSizeBytes / (256 * 1024)) * (256 * 1024));
  const speed = createUploadSpeedTracker();
  let offset = 0;
  let consecutiveFailures = 0;

  onBreadcrumb?.(`resumable start (${(total / (1024 * 1024)).toFixed(1)} MB, chunk=${alignedChunk}B)`);
  onProgress?.({ loaded: 0, total, pct: 0, etaSec: null });

  while (offset < total) {
    const waited = await waitForForegroundAndOnline(onStatus, onBreadcrumb);
    if (waited) {
      consecutiveFailures = 0;
      speed.reset();
    }

    const end = Math.min(offset + alignedChunk, total) - 1;
    const chunk = file.slice(offset, end + 1);

    try {
      const result = await sendSingleResumableChunk(
        url,
        contentType,
        chunk,
        offset,
        end,
        total,
        (chunkLoaded) => {
          const loaded = Math.min(total, offset + chunkLoaded);
          const now = Date.now();
          speed.record(loaded, now);
          const pct = computeUploadPct(loaded, total, false);
          const etaSec = speed.estimateRemainingSec(loaded, total, now);
          onProgress?.({ loaded, total, pct, etaSec });
        },
        onHttpStatus,
      );

      if (result.status >= 200 && result.status < 300) {
        onBreadcrumb?.(`resumable complete status=${result.status}`);
        onProgress?.({ loaded: total, total, pct: 100, etaSec: 0 });
        return;
      }

      if (result.status === 308) {
        const serverNext = parseGcsRangeHeader(result.rangeHeader);
        const nextOffset = serverNext !== null ? serverNext : end + 1;
        if (nextOffset > offset) {
          consecutiveFailures = 0;
        }
        offset = Math.min(total, nextOffset);
        const now = Date.now();
        speed.record(offset, now);
        const pct = computeUploadPct(offset, total, false);
        const etaSec = speed.estimateRemainingSec(offset, total, now);
        onProgress?.({ loaded: offset, total, pct, etaSec });
        continue;
      }

      if (result.status === 429 || result.status >= 500) {
        const err = new Error(`Transient upload error (${result.status})`) as Error & { retryable?: boolean };
        err.retryable = true;
        throw err;
      }

      onBreadcrumb?.(`resumable fatal status=${result.status}`);
      throw new Error(`Direct upload failed (${result.status})`);
    } catch (err) {
      const typed = err as Error & { retryable?: boolean };
      if (!typed.retryable) {
        throw err;
      }

      onBreadcrumb?.(
        `chunk interrupted at offset=${offset} online=${typeof navigator !== "undefined" ? navigator.onLine : true} vis=${typeof document !== "undefined" ? document.visibilityState : "visible"}`,
      );

      const pausedInBackground = await waitForForegroundAndOnline(onStatus, onBreadcrumb);
      if (pausedInBackground) {
        consecutiveFailures = 0;
      } else {
        consecutiveFailures += 1;
        if (consecutiveFailures > maxRetries) {
          throw new Error(
            "Upload interrupted (network or screen lock). Keep the screen open while uploading.",
          );
        }
        const delayMs = Math.min(15000, retryBaseDelayMs * 2 ** (consecutiveFailures - 1));
        onStatus?.("resuming", "Connection hiccup. Resuming upload...");
        await new Promise((r) => setTimeout(r, delayMs));
      }

      onStatus?.("resuming", "Resuming upload from last saved chunk...");
      try {
        const probe = await queryGcsResumableOffset(url, total, onHttpStatus);
        if (probe.done) {
          onProgress?.({ loaded: total, total, pct: 100, etaSec: 0 });
          return;
        }
        offset = Math.min(total, probe.offset);
        speed.reset();
        speed.record(offset, Date.now());
        onBreadcrumb?.(`resumed at offset=${offset}`);
        onProgress?.({
          loaded: offset,
          total,
          pct: computeUploadPct(offset, total, false),
          etaSec: null,
        });
      } catch (probeErr) {
        onBreadcrumb?.(`offset probe failed: ${(probeErr as Error)?.message || String(probeErr)}`);
        if (consecutiveFailures >= maxRetries) {
          throw new Error(
            "Upload interrupted (network or screen lock). Keep the screen open while uploading.",
          );
        }
      }
    }
  }
}
