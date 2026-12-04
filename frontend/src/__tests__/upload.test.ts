import { describe, expect, it, vi } from "vitest";
import {
  acquireUploadWakeLock,
  computeUploadPct,
  createUploadSpeedTracker,
  formatUploadEta,
  formatUploadProgressLabel,
  parseGcsRangeHeader,
  putFileResumable,
} from "../upload";

describe("upload helpers", () => {
  it("computes accurate 0-100% progress without artificial 10% floor", () => {
    expect(computeUploadPct(0, 3_000_000_000)).toBe(0);
    expect(computeUploadPct(14_100_000, 3_153_200_000)).toBe(0);
    expect(computeUploadPct(500_000_000, 1_000_000_000)).toBe(50);
    expect(computeUploadPct(1_000_000_000, 1_000_000_000, false)).toBe(99);
    expect(computeUploadPct(1_000_000_000, 1_000_000_000, true)).toBe(100);
  });

  it("formats upload ETA cleanly across seconds, minutes, and hours", () => {
    expect(formatUploadEta(null)).toBe("");
    expect(formatUploadEta(0)).toBe("");
    expect(formatUploadEta(42.2)).toBe("~43s left");
    expect(formatUploadEta(252)).toBe("~4m 12s left");
    expect(formatUploadEta(180)).toBe("~3m left");
    expect(formatUploadEta(4500)).toBe("~1h 15m left");
  });

  it("formats progress label with MB counter, percent, and ETA", () => {
    const mb = 1024 * 1024;
    expect(formatUploadProgressLabel(14.1 * mb, 3153.2 * mb, 0, null)).toBe(
      "Uploading 14.1 / 3153.2 MB (0%)",
    );
    expect(formatUploadProgressLabel(50 * mb, 100 * mb, 50, 95)).toBe(
      "Uploading 50.0 / 100.0 MB (50%) · ~1m 35s left",
    );
  });

  it("estimates remaining seconds using a rolling speed window", () => {
    const tracker = createUploadSpeedTracker();
    const total = 20 * 1024 * 1024; // 20 MB
    tracker.record(0, 1000);
    // Too early (< 1.5s) -> null
    tracker.record(1 * 1024 * 1024, 1800);
    expect(tracker.estimateRemainingSec(1 * 1024 * 1024, total, 1800)).toBeNull();

    // 2 MB in 2 seconds = 1 MB/s -> 18 MB left = 18s
    tracker.record(2 * 1024 * 1024, 3000);
    const eta = tracker.estimateRemainingSec(2 * 1024 * 1024, total, 3000);
    expect(eta).toBeCloseTo(18, 1);

    tracker.reset();
    expect(tracker.estimateRemainingSec(2 * 1024 * 1024, total, 4000)).toBeNull();
  });

  it("parses GCS Range headers for resumable offsets", () => {
    expect(parseGcsRangeHeader("bytes=0-8388607")).toBe(8388608);
    expect(parseGcsRangeHeader("bytes=0-0")).toBe(1);
    expect(parseGcsRangeHeader(null)).toBeNull();
    expect(parseGcsRangeHeader("invalid")).toBeNull();
  });

  it("pauses on iOS background suspension and resumes from GCS server offset", async () => {
    const origXhr = globalThis.XMLHttpRequest;
    const origVis = Object.getOwnPropertyDescriptor(document, "visibilityState");
    let visState: DocumentVisibilityState = "visible";
    Object.defineProperty(document, "visibilityState", {
      configurable: true,
      get: () => visState,
    });

    (window as unknown as { __RM_USE_XHR_IN_TEST__?: boolean }).__RM_USE_XHR_IN_TEST__ = true;

    const rangesSent: string[] = [];
    let chunkAttempts = 0;

    class MockResumableXhr {
      status = 0;
      responseText = "";
      upload: { onprogress?: (ev: { lengthComputable: boolean; loaded: number; total: number }) => void } = {};
      onload?: () => void;
      onerror?: () => void;
      onabort?: () => void;
      private reqHeaders: Record<string, string> = {};
      private resHeaders: Record<string, string> = {};

      open() {}
      setRequestHeader(k: string, v: string) {
        this.reqHeaders[k] = v;
      }
      getResponseHeader(k: string) {
        return this.resHeaders[k] ?? null;
      }
      send() {
        const range = this.reqHeaders["Content-Range"] || "";
        rangesSent.push(range);

        // Status probe after returning from background
        if (range.startsWith("bytes */")) {
          this.status = 308;
          this.resHeaders["Range"] = "bytes=0-262143";
          setTimeout(() => this.onload?.(), 0);
          return;
        }

        chunkAttempts += 1;
        // Chunk 1 succeeds with 308
        if (chunkAttempts === 1) {
          this.upload.onprogress?.({ lengthComputable: true, loaded: 262144, total: 262144 });
          this.status = 308;
          this.resHeaders["Range"] = "bytes=0-262143";
          setTimeout(() => this.onload?.(), 0);
          return;
        }

        // Chunk 2 interrupted because user switched apps on iOS
        if (chunkAttempts === 2) {
          visState = "hidden";
          setTimeout(() => {
            this.status = 0;
            this.onerror?.();
            // Simulate user returning to the tab 20ms later
            setTimeout(() => {
              visState = "visible";
              document.dispatchEvent(new Event("visibilitychange"));
            }, 20);
          }, 0);
          return;
        }

        // Resumed Chunk 2 succeeds with 200 OK
        this.upload.onprogress?.({ lengthComputable: true, loaded: 262144, total: 262144 });
        this.status = 200;
        setTimeout(() => this.onload?.(), 0);
      }
    }

    vi.stubGlobal("XMLHttpRequest", MockResumableXhr);
    const statuses: string[] = [];
    const progressPcts: number[] = [];

    try {
      const file = new File([new Uint8Array(512 * 1024)], "match.mp4", { type: "video/mp4" });
      await putFileResumable({
        url: "https://storage.googleapis.com/upload/storage/v1/b/test/o?uploadType=resumable&upload_id=abc",
        headers: { "Content-Type": "video/mp4" },
        file,
        chunkSizeBytes: 256 * 1024,
        retryBaseDelayMs: 5,
        onProgress: ({ pct }) => progressPcts.push(pct),
        onStatus: (state) => statuses.push(state),
      });

      expect(progressPcts[0]).toBe(0);
      expect(progressPcts[progressPcts.length - 1]).toBe(100);
      expect(statuses).toContain("paused");
      expect(statuses).toContain("resuming");
      expect(rangesSent).toEqual([
        "bytes 0-262143/524288",
        "bytes 262144-524287/524288",
        "bytes */524288",
        "bytes 262144-524287/524288",
      ]);
    } finally {
      delete (window as unknown as { __RM_USE_XHR_IN_TEST__?: boolean }).__RM_USE_XHR_IN_TEST__;
      vi.stubGlobal("XMLHttpRequest", origXhr);
      if (origVis) {
        Object.defineProperty(document, "visibilityState", origVis);
      }
    }
  });

  it("acquires and releases Screen Wake Lock safely when available", async () => {
    const releaseSpy = vi.fn().mockResolvedValue(undefined);
    const requestSpy = vi.fn().mockResolvedValue({ release: releaseSpy });
    const origWakeLock = (navigator as Navigator & { wakeLock?: unknown }).wakeLock;
    Object.defineProperty(navigator, "wakeLock", {
      configurable: true,
      value: { request: requestSpy },
    });

    try {
      const cleanup = acquireUploadWakeLock();
      await Promise.resolve();
      expect(requestSpy).toHaveBeenCalledWith("screen");
      cleanup();
      expect(releaseSpy).toHaveBeenCalled();
    } finally {
      Object.defineProperty(navigator, "wakeLock", {
        configurable: true,
        value: origWakeLock,
      });
    }
  });
});
