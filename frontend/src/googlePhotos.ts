import { api } from "./api";

const GOOGLE_PHOTOS_PICKER_SCOPE =
  "https://www.googleapis.com/auth/photospicker.mediaitems.readonly";
const DEFAULT_POLL_INTERVAL_MS = 2500;
const DEFAULT_TIMEOUT_MS = 10 * 60 * 1000;

export interface GooglePhotosPickedItem {
  id: string;
  type: string;
  filename: string;
  mime_type: string;
  base_url: string;
}

export interface PickGooglePhotosResult {
  accessToken: string;
  item: GooglePhotosPickedItem;
}

export interface PickGooglePhotosOptions {
  clientId: string;
  isCancelled: () => boolean;
  onPickerReady?: (pickerUri: string) => void;
  pollIntervalMs?: number;
  timeoutMs?: number;
  signal?: AbortSignal;
}

async function ensureGsiScript(): Promise<void> {
  if (window.google?.accounts?.oauth2?.initTokenClient) return;
  await new Promise<void>((resolve, reject) => {
    const existing = document.querySelector('script[src*="accounts.google.com/gsi/client"]');
    if (existing) {
      let settled = false;
      const done = () => {
        if (settled) return;
        settled = true;
        window.clearTimeout(timer);
        resolve();
      };
      const timer = window.setTimeout(done, 1500);
      existing.addEventListener("load", done, { once: true });
      return;
    }
    const script = document.createElement("script");
    script.src = "https://accounts.google.com/gsi/client";
    script.async = true;
    script.defer = true;
    script.onload = () => resolve();
    script.onerror = () => reject(new Error("Could not load Google sign-in script."));
    document.head.appendChild(script);
  });
}

export async function requestGooglePhotosAccessToken(clientId: string): Promise<string> {
  await ensureGsiScript();
  return new Promise<string>((resolve, reject) => {
    const oauth2 = window.google?.accounts?.oauth2;
    if (!oauth2?.initTokenClient) {
      reject(new Error("Google Photos sign-in is not available in this browser."));
      return;
    }
    const client = oauth2.initTokenClient({
      client_id: clientId,
      scope: GOOGLE_PHOTOS_PICKER_SCOPE,
      callback: (resp) => {
        if (resp?.access_token) {
          resolve(resp.access_token);
        } else {
          reject(
            new Error(
              resp?.error_description ||
                resp?.error ||
                "Google Photos permission was not granted.",
            ),
          );
        }
      },
      error_callback: (err) => {
        reject(new Error(err?.message || "Google Photos sign-in was cancelled."));
      },
    });
    client.requestAccessToken();
  });
}

export async function pickGooglePhotosVideo(
  opts: PickGooglePhotosOptions,
): Promise<PickGooglePhotosResult | null> {
  const pollIntervalMs = opts.pollIntervalMs ?? DEFAULT_POLL_INTERVAL_MS;
  const timeoutMs = opts.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  const cancelled = () => opts.isCancelled() || Boolean(opts.signal?.aborted);

  if (cancelled()) return null;

  const accessToken = await requestGooglePhotosAccessToken(opts.clientId);
  if (cancelled()) return null;

  const session = await api.createGooglePhotosSession(accessToken);
  if (cancelled()) return null;

  if (!session.session_id || !session.picker_uri) {
    throw new Error("Google Photos did not return a picker session.");
  }

  opts.onPickerReady?.(session.picker_uri);
  window.open(session.picker_uri, "_blank", "noopener,noreferrer");

  const waitForNextPoll = (): Promise<void> =>
    new Promise<void>((resolve) => {
      if (cancelled()) {
        resolve();
        return;
      }
      const cleanup = () => {
        window.clearTimeout(timer);
        document.removeEventListener("visibilitychange", onVis);
        opts.signal?.removeEventListener("abort", onAbort);
      };
      const onAbort = () => {
        cleanup();
        resolve();
      };
      const onVis = () => {
        if (document.visibilityState === "visible") {
          cleanup();
          resolve();
        }
      };
      const timer = window.setTimeout(() => {
        cleanup();
        resolve();
      }, pollIntervalMs);
      document.addEventListener("visibilitychange", onVis);
      opts.signal?.addEventListener("abort", onAbort, { once: true });
    });

  const deadline = Date.now() + timeoutMs;
  let pickedItem: GooglePhotosPickedItem | null = null;
  while (!cancelled() && Date.now() < deadline) {
    await waitForNextPoll();
    if (cancelled()) return null;
    const poll = await api.pollGooglePhotosSession(session.session_id, accessToken);
    if (cancelled()) return null;
    if (poll.media_items_set && poll.item?.base_url) {
      pickedItem = poll.item;
      break;
    }
  }

  if (cancelled()) return null;
  if (!pickedItem) {
    throw new Error("Timed out waiting for a video selection in Google Photos.");
  }

  return { accessToken, item: pickedItem };
}
