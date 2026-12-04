import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { IdentityConfirmCard } from "../components/IdentityConfirmCard";
import type { IdentityDiscoveryPayload } from "../types";

const MOCK_DISCOVERY: IdentityDiscoveryPayload = {
  keyframe_sec: 12,
  video_duration_sec: 600,
  candidate_timestamps: [3, 12, 24, 40],
  keyframe_asset_key: "j1_keyframe",
  raw_keyframe_asset_key: "j1_raw",
  keyframe_url: "/api/uploads/jobs/j1/asset/keyframe",
  raw_keyframe_url: "/api/uploads/jobs/j1/asset/raw",
  detected_uniform: "gi",
  detected_belt: "white",
  is_official_match: false,
  num_pairs_visible: 1,
  multi_pair_detected: false,
  person_1: {
    label: "person_1",
    bbox_norm: [120, 100, 860, 460],
    uniform_color: "White Gi",
    belt_color: "white",
    green_yellow_band: false,
    distinctive_markers: ["short hair"],
    crop_asset_key: "j1_p1",
    crop_url: "/api/uploads/jobs/j1/asset/p1",
  },
  person_2: {
    label: "person_2",
    bbox_norm: [130, 520, 870, 900],
    uniform_color: "Blue Gi",
    belt_color: "blue",
    green_yellow_band: false,
    distinctive_markers: ["beard"],
    crop_asset_key: "j1_p2",
    crop_url: "/api/uploads/jobs/j1/asset/p2",
  },
};

describe("IdentityConfirmCard", () => {
  it("supports picking 'That's Me', cycling frames, tap-to-pick, optional trim, and submitting", async () => {
    const onRediscover = vi.fn().mockResolvedValue(undefined);
    const onConfirm = vi.fn().mockResolvedValue(undefined);

    render(
      <IdentityConfirmCard
        discovery={MOCK_DISCOVERY}
        defaultMyName="Kory Mathewson"
        resolveAssetUrl={(p) => p}
        autoProceedSec={45}
        onRediscover={onRediscover}
        onConfirm={onConfirm}
      />,
    );

    expect(screen.getByTestId("identity-auto-timer")).toHaveTextContent("Auto-starting in 45s");

    // Pick person_2 as "That's Me"
    fireEvent.click(screen.getByTestId("identity-pick-person_2"));
    expect(screen.queryByTestId("identity-auto-timer")).not.toBeInTheDocument();

    // Try another frame
    fireEvent.click(screen.getByTestId("identity-try-frame-btn"));
    await waitFor(() => expect(onRediscover).toHaveBeenCalledWith({ frame_sec: 12 }));

    // Tap both athletes on keyframe
    fireEvent.click(screen.getByTestId("identity-tap-mode-btn"));
    const img = screen.getByTestId("identity-keyframe-img");
    vi.spyOn(img, "getBoundingClientRect").mockReturnValue({
      left: 0,
      top: 0,
      width: 400,
      height: 200,
      right: 400,
      bottom: 200,
      x: 0,
      y: 0,
      toJSON: () => ({}),
    });
    fireEvent.click(img, { clientX: 100, clientY: 100 });
    fireEvent.click(img, { clientX: 300, clientY: 100 });
    await waitFor(() =>
      expect(onRediscover).toHaveBeenCalledWith({ point_a: [0.25, 0.5], point_b: [0.75, 0.5] }),
    );

    // Expand optional round trim (>6 min video)
    fireEvent.click(screen.getByTestId("identity-trim-toggle"));
    fireEvent.change(screen.getByLabelText("Trim Start"), { target: { value: "1:00" } });
    fireEvent.change(screen.getByLabelText("Trim End"), { target: { value: "6:00" } });

    // Edit names and submit
    fireEvent.change(screen.getByLabelText("Athlete B Name"), { target: { value: "Radu" } });
    fireEvent.click(screen.getByTestId("identity-confirm-submit-btn"));

    await waitFor(() => expect(onConfirm).toHaveBeenCalledTimes(1));
    expect(onConfirm).toHaveBeenCalledWith(
      expect.objectContaining({
        athlete_a_person: "person_1",
        athlete_a_name: "Kory Mathewson",
        athlete_b_name: "Radu",
        trim_start_sec: 60,
        trim_end_sec: 360,
        auto_proceeded: false,
      }),
    );
  });

  it("shows multi-pair warning and disables auto-proceed countdown when multiple pairs are visible", () => {
    render(
      <IdentityConfirmCard
        discovery={{ ...MOCK_DISCOVERY, multi_pair_detected: true, num_pairs_visible: 3 }}
        defaultMyName="Kory"
        resolveAssetUrl={(p) => p}
        onRediscover={vi.fn().mockResolvedValue(undefined)}
        onConfirm={vi.fn().mockResolvedValue(undefined)}
      />,
    );

    expect(screen.getByTestId("multi-pair-warning")).toHaveTextContent("Multiple pairs detected (3)");
    expect(screen.queryByTestId("identity-auto-timer")).not.toBeInTheDocument();
  });
});
