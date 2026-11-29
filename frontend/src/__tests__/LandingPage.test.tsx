import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { createRef } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../api";
import { LandingPage } from "../components/LandingPage";

describe("LandingPage Email OTP & GIS fallback", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  afterEach(() => {
    cleanup();
  });

  it("completes the 2-step Email OTP flow and calls onEmailOtpSuccess", async () => {
    const startSpy = vi.spyOn(api, "startEmailOtp").mockResolvedValue({
      ok: true,
      sent: true,
      dev_code: "654321",
    });
    const verifySpy = vi.spyOn(api, "verifyEmailOtp").mockResolvedValue({
      token: "session-jwt-123",
      user: {
        email: "athlete@example.com",
        name: "Alex Silva",
        picture: "",
        auth_mode: "email_otp",
      },
    });
    const onEmailOtpSuccess = vi.fn();

    render(
      <LandingPage
        gisButtonRef={createRef<HTMLDivElement>()}
        authError={null}
        formatAuthGateError={(raw) => raw}
        onNavigateLegal={vi.fn()}
        onEmailOtpSuccess={onEmailOtpSuccess}
      />,
    );

    fireEvent.change(screen.getByTestId("email-otp-input"), {
      target: { value: "athlete@example.com" },
    });
    fireEvent.click(screen.getByTestId("email-otp-send-btn"));

    await waitFor(() => {
      expect(screen.getByTestId("email-otp-code-input")).toBeInTheDocument();
    });
    expect(startSpy).toHaveBeenCalledWith("athlete@example.com");
    expect(screen.getByTestId("email-otp-info")).toHaveTextContent("654321");

    fireEvent.change(screen.getByTestId("email-otp-code-input"), {
      target: { value: "654321" },
    });
    fireEvent.click(screen.getByTestId("email-otp-verify-btn"));

    await waitFor(() => {
      expect(onEmailOtpSuccess).toHaveBeenCalledTimes(1);
    });
    expect(verifySpy).toHaveBeenCalledWith("athlete@example.com", "654321");
    expect(onEmailOtpSuccess).toHaveBeenCalledWith(
      "session-jwt-123",
      expect.objectContaining({ email: "athlete@example.com", name: "Alex Silva" }),
    );
  });

  it("shows error alerts when sending or verifying the email code fails", async () => {
    vi.spyOn(api, "startEmailOtp")
      .mockRejectedValueOnce(new Error("Email not on allowlist"))
      .mockResolvedValueOnce({ ok: true, sent: true });
    vi.spyOn(api, "verifyEmailOtp").mockRejectedValueOnce(new Error("Invalid login code"));

    render(
      <LandingPage
        gisButtonRef={createRef<HTMLDivElement>()}
        authError={null}
        formatAuthGateError={(raw) => raw}
        onNavigateLegal={vi.fn()}
        onEmailOtpSuccess={vi.fn()}
      />,
    );

    fireEvent.change(screen.getByTestId("email-otp-input"), {
      target: { value: "outsider@example.com" },
    });
    fireEvent.click(screen.getByTestId("email-otp-send-btn"));

    await waitFor(() => {
      expect(screen.getByTestId("email-otp-error")).toHaveTextContent("Email not on allowlist");
    });

    // Retry succeeds -> moves to step 2 -> bad code shows error
    fireEvent.click(screen.getByTestId("email-otp-send-btn"));
    await waitFor(() => {
      expect(screen.getByTestId("email-otp-code-input")).toBeInTheDocument();
    });

    fireEvent.change(screen.getByTestId("email-otp-code-input"), {
      target: { value: "000000" },
    });
    fireEvent.click(screen.getByTestId("email-otp-verify-btn"));

    await waitFor(() => {
      expect(screen.getByTestId("email-otp-error")).toHaveTextContent("Invalid login code");
    });
  });

  it("shows fallback note when Google Sign-In is unavailable in the browser", () => {
    render(
      <LandingPage
        gisButtonRef={createRef<HTMLDivElement>()}
        authError={null}
        formatAuthGateError={(raw) => raw}
        onNavigateLegal={vi.fn()}
        gisUnavailable
        appVersion="0.1.0"
        buildSha="76c3338"
      />,
    );

    expect(screen.getByTestId("gis-unavailable-note")).toHaveTextContent(
      "Google Sign-In unavailable in this browser. Use Email Code below.",
    );
    expect(screen.getByTestId("landing-footer-version")).toHaveTextContent(
      "RollMetrics v0.1.0 · 76c3338",
    );

    const scrubber = screen.getByTestId("landing-timeline");
    vi.spyOn(scrubber, "getBoundingClientRect").mockReturnValue({
      left: 0,
      top: 0,
      width: 340,
      height: 10,
      right: 340,
      bottom: 10,
      x: 0,
      y: 0,
      toJSON: () => ({}),
    });
    fireEvent.click(scrubber, { clientX: 310 });
    expect(screen.getByTestId("landing-moment-3")).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByTestId("landing-score-clock")).toHaveTextContent("00:50");
  });
});
