import { render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../api";
import { AppAdminView } from "../views/AppAdminView";

vi.mock("../components/EncyclopediaVaultPanel", () => ({
  EncyclopediaVaultPanel: () => <div data-testid="mock-encyclopedia-panel" />,
}));

describe("AppAdminView Product Funnel", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("renders Product Funnel metrics and conversion rates from /api/admin/funnel", async () => {
    vi.spyOn(api, "getAdminFunnel").mockResolvedValue({
      metrics: [
        { event: "demo_view", label: "Demo Views", total: 10, today: 3 },
        { event: "position_chip_click", label: "Position Chip Clicks", total: 4, today: 2 },
        { event: "reel_shared", label: "9:16 Reels Shared", total: 2, today: 1 },
      ],
      rates: {
        demo_activation_pct: 40,
        trim_adoption_pct: 25,
        reel_share_rate_pct: 50,
      },
      recent_days: ["2026-12-23"],
      updated_at: "2026-12-23 20:00 UTC",
    });

    render(
      <AppAdminView
        adminOverview={{
          app_version: "0.2.0",
          build_sha: "testsha",
          environment: "test",
          athletes: [],
          teams: [],
          curricula: [],
          rulesets: [],
        } as never}
        adminLoading={false}
        authConfig={null}
        onBackToApp={vi.fn()}
      />,
    );

    await waitFor(() => {
      expect(screen.getByTestId("admin-funnel-section")).toBeInTheDocument();
    });
    expect(screen.getByTestId("admin-funnel-metric-demo_view")).toHaveTextContent("10");
    expect(screen.getByTestId("admin-funnel-metric-position_chip_click")).toHaveTextContent("4");
    expect(screen.getByTestId("admin-funnel-section")).toHaveTextContent("Demo activation 40%");
    expect(screen.getByTestId("admin-funnel-section")).toHaveTextContent("Reel share 50%");
  });
});
