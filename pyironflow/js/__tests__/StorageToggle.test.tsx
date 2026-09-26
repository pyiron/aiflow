import { storageIndicator } from "../utils";

/**
 * The toolbar button that replaced the red "REC" disc.
 *
 * The disc was driven by one global setting, so it claimed results were being
 * recorded when no database was attached — nothing was being stored anywhere —
 * and it could not show two tabs differently although `Graph._recording_enabled`,
 * which core/executor consults before writing a result, is per graph.
 */
describe("storageIndicator", () => {
  const connected = { connected: true, label: "postgresql me@h:5433/pyiron (nodes)" };

  it("reports no target when no database is attached", () => {
    const s = storageIndicator({
      storage: { connected: false, label: "" },
      tabs: [{ label: "calphad", recording: true }],
      activeTabIndex: 0,
    });

    // Recording on, but nothing is stored: the button must not say "ON".
    expect(s.text).toBe("—");
    expect(s.connected).toBe(false);
    expect(s.tooltip).toMatch(/results are not stored/);
    expect(s.tooltip).toMatch(/Settings → Database/);
  });

  it("treats a missing storage block as no database", () => {
    // An older backend, or the very first push before Python has answered.
    expect(storageIndicator({ tabs: [{ label: "a" }] }).text).toBe("—");
  });

  it("says ON and names the target when the active graph records", () => {
    const s = storageIndicator({
      storage: connected,
      tabs: [{ label: "calphad", recording: true }],
      activeTabIndex: 0,
    });

    expect(s.text).toBe("ON");
    expect(s.connected).toBe(true);
    expect(s.tooltip).toContain("calphad");
    expect(s.tooltip).toContain("postgresql me@h:5433/pyiron (nodes)");
  });

  it("says OFF when the active graph has storage switched off", () => {
    const s = storageIndicator({
      storage: connected,
      tabs: [{ label: "calphad", recording: false }],
      activeTabIndex: 0,
    });

    expect(s.text).toBe("OFF");
    expect(s.tooltip).toMatch(/Storage OFF for "calphad"/);
    // Still actionable — the click switches it back on.
    expect(s.connected).toBe(true);
  });

  it("follows the active tab rather than a global flag", () => {
    const tabs = [
      { label: "first", recording: false },
      { label: "second", recording: true },
    ];

    expect(storageIndicator({ storage: connected, tabs, activeTabIndex: 0 })).toMatchObject({
      text: "OFF",
    });
    expect(storageIndicator({ storage: connected, tabs, activeTabIndex: 1 })).toMatchObject({
      text: "ON",
    });
    expect(
      storageIndicator({ storage: connected, tabs, activeTabIndex: 1 }).tooltip,
    ).toContain("second");
  });

  it("defaults an undescribed tab to recording", () => {
    // A graph records unless switched off, so absent must not read as OFF.
    const s = storageIndicator({
      storage: connected,
      tabs: [{ label: "calphad" }],
      activeTabIndex: 0,
    });
    expect(s.text).toBe("ON");
  });

  it("falls back to a generic target when the label is empty", () => {
    const s = storageIndicator({
      storage: { connected: true, label: "" },
      tabs: [{ label: "calphad", recording: true }],
      activeTabIndex: 0,
    });
    expect(s.tooltip).toContain("the configured database");
  });
});
