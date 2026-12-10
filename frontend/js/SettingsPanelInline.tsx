/**
 * SettingsPanelInline.tsx
 *
 * The Settings sub-tab of the Flow panel: one always-editable, sectioned form
 * (General · Paths · Database · AI) with a Save/Revert footer that is live only
 * while the draft differs from what the backend last pushed.
 *
 * It replaces a read-only view plus a near-duplicate edit view behind an "Edit"
 * button.  Two reasons that had to go: the duplication meant every field was
 * written twice and drifted, and the read-only view was the one people looked
 * at without being able to change anything.
 *
 * Secret hygiene — the rules this file must keep to:
 *   • A masked field is *never* pre-filled from the backend.  Python only ever
 *     sends presence and origin ({present, source}), never a value, so there is
 *     nothing to pre-fill it with, and an empty box next to "stored in keyring"
 *     is the honest rendering.
 *   • A typed secret leaves through `set_credential`, `db_test_connection`, or
 *     alongside `updateSettings` as a field the settings object itself never
 *     carries — so it cannot reach the `gui` section the config file holds.
 *     (Where Python puts it instead depends on the machine; see
 *     `aiflow/core/secrets.py`.)
 *   • Those commands are in App.tsx's SECRET_CMDS, or are logged redacted, so
 *     the Log panel shows the command name and a mask instead of the payload.
 */

import React, {
  ChangeEvent,
  useContext,
  useEffect,
  useMemo,
  useState,
} from "react";

import { SendCommandContext } from "./contexts";
import DirectoryPicker, {
  BrowseResult,
  primaryButton,
  smallButton,
} from "./DirectoryPicker";
import { COLOR, FONT, FORM } from "./theme";

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface DatabaseConfig {
  type: string;
  host?: string | null;
  port?: number | null;
  database?: string | null;
  user?: string | null;
  table_name?: string;
  storage_path?: string | null;
}

/** The `discovery` section of the config file: node libraries beyond the
 *  installed plugins, sim-atlas servers, and the package new nodes go to. */
export interface DiscoveryConfig {
  /** Module names of node libraries. */
  libraries: string[];
  /** sim-atlas base URLs, version prefix included (`…/api/v1`). */
  servers: string[];
  /** Module name of the package aiflow writes node modules into. */
  custom_nodes: string;
}

export const EMPTY_DISCOVERY: DiscoveryConfig = {
  libraries: [],
  servers: [],
  custom_nodes: "",
};

export interface ControlSettings {
  debug: boolean;
  force_module_reload: boolean | null;
  workflow_path: string;
  extra_workflow_paths: string[];
  database: DatabaseConfig | null;
  allow_remote_source_exec: boolean;
  recording_enabled: boolean;
  discovery: DiscoveryConfig;
}

/** Presence and origin of one secret — deliberately never its value. */
export interface SecretStatus {
  present: boolean;
  /** "keyring" | "config" | "session" | "env:NAME" | "none" */
  source: string;
  writable?: boolean;
}

/** One answer on the `settings_status` traitlet. */
export interface SettingsStatus {
  kind: "save" | "db_test" | "credential" | "credentials" | string;
  status: "ok" | "warning" | "error" | string;
  message: string;
  nonce?: number;
  warnings?: string[];
  slot?: string;
  slots?: Record<string, SecretStatus>;
  openai_base_url?: string;
  /** Each installed engine, with why it cannot run ("" when it can) */
  harnesses?: Record<string, string>;
  keyring_writable?: boolean;
}

interface SettingsPanelInlineProps {
  currentSettings: ControlSettings;
  /** Applies the draft.  The second argument is the database password the user
   * typed, which rides with the save rather than going out as its own command
   * — see the Save button for why.  Python strips it before writing. */
  onSave: (settings: ControlSettings, dbPassword?: string) => void;
  /** Presence/origin of the configured connection's password. */
  dbPasswordStatus?: SecretStatus | null;
  /** Starting values for an empty database form, supplied by Python. */
  dbDefaults?: Partial<DatabaseConfig> | null;
  browseResult: BrowseResult | null;
  settingsStatus: SettingsStatus | null;
  /* Code generation — folded in from the strip that used to sit above this
     panel, so the sub-tab has one visual language instead of two. */
  groupStyle: "list" | "decorator";
  setGroupStyle: (v: "list" | "decorator") => void;
  inlineLocalNodes: boolean;
  setInlineLocalNodes: (v: boolean) => void;
  onRegenerateCode: (gs: "list" | "decorator", il: boolean) => void;
}

const EMPTY_DB: DatabaseConfig = {
  type: "postgresql",
  host: "localhost",
  port: 5432,
  database: "",
  user: "",
  table_name: "nodes",
  storage_path: "",
};

/** A fresh database form, pre-filled with whatever Python could work out.
 *
 * The OS account name is the one field the browser cannot guess, and a local
 * PostgreSQL usually has a role and a database named after it — so leaving
 * User blank only invites the user to type their own name, and mistype it.
 */
function newDb(defaults?: Partial<DatabaseConfig> | null): DatabaseConfig {
  return { ...EMPTY_DB, ...(defaults ?? {}), type: "postgresql" };
}

// ---------------------------------------------------------------------------
// Styles
// ---------------------------------------------------------------------------

const inputStyle: React.CSSProperties = {
  width: "100%",
  boxSizing: "border-box",
  padding: "5px 8px",
  background: FORM.inputBg,
  border: `1px solid ${FORM.inputBorder}`,
  borderRadius: "4px",
  color: FORM.inputText,
  fontSize: `${FONT.baseUI}px`,
  outline: "none",
};

const monoInput: React.CSSProperties = { ...inputStyle, fontFamily: "monospace" };

const labelStyle: React.CSSProperties = {
  display: "block",
  fontSize: `${FONT.smallUI}px`,
  fontWeight: 600,
  color: FORM.label,
  marginBottom: "3px",
};

const hintStyle: React.CSSProperties = {
  fontSize: `${FONT.smallUI - 1}px`,
  color: FORM.hint,
  lineHeight: 1.45,
};

/** Fields keep their focus ring without a stylesheet, which anywidget strips. */
const focusProps = {
  onFocus: (e: React.FocusEvent<HTMLElement>) => {
    e.currentTarget.style.borderColor = FORM.inputBorderFocus;
  },
  onBlur: (e: React.FocusEvent<HTMLElement>) => {
    e.currentTarget.style.borderColor = FORM.inputBorder;
  },
};

// ---------------------------------------------------------------------------
// Small building blocks
// ---------------------------------------------------------------------------

function Section({
  title,
  subtitle,
  children,
}: {
  title: string;
  subtitle?: string;
  children: React.ReactNode;
}) {
  return (
    <section
      style={{
        marginBottom: "14px",
        border: `1px solid ${FORM.sectionBorder}`,
        borderRadius: "6px",
        overflow: "hidden",
      }}
    >
      <h3
        style={{
          margin: 0,
          padding: "7px 12px",
          background: FORM.sectionBg,
          borderBottom: `1px solid ${FORM.sectionBorder}`,
          fontSize: `${FONT.baseUI}px`,
          fontWeight: 600,
          color: FORM.heading,
        }}
      >
        {title}
        {subtitle && (
          <span style={{ ...hintStyle, fontWeight: 400, marginLeft: "8px" }}>
            {subtitle}
          </span>
        )}
      </h3>
      <div style={{ padding: "10px 12px" }}>{children}</div>
    </section>
  );
}

function CheckRow({
  checked,
  onChange,
  title,
  hint,
}: {
  checked: boolean;
  onChange: (v: boolean) => void;
  title: string;
  hint: string;
}) {
  return (
    <label
      style={{
        display: "flex",
        alignItems: "flex-start",
        gap: "8px",
        marginBottom: "8px",
        cursor: "pointer",
      }}
    >
      <input
        type="checkbox"
        checked={checked}
        onChange={(e: ChangeEvent<HTMLInputElement>) => onChange(e.target.checked)}
        style={{
          width: "15px",
          height: "15px",
          marginTop: "1px",
          accentColor: COLOR.accent,
          cursor: "pointer",
          flexShrink: 0,
        }}
      />
      <span>
        <span
          style={{
            display: "block",
            fontSize: `${FONT.baseUI}px`,
            color: FORM.inputText,
          }}
        >
          {title}
        </span>
        <span style={{ ...hintStyle, display: "block" }}>{hint}</span>
      </span>
    </label>
  );
}

/** A path field with its Browse… picker, laid out as [input][button]. */
function PathRow({
  field,
  value,
  onChange,
  placeholder,
  browseResult,
  extra,
}: {
  field: string;
  value: string;
  onChange: (v: string) => void;
  placeholder: string;
  browseResult: BrowseResult | null;
  extra?: React.ReactNode;
}) {
  return (
    <div
      style={{
        display: "grid",
        gridTemplateColumns: `1fr auto${extra ? " auto" : ""}`,
        gap: "6px",
        alignItems: "start",
      }}
    >
      <input
        type="text"
        value={value}
        placeholder={placeholder}
        onChange={(e) => onChange(e.target.value)}
        style={monoInput}
        {...focusProps}
      />
      <DirectoryPicker
        field={field}
        value={value}
        onPick={onChange}
        browseResult={browseResult}
      />
      {extra}
    </div>
  );
}

/** The origin of a secret, in words. */
function sourceText(status?: SecretStatus | null): string {
  if (!status || !status.present) return "not set";
  if (status.source === "keyring") return "stored in the system keyring";
  // Where a secret lives changes what protects it, so never just say "saved".
  // No keyring here, so it is in the config file in plaintext.
  if (status.source === "config")
    return "in ~/.pyiron_aiflow_config.json as plain text (owner-only, mode 0600) — no keyring on this machine";
  // Not even the config file could be written: it looks saved and is gone
  // after a kernel restart.
  if (status.source === "session")
    return "kept for this session only — the config file could not be written";
  if (status.source.startsWith("env:"))
    return `from ${status.source.slice(4)} (this process's environment)`;
  return "set";
}

function StatusLine({
  status,
  extra,
}: {
  status?: SecretStatus | null;
  extra?: string;
}) {
  const present = !!status?.present;
  return (
    <div
      style={{
        ...hintStyle,
        color: present ? FORM.success : FORM.hint,
        marginTop: "3px",
      }}
    >
      {present ? "✓ " : "○ "}
      {sourceText(status)}
      {extra ? ` — ${extra}` : ""}
    </div>
  );
}

/** A verdict from the backend, coloured by severity. */
function Verdict({ status }: { status: SettingsStatus | null }) {
  if (!status || !status.message) return null;
  const color =
    status.status === "error"
      ? FORM.error
      : status.status === "warning"
        ? FORM.warning
        : FORM.success;
  return (
    <div style={{ ...hintStyle, color, marginTop: "6px" }}>{status.message}</div>
  );
}

// ---------------------------------------------------------------------------
// SettingsPanelInline
// ---------------------------------------------------------------------------

export default function SettingsPanelInline({
  currentSettings,
  onSave,
  dbPasswordStatus,
  dbDefaults,
  browseResult,
  settingsStatus,
  groupStyle,
  setGroupStyle,
  inlineLocalNodes,
  setInlineLocalNodes,
  onRegenerateCode,
}: SettingsPanelInlineProps) {
  const sendCommand = useContext(SendCommandContext);

  const [draft, setDraft] = useState<ControlSettings>(currentSettings);
  useEffect(() => setDraft(currentSettings), [currentSettings]);

  // Secrets live only in these three boxes and in the command that carries
  // them out.  They never enter `draft`, so Save cannot write one to disk.
  const [dbPassword, setDbPassword] = useState("");
  const [openaiKey, setOpenaiKey] = useState("");
  const [anthropicKey, setAnthropicKey] = useState("");
  const [baseUrl, setBaseUrl] = useState("");
  const [baseUrlTouched, setBaseUrlTouched] = useState(false);

  // The latest verdict per section, so a database error does not overwrite the
  // credential confirmation sitting two sections down.
  const [saveStatus, setSaveStatus] = useState<SettingsStatus | null>(null);
  const [dbStatus, setDbStatus] = useState<SettingsStatus | null>(null);
  const [credStatus, setCredStatus] = useState<SettingsStatus | null>(null);
  const [creds, setCreds] = useState<SettingsStatus | null>(null);

  // Ask once for the credential picture; it is not part of `settings_data`.
  useEffect(() => {
    sendCommand?.("get_credentials", "");
  }, [sendCommand]);

  useEffect(() => {
    if (!settingsStatus) return;
    switch (settingsStatus.kind) {
      case "save":
        setSaveStatus(settingsStatus);
        break;
      case "db_test":
        setDbStatus(settingsStatus);
        break;
      case "credential":
        setCredStatus(settingsStatus);
        break;
      case "credentials":
        setCreds(settingsStatus);
        // Don't yank the URL out from under someone who is mid-edit.
        if (!baseUrlTouched) setBaseUrl(settingsStatus.openai_base_url ?? "");
        break;
    }
  }, [settingsStatus]); // eslint-disable-line react-hooks/exhaustive-deps

  const dirty = useMemo(
    () => JSON.stringify(draft) !== JSON.stringify(currentSettings),
    [draft, currentSettings],
  );

  const set = <K extends keyof ControlSettings>(
    key: K,
    value: ControlSettings[K],
  ) => setDraft((d) => ({ ...d, [key]: value }));

  const db = draft.database;
  const setDb = (patch: Partial<DatabaseConfig>) =>
    setDraft((d) => ({
      ...d,
      database: { ...(d.database ?? newDb(dbDefaults)), ...patch } as DatabaseConfig,
    }));

  const discovery = draft.discovery ?? EMPTY_DISCOVERY;
  const setDiscovery = (patch: Partial<DiscoveryConfig>) =>
    set("discovery", { ...discovery, ...patch });

  const extraPaths = draft.extra_workflow_paths ?? [];
  const setExtraPath = (i: number, value: string) =>
    set(
      "extra_workflow_paths",
      extraPaths.map((p, j) => (j === i ? value : p)),
    );

  const slots = creds?.slots ?? {};
  const keyringWritable = creds?.keyring_writable !== false;

  const saveKey = (slot: string, value: string, clear: () => void) => {
    if (!value.trim()) return;
    sendCommand?.("set_credential", JSON.stringify({ slot, value }));
    clear();
  };

  // -------------------------------------------------------------------------

  return (
    <div
      style={{
        flex: 1,
        minWidth: 0,
        display: "flex",
        flexDirection: "column",
        minHeight: 0,
      }}
    >
      <div style={{ flex: 1, overflowY: "auto", padding: "12px" }}>
        {/* ── General ─────────────────────────────────────────────────── */}
        <Section title="General">
          <CheckRow
            checked={draft.debug}
            onChange={(v) => set("debug", v)}
            title="Debug mode"
            hint="Log every graph operation in detail."
          />
          <CheckRow
            checked={draft.force_module_reload === true}
            onChange={(v) => set("force_module_reload", v)}
            title="Force module reload"
            hint="Re-import node modules on every run, so edits to a node's source take effect without a kernel restart."
          />
          <CheckRow
            checked={draft.recording_enabled}
            onChange={(v) => set("recording_enabled", v)}
            title="Record results to the database"
            hint="When off, nodes with store=True stop writing new entries. Results already stored are still read back."
          />
          <CheckRow
            checked={draft.allow_remote_source_exec}
            onChange={(v) => set("allow_remote_source_exec", v)}
            title="Allow remote source execution"
            hint="Lets a node dragged in from the catalog be built by executing the source the catalog shipped, before falling back to importing it. Off by default — only turn it on for a catalog server you trust."
          />

          <div
            style={{
              marginTop: "10px",
              paddingTop: "10px",
              borderTop: `1px solid ${FORM.sectionBorder}`,
              display: "flex",
              alignItems: "center",
              gap: "8px",
              flexWrap: "wrap",
            }}
          >
            <span style={{ ...labelStyle, marginBottom: 0 }}>Generated code</span>
            <select
              value={groupStyle}
              onChange={(e) => {
                const gs = e.target.value as "list" | "decorator";
                setGroupStyle(gs);
                onRegenerateCode(gs, inlineLocalNodes);
              }}
              style={{ ...inputStyle, width: "auto", cursor: "pointer" }}
            >
              <option value="decorator">groups as @decorator</option>
              <option value="list">groups as list</option>
            </select>
            <label
              style={{
                display: "flex",
                alignItems: "center",
                gap: "5px",
                fontSize: `${FONT.baseUI}px`,
                color: FORM.inputText,
                cursor: "pointer",
              }}
            >
              <input
                type="checkbox"
                checked={inlineLocalNodes}
                onChange={(e) => {
                  setInlineLocalNodes(e.target.checked);
                  onRegenerateCode(groupStyle, e.target.checked);
                }}
                style={{ accentColor: COLOR.accent, margin: 0 }}
              />
              inline local nodes
            </label>
          </div>
        </Section>

        {/* ── Paths ───────────────────────────────────────────────────── */}
        <Section title="Paths" subtitle="applied on Save, no kernel restart">
          <div style={{ marginBottom: "10px" }}>
            <label style={labelStyle}>Workflow path</label>
            <PathRow
              field="workflow_path"
              value={draft.workflow_path}
              onChange={(v) => set("workflow_path", v)}
              placeholder="/path/to/workflows"
              browseResult={browseResult}
            />
          </div>

          <label style={labelStyle}>Additional workflow paths</label>
          <div style={hintStyle}>
            Each becomes its own root in the sidebar tree and is searched when a
            workflow file is opened.
          </div>
          {extraPaths.map((p, i) => (
            <div key={i} style={{ marginTop: "6px" }}>
              <PathRow
                field={`extra_workflow_paths.${i}`}
                value={p}
                onChange={(v) => setExtraPath(i, v)}
                placeholder="/path/to/more/workflows"
                browseResult={browseResult}
                extra={
                  <button
                    type="button"
                    style={{ ...smallButton, color: FORM.error }}
                    title="Remove this path"
                    onClick={() =>
                      set(
                        "extra_workflow_paths",
                        extraPaths.filter((_, j) => j !== i),
                      )
                    }
                  >
                    Remove
                  </button>
                }
              />
            </div>
          ))}
          <button
            type="button"
            style={{ ...smallButton, marginTop: "8px" }}
            onClick={() => set("extra_workflow_paths", [...extraPaths, ""])}
          >
            ＋ Add path
          </button>
        </Section>

        {/* ── Node libraries ──────────────────────────────────────────── */}
        <Section
          title="Node libraries"
          subtitle="besides the installed plugins; applied on Save"
        >
          <label style={labelStyle}>Libraries</label>
          <textarea
            aria-label="Node library modules"
            value={discovery.libraries.join("\n")}
            onChange={(e) =>
              setDiscovery({ libraries: e.target.value.split("\n") })
            }
            placeholder="my_nodes"
            rows={3}
            style={{ ...monoInput, resize: "vertical" }}
            {...focusProps}
          />
          <div style={hintStyle}>
            Module names of installed packages, one per line. A folder of nodes
            has to be installed as a package first (<code>pip install -e</code>
            ).
          </div>

          <label style={{ ...labelStyle, marginTop: "10px" }}>
            sim-atlas servers
          </label>
          <textarea
            aria-label="sim-atlas servers"
            value={discovery.servers.join("\n")}
            onChange={(e) => setDiscovery({ servers: e.target.value.split("\n") })}
            placeholder="https://host.example.org/api/v1"
            rows={2}
            style={{ ...monoInput, resize: "vertical" }}
            {...focusProps}
          />
          <div style={hintStyle}>
            One base URL per line, version prefix included (
            <code>/api/v1</code>): search in the sidebar also finds their nodes.
            Leave empty to search installed nodes only.
          </div>

          <label style={{ ...labelStyle, marginTop: "10px" }}>
            Custom nodes package
          </label>
          <input
            type="text"
            aria-label="Custom nodes package"
            value={discovery.custom_nodes}
            onChange={(e) => setDiscovery({ custom_nodes: e.target.value })}
            placeholder="my_custom_nodes"
            style={monoInput}
            {...focusProps}
          />
          <div style={hintStyle}>
            The module name of the one package new nodes are written into.
            Create one with <code>create_custom_package</code> and install it
            with <code>pip install -e</code>.
          </div>
        </Section>

        {/* ── Database ────────────────────────────────────────────────── */}
        <Section title="Database" subtitle="instance store for node results">
          <label style={labelStyle}>Type</label>
          <select
            value={db?.type ?? "none"}
            onChange={(e) =>
              e.target.value === "none"
                ? set("database", null)
                : set("database", {
                    ...newDb(dbDefaults),
                    ...(db ?? {}),
                    type: e.target.value,
                  } as DatabaseConfig)
            }
            style={{ ...inputStyle, width: "auto", cursor: "pointer" }}
          >
            <option value="none">none (results stay in memory)</option>
            <option value="postgresql">PostgreSQL</option>
          </select>

          {db && db.type !== "none" && (
            <div style={{ marginTop: "10px" }}>
              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: "3fr 1fr",
                  gap: "8px",
                  marginBottom: "8px",
                }}
              >
                <div>
                  <label style={labelStyle}>Host</label>
                  <input
                    type="text"
                    value={db.host ?? ""}
                    onChange={(e) => setDb({ host: e.target.value })}
                    placeholder="localhost"
                    style={monoInput}
                    {...focusProps}
                  />
                </div>
                <div>
                  <label style={labelStyle}>Port</label>
                  <input
                    type="number"
                    value={db.port ?? 5432}
                    onChange={(e) =>
                      setDb({ port: parseInt(e.target.value, 10) || 5432 })
                    }
                    style={monoInput}
                    {...focusProps}
                  />
                </div>
              </div>

              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: "1fr 1fr",
                  gap: "8px",
                  marginBottom: "8px",
                }}
              >
                <div>
                  <label style={labelStyle}>Database</label>
                  <input
                    type="text"
                    value={db.database ?? ""}
                    onChange={(e) => setDb({ database: e.target.value })}
                    placeholder={dbDefaults?.database ?? ""}
                    style={monoInput}
                    {...focusProps}
                  />
                </div>
                <div>
                  <label style={labelStyle}>User</label>
                  <input
                    type="text"
                    value={db.user ?? ""}
                    onChange={(e) => setDb({ user: e.target.value })}
                    placeholder={dbDefaults?.user ?? ""}
                    style={monoInput}
                    {...focusProps}
                  />
                </div>
              </div>

              <div style={{ marginBottom: "8px" }}>
                <label style={labelStyle}>Password</label>
                <input
                  type="password"
                  value={dbPassword}
                  onChange={(e) => setDbPassword(e.target.value)}
                  placeholder={
                    dbPasswordStatus?.present
                      ? "•••••••• (leave blank to keep)"
                      : "not set"
                  }
                  autoComplete="new-password"
                  style={inputStyle}
                  {...focusProps}
                />
                <StatusLine
                  status={dbPasswordStatus}
                  extra={
                    keyringWritable
                      ? "saved to the system keyring, never to the config file"
                      : "no keyring here — saved to ~/.pyiron_aiflow_config.json as plain text, readable only by you (mode 0600)"
                  }
                />
              </div>

              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: "1fr 1fr",
                  gap: "8px",
                  marginBottom: "8px",
                }}
              >
                <div>
                  <label style={labelStyle}>Table</label>
                  <input
                    type="text"
                    value={db.table_name ?? "nodes"}
                    onChange={(e) => setDb({ table_name: e.target.value })}
                    style={monoInput}
                    {...focusProps}
                  />
                </div>
                <div>
                  <label style={labelStyle}>Storage path</label>
                  <PathRow
                    field="database.storage_path"
                    value={db.storage_path ?? ""}
                    onChange={(v) => setDb({ storage_path: v })}
                    placeholder="(defaults to the table name)"
                    browseResult={browseResult}
                  />
                </div>
              </div>

              <div style={{ display: "flex", gap: "8px", alignItems: "center" }}>
                <button
                  type="button"
                  style={smallButton}
                  onClick={() => {
                    setDbStatus({
                      kind: "db_test",
                      status: "ok",
                      message: "Testing…",
                    });
                    sendCommand?.(
                      "db_test_connection",
                      JSON.stringify({
                        database: db,
                        // Blank means "use what is stored"; Python falls back
                        // to the keyring rather than trying an empty password.
                        password: dbPassword || null,
                      }),
                    );
                  }}
                >
                  Test connection
                </button>
                {dbPassword && (
                  <span style={hintStyle}>
                    The typed password is stored when you press Save.
                  </span>
                )}
              </div>
              <Verdict status={dbStatus} />
            </div>
          )}
        </Section>

        {/* ── AI ──────────────────────────────────────────────────────── */}
        <Section title="AI credentials" subtitle="keys go to the system keyring">
          {!keyringWritable && (
            <div style={{ ...hintStyle, color: FORM.warning, marginBottom: "8px" }}>
              No usable keyring backend on this machine — a key saved here goes
              into ~/.pyiron_aiflow_config.json as plain text, protected only by
              its owner-only permissions (mode 0600). Set OPENAI_API_KEY /
              ANTHROPIC_API_KEY in the environment that starts Jupyter to avoid
              that.
            </div>
          )}

          <div style={{ marginBottom: "12px" }}>
            <label style={labelStyle}>OpenAI-compatible API key</label>
            <div style={{ display: "flex", gap: "6px" }}>
              <input
                type="password"
                value={openaiKey}
                onChange={(e) => setOpenaiKey(e.target.value)}
                placeholder="paste a key to replace the stored one"
                autoComplete="new-password"
                style={inputStyle}
                {...focusProps}
              />
              <button
                type="button"
                style={primaryButton}
                disabled={!openaiKey.trim()}
                onClick={() =>
                  saveKey("openai_api_key", openaiKey, () => setOpenaiKey(""))
                }
              >
                Save key
              </button>
              <button
                type="button"
                style={smallButton}
                onClick={() =>
                  sendCommand?.(
                    "clear_credential",
                    JSON.stringify({ slot: "openai_api_key" }),
                  )
                }
              >
                Clear
              </button>
            </div>
            <StatusLine status={slots["openai_api_key"]} />
          </div>

          {/* Only the Deep Agents engine talks to an OpenAI-compatible endpoint. */}
          {creds?.harnesses?.deepagents !== undefined && (
            <div style={{ marginBottom: "12px" }}>
              <label style={labelStyle}>Endpoint (base URL)</label>
              <div style={{ display: "flex", gap: "6px" }}>
                <input
                  type="text"
                  value={baseUrl}
                  onChange={(e) => {
                    setBaseUrlTouched(true);
                    setBaseUrl(e.target.value);
                  }}
                  placeholder="https://…/v1"
                  style={monoInput}
                  {...focusProps}
                />
                <button
                  type="button"
                  style={smallButton}
                  onClick={() => {
                    sendCommand?.(
                      "set_ai_endpoint",
                      JSON.stringify({ openai_base_url: baseUrl.trim() }),
                    );
                    setBaseUrlTouched(false);
                  }}
                >
                  Apply
                </button>
              </div>
              <div style={hintStyle}>
                Any OpenAI-compatible service, for the Deep Agents engine&apos;s{" "}
                <code style={{ color: FORM.code }}>openai:</code> models. Takes
                effect on the next request — no kernel restart.
              </div>
            </div>
          )}

          <div>
            <label style={labelStyle}>Anthropic API key</label>
            <div style={{ display: "flex", gap: "6px" }}>
              <input
                type="password"
                value={anthropicKey}
                onChange={(e) => setAnthropicKey(e.target.value)}
                placeholder="paste a key to replace the stored one"
                autoComplete="new-password"
                style={inputStyle}
                {...focusProps}
              />
              <button
                type="button"
                style={primaryButton}
                disabled={!anthropicKey.trim()}
                onClick={() =>
                  saveKey("anthropic_api_key", anthropicKey, () =>
                    setAnthropicKey(""),
                  )
                }
              >
                Save key
              </button>
              <button
                type="button"
                style={smallButton}
                onClick={() =>
                  sendCommand?.(
                    "clear_credential",
                    JSON.stringify({ slot: "anthropic_api_key" }),
                  )
                }
              >
                Clear
              </button>
            </div>
            <StatusLine status={slots["anthropic_api_key"]} />
            <div style={{ ...hintStyle, marginTop: "3px" }}>
              Used by the Claude Code engine.{" "}
              {creds?.harnesses?.claude === undefined
                ? "That engine is not installed (the ai extra)."
                : creds.harnesses.claude
                  ? `It cannot run: ${creds.harnesses.claude}.`
                  : "It is ready."}
            </div>
          </div>

          <Verdict status={credStatus} />
        </Section>
      </div>

      {/* ── Footer ────────────────────────────────────────────────────── */}
      <div
        style={{
          flexShrink: 0,
          display: "flex",
          alignItems: "center",
          justifyContent: "flex-end",
          gap: "8px",
          padding: "8px 12px",
          borderTop: `1px solid ${FORM.sectionBorder}`,
          background: FORM.sectionBg,
        }}
      >
        <div style={{ marginRight: "auto" }}>
          <Verdict status={dirty ? null : saveStatus} />
          {dirty && <span style={hintStyle}>Unsaved changes</span>}
        </div>
        <button
          type="button"
          onClick={() => setDraft(currentSettings)}
          disabled={!dirty}
          style={{
            ...smallButton,
            padding: "6px 14px",
            ...(dirty
              ? {}
              : {
                  background: FORM.disabledBg,
                  color: FORM.disabledText,
                  cursor: "default",
                }),
          }}
        >
          Revert
        </button>
        <button
          type="button"
          onClick={() => {
            // The password travels *with* the save, not as a second command.
            // ipywidgets allows one widget sync message in flight and merges
            // the rest into a buffer keyed by attribute name, so two writes to
            // `commands` in one tick collapse into the last one whenever
            // anything is still in flight — as it is right after "Test
            // connection".  Sending them separately silently dropped the
            // password and saved the connection without it.  Python keeps it
            // out of the settings object it writes to the config file.
            const password = dbPassword && draft.database ? dbPassword : "";
            if (password) setDbPassword("");
            onSave(draft, password);
          }}
          disabled={!dirty && !dbPassword}
          style={{
            ...primaryButton,
            padding: "6px 18px",
            ...(dirty || dbPassword
              ? {}
              : {
                  background: FORM.disabledBg,
                  border: `1px solid ${FORM.sectionBorder}`,
                  color: FORM.disabledText,
                  cursor: "default",
                }),
          }}
        >
          Save
        </button>
      </div>
    </div>
  );
}
