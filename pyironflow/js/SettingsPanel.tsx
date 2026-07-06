import React, { useState, useEffect, ChangeEvent } from "react";
import { Cross2Icon } from "@radix-ui/react-icons";
import {
  COLOR,
  SURFACE,
  BORDER,
  TEXT,
  FONT,
} from "./theme";

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------
interface DatabaseConfig {
  type: string;
  host?: string;
  port?: number;
}

export interface ControlSettings {
  debug: boolean;
  force_module_reload: boolean | null;
  hash_nodes: boolean;
  workflow_path: string;
  nodes_path: string;
  database: DatabaseConfig | null;
}

// ---------------------------------------------------------------------------
// Props
// ---------------------------------------------------------------------------
interface SettingsPanelProps {
  isOpen: boolean;
  onClose: () => void;
  onSave: (settings: ControlSettings) => void;
  currentSettings: ControlSettings;
}

// ---------------------------------------------------------------------------
// SettingsPanel
// ---------------------------------------------------------------------------
export default function SettingsPanel({
  isOpen,
  onClose,
  onSave,
  currentSettings,
}: SettingsPanelProps) {
  const [settings, setSettings] = useState<ControlSettings>(currentSettings);

  // Update local state when currentSettings changes
  useEffect(() => {
    setSettings(currentSettings);
  }, [currentSettings]);

  const handleSave = () => {
    onSave(settings);
    onClose();
  };

  const handleCheckboxChange = (key: keyof ControlSettings) => (
    e: ChangeEvent<HTMLInputElement>
  ) => {
    setSettings({ ...settings, [key]: e.target.checked });
  };

  const handleForceReloadChange = (e: ChangeEvent<HTMLSelectElement>) => {
    const value = e.target.value;
    setSettings({
      ...settings,
      force_module_reload: value === "true" ? true : value === "false" ? false : null,
    });
  };

  const handleInputChange = (key: keyof ControlSettings) => (
    e: ChangeEvent<HTMLInputElement>
  ) => {
    setSettings({ ...settings, [key]: e.target.value });
  };

  if (!isOpen) return null;

  return (
    <>
      {/* Backdrop */}
      <div
        onClick={onClose}
        style={{
          position: "fixed",
          top: 0,
          left: 0,
          right: 0,
          bottom: 0,
          background: "rgba(0, 0, 0, 0.6)",
          backdropFilter: "blur(4px)",
          zIndex: 1000,
        }}
      />

      {/* Modal */}
      <div
        style={{
          position: "fixed",
          top: "50%",
          left: "50%",
          transform: "translate(-50%, -50%)",
          width: "550px",
          maxHeight: "80vh",
          overflow: "auto",
          background: SURFACE.canvas,
          border: `1px solid ${BORDER.dark}`,
          borderRadius: "12px",
          boxShadow: `0 20px 60px rgba(0, 0, 0, 0.5)`,
          zIndex: 1001,
          display: "flex",
          flexDirection: "column",
        }}
      >
        {/* Header */}
        <div
          style={{
            padding: "20px",
            borderBottom: `1px solid ${BORDER.dark}`,
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            background: SURFACE.tabBar,
          }}
        >
          <h2
            style={{
              margin: 0,
              fontSize: `${FONT.baseUI + 2}px`,
              fontWeight: 600,
              color: TEXT.primary,
            }}
          >
            ⚙️ Settings
          </h2>
          <button
            onClick={onClose}
            style={{
              background: "transparent",
              border: "none",
              color: TEXT.secondary,
              cursor: "pointer",
              padding: "8px",
              borderRadius: "6px",
              transition: "all 0.15s",
            }}
            onMouseEnter={(e) => {
              e.currentTarget.style.background = "rgba(0, 0, 0, 0.1)";
              e.currentTarget.style.color = TEXT.primary;
            }}
            onMouseLeave={(e) => {
              e.currentTarget.style.background = "transparent";
              e.currentTarget.style.color = TEXT.secondary;
            }}
          >
            <Cross2Icon style={{ width: "20px", height: "20px" }} />
          </button>
        </div>

        {/* Content */}
        <div
          style={{
            padding: "24px",
            overflow: "auto",
            flex: 1,
          }}
        >
          {/* Debug & Execution Section */}
          <div style={{ marginBottom: "24px" }}>
            <h3
              style={{
                margin: "0 0 12px 0",
                fontSize: `${FONT.baseUI + 1}px`,
                fontWeight: 600,
                color: TEXT.primary,
                letterSpacing: "0.05em",
                textTransform: "uppercase",
                borderBottom: `1px solid ${BORDER.light}`,
                paddingBottom: "8px",
              }}
            >
              Debug & Execution
            </h3>

            {/* Debug */}
            <label
              style={{
                display: "flex",
                alignItems: "center",
                marginBottom: "12px",
                cursor: "pointer",
              }}
            >
              <input
                type="checkbox"
                checked={settings.debug}
                onChange={handleCheckboxChange("debug")}
                style={{
                  width: "18px",
                  height: "18px",
                  marginRight: "12px",
                  accentColor: COLOR.accent,
                  cursor: "pointer",
                }}
              />
              <div>
                <div
                  style={{
                    fontSize: `${FONT.baseUI}px`,
                    color: TEXT.primary,
                    fontWeight: 500,
                  }}
                >
                  Debug mode
                </div>
                <div
                  style={{
                    fontSize: `${FONT.smallUI}px`,
                    color: TEXT.secondary,
                    marginTop: "2px",
                  }}
                >
                  Enable detailed logging for troubleshooting
                </div>
              </div>
            </label>

            {/* Force Module Reload */}
            <label
              style={{
                display: "block",
                marginBottom: "12px",
                cursor: "pointer",
              }}
            >
              <div
                style={{
                  fontSize: `${FONT.baseUI}px`,
                  color: TEXT.primary,
                  fontWeight: 500,
                  marginBottom: "6px",
                }}
              >
                Force module reload
              </div>
              <select
                value={
                  settings.force_module_reload === null
                    ? "null"
                    : settings.force_module_reload
                    ? "true"
                    : "false"
                }
                onChange={handleForceReloadChange}
                style={{
                  width: "100%",
                  padding: "8px 12px",
                  background: "rgba(255, 255, 255, 0.07)",
                  border: `1px solid ${BORDER.darkMedium}`,
                  borderRadius: "6px",
                  color: TEXT.darkPrimary,
                  fontSize: `${FONT.baseUI}px`,
                  outline: "none",
                  cursor: "pointer",
                }}
              >
                <option value="null">Use global default</option>
                <option value="true">Always reload modules</option>
                <option value="false">Never reload modules</option>
              </select>
              <div
                style={{
                  fontSize: `${FONT.smallUI}px`,
                  color: TEXT.secondary,
                  marginTop: "4px",
                }}
              >
                Control whether Python modules are reloaded when loading workflows
              </div>
            </label>

            {/* Hash Nodes */}
            <label
              style={{
                display: "flex",
                alignItems: "center",
                marginBottom: "12px",
                cursor: "pointer",
              }}
            >
              <input
                type="checkbox"
                checked={settings.hash_nodes}
                onChange={handleCheckboxChange("hash_nodes")}
                style={{
                  width: "18px",
                  height: "18px",
                  marginRight: "12px",
                  accentColor: COLOR.accent,
                  cursor: "pointer",
                }}
              />
              <div>
                <div
                  style={{
                    fontSize: `${FONT.baseUI}px`,
                    color: TEXT.primary,
                    fontWeight: 500,
                  }}
                >
                  Hash nodes
                </div>
                <div
                  style={{
                    fontSize: `${FONT.smallUI}px`,
                    color: TEXT.secondary,
                    marginTop: "2px",
                  }}
                >
                  Enable node hashing for caching and optimization
                </div>
              </div>
            </label>
          </div>

          {/* Paths Section */}
          <div style={{ marginBottom: "24px" }}>
            <h3
              style={{
                margin: "0 0 12px 0",
                fontSize: `${FONT.baseUI + 1}px`,
                fontWeight: 600,
                color: TEXT.primary,
                letterSpacing: "0.05em",
                textTransform: "uppercase",
                borderBottom: `1px solid ${BORDER.light}`,
                paddingBottom: "8px",
              }}
            >
              Paths
            </h3>

            {/* Workflow Path */}
            <div style={{ marginBottom: "16px" }}>
              <label
                style={{
                  display: "block",
                  fontSize: `${FONT.baseUI}px`,
                  color: TEXT.primary,
                  fontWeight: 500,
                  marginBottom: "6px",
                }}
              >
                Workflow path
              </label>
              <input
                type="text"
                value={settings.workflow_path}
                onChange={handleInputChange("workflow_path")}
                placeholder="/path/to/workflows"
                style={{
                  width: "100%",
                  padding: "8px 12px",
                  background: "rgba(255, 255, 255, 0.07)",
                  border: `1px solid ${BORDER.darkMedium}`,
                  borderRadius: "6px",
                  color: TEXT.darkPrimary,
                  fontSize: `${FONT.baseUI}px`,
                  outline: "none",
                  fontFamily: "monospace",
                }}
                onFocus={(e) => e.currentTarget.style.borderColor = COLOR.accent}
                onBlur={(e) => e.currentTarget.style.borderColor = BORDER.darkMedium}
              />
              <div
                style={{
                  fontSize: `${FONT.smallUI}px`,
                  color: TEXT.secondary,
                  marginTop: "4px",
                }}
              >
                Directory where workflow JSON files are stored
              </div>
            </div>

            {/* Nodes Path */}
            <div style={{ marginBottom: "16px" }}>
              <label
                style={{
                  display: "block",
                  fontSize: `${FONT.baseUI}px`,
                  color: TEXT.primary,
                  fontWeight: 500,
                  marginBottom: "6px",
                }}
              >
                Nodes path
              </label>
              <input
                type="text"
                value={settings.nodes_path}
                onChange={handleInputChange("nodes_path")}
                placeholder="/path/to/nodes"
                style={{
                  width: "100%",
                  padding: "8px 12px",
                  background: "rgba(255, 255, 255, 0.07)",
                  border: `1px solid ${BORDER.darkMedium}`,
                  borderRadius: "6px",
                  color: TEXT.darkPrimary,
                  fontSize: `${FONT.baseUI}px`,
                  outline: "none",
                  fontFamily: "monospace",
                }}
                onFocus={(e) => e.currentTarget.style.borderColor = COLOR.accent}
                onBlur={(e) => e.currentTarget.style.borderColor = BORDER.darkMedium}
              />
              <div
                style={{
                  fontSize: `${FONT.smallUI}px`,
                  color: TEXT.secondary,
                  marginTop: "4px",
                }}
              >
                Directory containing node modules
              </div>
            </div>
          </div>

          {/* Database Section */}
          <div>
            <h3
              style={{
                margin: "0 0 12px 0",
                fontSize: `${FONT.baseUI + 1}px`,
                fontWeight: 600,
                color: TEXT.primary,
                letterSpacing: "0.05em",
                textTransform: "uppercase",
                borderBottom: `1px solid ${BORDER.light}`,
                paddingBottom: "8px",
              }}
            >
              Database
            </h3>

            <div
              style={{
                fontSize: `${FONT.baseUI}px`,
                color: TEXT.secondary,
                fontStyle: "italic",
                padding: "12px",
                background: "rgba(99, 102, 241, 0.1)",
                borderRadius: "6px",
                border: `1px solid ${COLOR.accentGlow}`,
              }}
            >
              Database configuration coming soon...
            </div>
          </div>
        </div>

        {/* Footer */}
        <div
          style={{
            padding: "16px 24px",
            borderTop: `1px solid ${BORDER.dark}`,
            display: "flex",
            justifyContent: "flex-end",
            gap: "12px",
            background: SURFACE.tabBar,
          }}
        >
          <button
            onClick={onClose}
            style={{
              padding: "10px 20px",
              background: "transparent",
              border: `1px solid ${BORDER.dark}`,
              borderRadius: "6px",
              color: TEXT.darkSecond,
              cursor: "pointer",
              fontSize: `${FONT.baseUI}px`,
              fontWeight: 500,
              transition: "all 0.15s",
            }}
            onMouseEnter={(e) => {
              e.currentTarget.style.background = "rgba(0, 0, 0, 0.1)";
              e.currentTarget.style.borderColor = BORDER.darkMedium;
            }}
            onMouseLeave={(e) => {
              e.currentTarget.style.background = "transparent";
              e.currentTarget.style.borderColor = BORDER.dark;
            }}
          >
            Cancel
          </button>
          <button
            onClick={handleSave}
            style={{
              padding: "10px 24px",
              background: COLOR.accent,
              border: `1px solid ${COLOR.accent}`,
              borderRadius: "6px",
              color: COLOR.accentText,
              cursor: "pointer",
              fontSize: `${FONT.baseUI}px`,
              fontWeight: 500,
              transition: "all 0.15s",
            }}
            onMouseEnter={(e) => {
              e.currentTarget.style.background = "rgba(99, 102, 241, 0.9)";
            }}
            onMouseLeave={(e) => {
              e.currentTarget.style.background = COLOR.accent;
            }}
          >
            Save Settings
          </button>
        </div>
      </div>
    </>
  );
}
