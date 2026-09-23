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
  force_module_reload: boolean;
  hash_nodes: boolean;
  workflow_path: string;
  nodes_path: string;
  database: DatabaseConfig | null;
  allow_remote_source_exec: boolean;
  recording_enabled: boolean;
}

// ---------------------------------------------------------------------------
// Props
// ---------------------------------------------------------------------------
interface SettingsPanelInlineProps {
  currentSettings: ControlSettings;
  onSave: (settings: ControlSettings) => void;
  isEditing: boolean;
  onEdit: () => void;
  onCancel: () => void;
}

// ---------------------------------------------------------------------------
// SettingsPanelInline
// ---------------------------------------------------------------------------
export default function SettingsPanelInline({
  currentSettings,
  onSave,
  isEditing,
  onEdit,
  onCancel,
}: SettingsPanelInlineProps) {
  const [settings, setSettings] = useState<ControlSettings>(currentSettings);

  // Update local state when currentSettings changes
  useEffect(() => {
    setSettings(currentSettings);
  }, [currentSettings]);

  const handleSave = () => {
    onSave(settings);
  };

  const handleCancel = () => {
    setSettings(currentSettings);
    onCancel();
  };

  const handleCheckboxChange = (key: keyof ControlSettings) => (
    e: ChangeEvent<HTMLInputElement>
  ) => {
    setSettings({ ...settings, [key]: e.target.checked });
  };

  const handleInputChange = (key: keyof ControlSettings) => (
    e: ChangeEvent<HTMLInputElement>
  ) => {
    setSettings({ ...settings, [key]: e.target.value });
  };

  if (!isEditing) {
    // Read-only view
    return (
      <div
        style={{
          padding: "16px",
          height: "100%",
          display: "flex",
          flexDirection: "column",
        }}
      >
        {/* Header */}
        <div
          style={{
            fontSize: `${FONT.baseUI + 3}px`,
            fontWeight: 600,
            color: TEXT.primary,
            marginBottom: "16px",
            paddingBottom: "8px",
            borderBottom: `1px solid ${BORDER.dark}`,
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
          }}
        >
          ⚙️ Settings
          <button
            onClick={onEdit}
            style={{
              padding: "6px 12px",
              background: COLOR.accent,
              border: `1px solid ${COLOR.accent}`,
              borderRadius: "4px",
              color: COLOR.accentText,
              cursor: "pointer",
              fontSize: `${FONT.smallUI}px`,
              fontWeight: 500,
            }}
          >
            Edit
          </button>
        </div>

        {/* Debug & Execution */}
        <div style={{ marginBottom: "16px" }}>
          <div
            style={{
              fontSize: `${FONT.baseUI + 1}px`,
              fontWeight: 600,
              color: TEXT.primary,
              marginBottom: "8px",
            }}
          >
            Debug & Execution
          </div>
          <div style={{ fontSize: `${FONT.baseUI}px`, color: TEXT.secondary, lineHeight: 1.6 }}>
            <div style={{ marginBottom: "6px" }}>
              <strong style={{ color: TEXT.primary }}>Debug mode:</strong> {settings.debug ? "Enabled" : "Disabled"}
            </div>
            <div style={{ marginBottom: "6px" }}>
              <strong style={{ color: TEXT.primary }}>Force module reload:</strong> {settings.force_module_reload ? "Enabled" : "Disabled"}
            </div>
            <div style={{ marginBottom: "6px" }}>
              <strong style={{ color: TEXT.primary }}>Hash nodes:</strong> {settings.hash_nodes ? "Enabled" : "Disabled"}
            </div>
            <div style={{ marginBottom: "6px" }}>
              <strong style={{ color: TEXT.primary }}>Allow remote source exec:</strong> {settings.allow_remote_source_exec ? "Enabled" : "Disabled"}
            </div>
            <div>
              <strong style={{ color: TEXT.primary }}>Recording to database:</strong> {settings.recording_enabled ? "On" : "Off"}
            </div>
          </div>
        </div>

        {/* Paths */}
        <div style={{ marginBottom: "16px" }}>
          <div
            style={{
              fontSize: `${FONT.baseUI + 1}px`,
              fontWeight: 600,
              color: TEXT.primary,
              marginBottom: "8px",
            }}
          >
            Paths
          </div>
          <div style={{ fontSize: `${FONT.baseUI}px`, color: TEXT.secondary, lineHeight: 1.6 }}>
            <div style={{ marginBottom: "6px" }}>
              <strong style={{ color: TEXT.primary }}>Workflow path:</strong>{" "}
              <span style={{ fontFamily: "monospace", fontSize: `${FONT.smallUI}px` }}>
                {settings.workflow_path || "<not set>"}
              </span>
            </div>
            <div>
              <strong style={{ color: TEXT.primary }}>Nodes path:</strong>{" "}
              <span style={{ fontFamily: "monospace", fontSize: `${FONT.smallUI}px` }}>
                {settings.nodes_path || "<not set>"}
              </span>
            </div>
          </div>
        </div>

        {/* Database */}
        <div>
          <div
            style={{
              fontSize: `${FONT.baseUI + 1}px`,
              fontWeight: 600,
              color: TEXT.primary,
              marginBottom: "8px",
            }}
          >
            Database
          </div>
          <div
            style={{
              fontSize: `${FONT.baseUI}px`,
              color: TEXT.secondary,
              fontStyle: "italic",
            }}
          >
            Database configuration coming soon...
          </div>
        </div>
      </div>
    );
  }

  // Edit mode
  return (
    <div
      style={{
        padding: "16px",
        height: "100%",
        display: "flex",
        flexDirection: "column",
        overflow: "auto",
      }}
    >
      {/* Header */}
      <div
        style={{
          fontSize: `${FONT.baseUI + 3}px`,
          fontWeight: 600,
          color: TEXT.primary,
          marginBottom: "12px",
          paddingBottom: "8px",
          borderBottom: `1px solid ${BORDER.dark}`,
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
        }}
      >
        ⚙️ Edit Settings
      </div>

      {/* Content */}
      <div style={{ flex: 1, overflow: "auto" }}>
        {/* Debug & Execution Section */}
        <div style={{ marginBottom: "16px" }}>
          <h3
            style={{
              margin: "0 0 8px 0",
              fontSize: `${FONT.baseUI}px`,
              fontWeight: 600,
              color: TEXT.primary,
            }}
          >
            Debug & Execution
          </h3>

          {/* Debug */}
          <label
            style={{
              display: "flex",
              alignItems: "center",
              marginBottom: "8px",
              cursor: "pointer",
            }}
          >
            <input
              type="checkbox"
              checked={settings.debug}
              onChange={handleCheckboxChange("debug")}
              style={{
                width: "16px",
                height: "16px",
                marginRight: "10px",
                accentColor: COLOR.accent,
                cursor: "pointer",
              }}
            />
            <div>
              <div
                style={{
                  fontSize: `${FONT.baseUI}px`,
                  color: TEXT.primary,
                }}
              >
                Debug mode
              </div>
              <div
                style={{
                  fontSize: `${FONT.smallUI - 1}px`,
                  color: TEXT.secondary,
                }}
              >
                Enable detailed logging
              </div>
            </div>
          </label>

          {/* Force Module Reload */}
          <label
            style={{
              display: "flex",
              alignItems: "center",
              marginBottom: "8px",
              cursor: "pointer",
            }}
          >
            <input
              type="checkbox"
              checked={settings.force_module_reload}
              onChange={handleCheckboxChange("force_module_reload")}
              style={{
                width: "16px",
                height: "16px",
                marginRight: "10px",
                accentColor: COLOR.accent,
                cursor: "pointer",
              }}
            />
            <div>
              <div
                style={{
                  fontSize: `${FONT.baseUI}px`,
                  color: TEXT.primary,
                }}
              >
                Force module reload
              </div>
              <div
                style={{
                  fontSize: `${FONT.smallUI - 1}px`,
                  color: TEXT.secondary,
                }}
              >
                Always reload Python modules
              </div>
            </div>
          </label>

          {/* Hash Nodes */}
          <label
            style={{
              display: "flex",
              alignItems: "center",
              marginBottom: "8px",
              cursor: "pointer",
            }}
          >
            <input
              type="checkbox"
              checked={settings.hash_nodes}
              onChange={handleCheckboxChange("hash_nodes")}
              style={{
                width: "16px",
                height: "16px",
                marginRight: "10px",
                accentColor: COLOR.accent,
                cursor: "pointer",
              }}
            />
            <div>
              <div
                style={{
                  fontSize: `${FONT.baseUI}px`,
                  color: TEXT.primary,
                }}
              >
                Hash nodes
              </div>
              <div
                style={{
                  fontSize: `${FONT.smallUI - 1}px`,
                  color: TEXT.secondary,
                }}
              >
                Enable caching optimization
              </div>
            </div>
          </label>

          {/* Allow Remote Source Exec */}
          <label
            style={{
              display: "flex",
              alignItems: "center",
              marginBottom: "8px",
              cursor: "pointer",
            }}
          >
            <input
              type="checkbox"
              checked={settings.allow_remote_source_exec}
              onChange={handleCheckboxChange("allow_remote_source_exec")}
              style={{
                width: "16px",
                height: "16px",
                marginRight: "10px",
                accentColor: COLOR.accent,
                cursor: "pointer",
              }}
            />
            <div>
              <div
                style={{
                  fontSize: `${FONT.baseUI}px`,
                  color: TEXT.primary,
                }}
              >
                Allow remote source exec
              </div>
              <div
                style={{
                  fontSize: `${FONT.smallUI - 1}px`,
                  color: TEXT.secondary,
                }}
              >
                When enabled, dropping a catalog (remote) node tries to
                instantiate it by executing the source code shipped by the
                catalog first, then falls back to importing it from its
                import path if that fails or is disabled. Off by default —
                only enable if you trust the catalog server.
              </div>
            </div>
          </label>
        </div>

        {/* Paths Section */}
        <div style={{ marginBottom: "16px" }}>
          <h3
            style={{
              margin: "0 0 8px 0",
              fontSize: `${FONT.baseUI}px`,
              fontWeight: 600,
              color: TEXT.primary,
            }}
          >
            Paths
          </h3>

          {/* Workflow Path */}
          <div style={{ marginBottom: "12px" }}>
            <label
              style={{
                display: "block",
                fontSize: `${FONT.baseUI}px`,
                color: TEXT.primary,
                marginBottom: "4px",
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
                padding: "6px 10px",
                background: "rgba(255, 255, 255, 0.07)",
                border: `1px solid ${BORDER.darkMedium}`,
                borderRadius: "4px",
                color: TEXT.darkPrimary,
                fontSize: `${FONT.baseUI}px`,
                outline: "none",
                fontFamily: "monospace",
              }}
              onFocus={(e) => e.currentTarget.style.borderColor = COLOR.accent}
              onBlur={(e) => e.currentTarget.style.borderColor = BORDER.darkMedium}
            />
          </div>

          {/* Nodes Path */}
          <div style={{ marginBottom: "12px" }}>
            <label
              style={{
                display: "block",
                fontSize: `${FONT.baseUI}px`,
                color: TEXT.primary,
                marginBottom: "4px",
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
                padding: "6px 10px",
                background: "rgba(255, 255, 255, 0.07)",
                border: `1px solid ${BORDER.darkMedium}`,
                borderRadius: "4px",
                color: TEXT.darkPrimary,
                fontSize: `${FONT.baseUI}px`,
                outline: "none",
                fontFamily: "monospace",
              }}
              onFocus={(e) => e.currentTarget.style.borderColor = COLOR.accent}
              onBlur={(e) => e.currentTarget.style.borderColor = BORDER.darkMedium}
            />
          </div>
        </div>

        {/* Database Section */}
        <div>
          <h3
            style={{
              margin: "0 0 8px 0",
              fontSize: `${FONT.baseUI}px`,
              fontWeight: 600,
              color: TEXT.primary,
            }}
          >
            Database
          </h3>

          <div
            style={{
              fontSize: `${FONT.baseUI}px`,
              color: TEXT.secondary,
              fontStyle: "italic",
              padding: "10px",
              background: "rgba(99, 102, 241, 0.1)",
              borderRadius: "4px",
            }}
          >
            Coming soon...
          </div>
        </div>
      </div>

      {/* Footer buttons */}
      <div
        style={{
          marginTop: "16px",
          paddingTop: "12px",
          borderTop: `1px solid ${BORDER.dark}`,
          display: "flex",
          justifyContent: "flex-end",
          gap: "8px",
        }}
      >
        <button
          onClick={handleCancel}
          style={{
            padding: "8px 16px",
            background: "transparent",
            border: `1px solid ${BORDER.dark}`,
            borderRadius: "4px",
            color: TEXT.darkSecond,
            cursor: "pointer",
            fontSize: `${FONT.baseUI}px`,
            fontWeight: 500,
          }}
        >
          Cancel
        </button>
        <button
          onClick={handleSave}
          style={{
            padding: "8px 20px",
            background: COLOR.accent,
            border: `1px solid ${COLOR.accent}`,
            borderRadius: "4px",
            color: COLOR.accentText,
            cursor: "pointer",
            fontSize: `${FONT.baseUI}px`,
            fontWeight: 500,
          }}
        >
          Save
        </button>
      </div>
    </div>
  );
}