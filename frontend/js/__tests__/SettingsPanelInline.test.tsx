/**
 * Tests for the Settings sub-tab form.
 *
 * Three things these guard, in order of how badly they bit before:
 *
 *  1. **Contrast.**  The panel used to paint COLOR.accentText on COLOR.accent
 *     (indigo on indigo) and TEXT.darkPrimary on a translucent white
 *     (white on white) — dark-theme tokens on the light panel surface.  The
 *     assertions below pin the Save button and the path inputs to the FORM
 *     tokens, which are chosen for ≥ 4.5:1 against white.
 *  2. **No secret in the saved settings.**  A typed key or password must leave
 *     through its own command, never inside the object `onSave` hands to
 *     `updateSettings` — that one is written to ~/.pyiron_aiflow_config.json.
 *  3. **Save/Revert follow the draft**, so the footer is not a pair of
 *     always-live buttons that silently rewrite the config on a stray click.
 */

import React from "react";
import { render, screen, fireEvent } from "@testing-library/react";

import SettingsPanelInline, { ControlSettings } from "../SettingsPanelInline";
import { SendCommandContext } from "../contexts";
import { COLOR, FORM } from "../theme";

const BASE: ControlSettings = {
  debug: false,
  force_module_reload: false,
  workflow_path: "/tmp/workflows",
  extra_workflow_paths: [],
  database: null,
  allow_remote_source_exec: false,
  recording_enabled: true,
  discovery: { libraries: [], servers: [], custom_nodes: "" },
};

function renderPanel(overrides: Partial<React.ComponentProps<typeof SettingsPanelInline>> = {}) {
  const onSave = jest.fn();
  const sendCommand = jest.fn();
  const props = {
    currentSettings: BASE,
    onSave,
    dbPasswordStatus: null,
    browseResult: null,
    settingsStatus: null,
    groupStyle: "decorator" as const,
    setGroupStyle: jest.fn(),
    inlineLocalNodes: true,
    setInlineLocalNodes: jest.fn(),
    onRegenerateCode: jest.fn(),
    ...overrides,
  };
  const utils = render(
    <SendCommandContext.Provider value={sendCommand}>
      <SettingsPanelInline {...props} />
    </SendCommandContext.Provider>,
  );
  return { ...utils, onSave, sendCommand, props };
}

const saveButton = () => screen.getByRole("button", { name: "Save" });
const revertButton = () => screen.getByRole("button", { name: "Revert" });

describe("SettingsPanelInline — footer", () => {
  it("disables Save and Revert until something changes", () => {
    renderPanel();
    expect(saveButton()).toBeDisabled();
    expect(revertButton()).toBeDisabled();
  });

  it("enables both once a field is edited", () => {
    renderPanel();
    fireEvent.change(screen.getByDisplayValue("/tmp/workflows"), {
      target: { value: "/tmp/other" },
    });
    expect(saveButton()).toBeEnabled();
    expect(revertButton()).toBeEnabled();
  });

  it("Revert puts the draft back and disables the footer again", () => {
    renderPanel();
    fireEvent.change(screen.getByDisplayValue("/tmp/workflows"), {
      target: { value: "/tmp/other" },
    });
    fireEvent.click(revertButton());
    expect(screen.getByDisplayValue("/tmp/workflows")).toBeInTheDocument();
    expect(saveButton()).toBeDisabled();
  });

  it("Save hands the edited settings up", () => {
    const { onSave } = renderPanel();
    fireEvent.change(screen.getByDisplayValue("/tmp/workflows"), {
      target: { value: "/tmp/other" },
    });
    fireEvent.click(saveButton());
    expect(onSave).toHaveBeenCalledWith(
      expect.objectContaining({ workflow_path: "/tmp/other" }),
      "", // no password typed, so nothing rides along
    );
  });
});

describe("SettingsPanelInline — contrast", () => {
  it("renders Save as white on accent, not accentText on accent", () => {
    renderPanel();
    fireEvent.change(screen.getByDisplayValue("/tmp/workflows"), {
      target: { value: "/tmp/other" },
    });
    const button = saveButton();
    expect(button).toHaveStyle(`background: ${FORM.primaryBg}`);
    expect(button).toHaveStyle(`color: ${FORM.primaryText}`);
    // The regression itself: indigo text on an indigo button.
    expect(button).not.toHaveStyle(`color: ${COLOR.accentText}`);
  });

  it("renders path inputs as dark text on white, not white on white", () => {
    renderPanel();
    const input = screen.getByDisplayValue("/tmp/workflows");
    expect(input).toHaveStyle(`color: ${FORM.inputText}`);
    expect(input).toHaveStyle(`background: ${FORM.inputBg}`);
  });
});

describe("SettingsPanelInline — node libraries", () => {
  const libraries = () => screen.getByLabelText("Node library modules");
  const servers = () => screen.getByLabelText("sim-atlas servers");
  const custom = () => screen.getByLabelText("Custom nodes package");

  it("shows the configured libraries, servers and custom package", () => {
    renderPanel({
      currentSettings: {
        ...BASE,
        discovery: {
          libraries: ["lab_nodes", "more_nodes"],
          servers: ["https://c/api/v1"],
          custom_nodes: "my_nodes",
        },
      },
    });
    expect(libraries()).toHaveValue("lab_nodes\nmore_nodes");
    expect(servers()).toHaveValue("https://c/api/v1");
    expect(custom()).toHaveValue("my_nodes");
  });

  it("sends one module or server per line on Save", () => {
    const { onSave } = renderPanel();
    fireEvent.change(libraries(), { target: { value: "lab_nodes\nmore_nodes" } });
    fireEvent.change(servers(), {
      target: { value: "https://atlas.example.org/api/v1" },
    });
    fireEvent.change(custom(), { target: { value: "my_nodes" } });
    fireEvent.click(saveButton());
    expect(onSave).toHaveBeenCalledWith(
      expect.objectContaining({
        discovery: {
          libraries: ["lab_nodes", "more_nodes"],
          servers: ["https://atlas.example.org/api/v1"],
          custom_nodes: "my_nodes",
        },
      }),
      "",
    );
  });

  it("offers no folder picker for node libraries", () => {
    renderPanel();
    // One Browse… for the workflow path; extra paths start empty.
    expect(screen.getAllByRole("button", { name: "Browse…" })).toHaveLength(1);
  });
});

describe("SettingsPanelInline — extra workflow paths", () => {
  it("adds and removes rows", () => {
    renderPanel({ currentSettings: { ...BASE, extra_workflow_paths: ["/tmp/a"] } });
    expect(screen.getByDisplayValue("/tmp/a")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Add path/ }));
    fireEvent.click(screen.getAllByRole("button", { name: "Remove" })[0]);
    expect(screen.queryByDisplayValue("/tmp/a")).not.toBeInTheDocument();
  });

  it("sends the added path on Save", () => {
    const { onSave } = renderPanel();
    fireEvent.click(screen.getByRole("button", { name: /Add path/ }));
    fireEvent.change(screen.getByPlaceholderText("/path/to/more/workflows"), {
      target: { value: "/tmp/demos" },
    });
    fireEvent.click(saveButton());
    expect(onSave).toHaveBeenCalledWith(
      expect.objectContaining({ extra_workflow_paths: ["/tmp/demos"] }),
      "",
    );
  });
});

const WITH_EXTRA = {
  currentSettings: { ...BASE, extra_workflow_paths: ["/tmp/extra"] },
};

describe("SettingsPanelInline — directory picker", () => {
  it("asks Python for a listing, addressed to the field that opened it", () => {
    const { sendCommand } = renderPanel(WITH_EXTRA);
    // The extra path row is the second [input][Browse…] pair.
    fireEvent.click(screen.getAllByRole("button", { name: "Browse…" })[1]);
    expect(sendCommand).toHaveBeenCalledWith(
      "browse_dir",
      JSON.stringify({ field: "extra_workflow_paths.0", path: "/tmp/extra" }),
    );
  });

  it("commits the chosen directory into its own field only", () => {
    const { rerender, sendCommand, props } = renderPanel(WITH_EXTRA);
    fireEvent.click(screen.getAllByRole("button", { name: "Browse…" })[1]);

    const browseResult = {
      field: "extra_workflow_paths.0",
      path: "/tmp/picked",
      parent: "/tmp",
      dirs: [],
      error: "",
      nonce: 1,
    };
    rerender(
      <SendCommandContext.Provider value={sendCommand}>
        <SettingsPanelInline {...props} browseResult={browseResult} />
      </SendCommandContext.Provider>,
    );

    fireEvent.click(screen.getByRole("button", { name: "Use this folder" }));
    expect(screen.getByDisplayValue("/tmp/picked")).toBeInTheDocument();
    // workflow_path was never browsing, so it is untouched.
    expect(screen.getByDisplayValue("/tmp/workflows")).toBeInTheDocument();
  });

  it("ignores a listing addressed to a different field", () => {
    const { rerender, sendCommand, props } = renderPanel(WITH_EXTRA);
    fireEvent.click(screen.getAllByRole("button", { name: "Browse…" })[1]);
    rerender(
      <SendCommandContext.Provider value={sendCommand}>
        <SettingsPanelInline
          {...props}
          browseResult={{
            field: "workflow_path",
            path: "/tmp/somewhere-else",
            parent: "/tmp",
            dirs: [],
            error: "",
            nonce: 2,
          }}
        />
      </SendCommandContext.Provider>,
    );
    expect(screen.queryByText("/tmp/somewhere-else")).not.toBeInTheDocument();
  });
});

describe("SettingsPanelInline — secrets", () => {
  const withDb: ControlSettings = {
    ...BASE,
    database: {
      type: "postgresql",
      host: "localhost",
      port: 5432,
      database: "pyiron",
      user: "alice",
      table_name: "nodes",
      storage_path: "",
    },
  };

  it("never pre-fills a masked field from the backend", () => {
    // Python sends presence and origin only, so there is nothing to pre-fill
    // with — this pins that the panel does not invent one either.
    renderPanel({
      currentSettings: withDb,
      dbPasswordStatus: { present: true, source: "keyring", writable: true },
    });
    const password = screen.getByPlaceholderText(/leave blank to keep/);
    expect(password).toHaveValue("");
  });

  it("says where a stored secret comes from", () => {
    renderPanel({
      currentSettings: withDb,
      dbPasswordStatus: { present: true, source: "env:PGPASSWORD", writable: true },
    });
    expect(screen.getByText(/from PGPASSWORD/)).toBeInTheDocument();
  });

  it("keeps a typed database password out of the saved settings", () => {
    const { onSave } = renderPanel({ currentSettings: withDb });
    fireEvent.change(screen.getByPlaceholderText("not set"), {
      target: { value: "hunter2" },
    });
    fireEvent.click(saveButton());

    expect(JSON.stringify(onSave.mock.calls[0][0])).not.toContain("hunter2");
    // It travels beside the settings, not inside them.
    expect(onSave.mock.calls[0][1]).toBe("hunter2");
  });

  it("sends the password with the save rather than on its own command", () => {
    // It used to go as a second `set_credential`.  ipywidgets allows one sync
    // message in flight and merges the rest into a buffer keyed by attribute
    // name, so two writes to `commands` in one tick collapse into the last
    // one — as they do right after "Test connection" has left a message
    // pending.  The password was the one dropped, and the connection saved
    // without it.
    const { onSave, sendCommand } = renderPanel({ currentSettings: withDb });
    fireEvent.change(screen.getByPlaceholderText("not set"), {
      target: { value: "hunter2" },
    });
    fireEvent.click(saveButton());

    expect(onSave).toHaveBeenCalledTimes(1);
    expect(sendCommand).not.toHaveBeenCalledWith(
      "set_credential",
      expect.stringContaining("hunter2"),
    );
  });

  it("keeps a typed API key out of the saved settings", () => {
    const { onSave, sendCommand } = renderPanel();
    fireEvent.change(
      screen.getAllByPlaceholderText(/paste a key to replace/)[0],
      { target: { value: "sk-should-not-persist" } },
    );
    fireEvent.click(screen.getAllByRole("button", { name: "Save key" })[0]);

    expect(sendCommand).toHaveBeenCalledWith(
      "set_credential",
      JSON.stringify({ slot: "openai_api_key", value: "sk-should-not-persist" }),
    );
    // The field is emptied and the key never enters the settings object.
    fireEvent.change(screen.getByDisplayValue("/tmp/workflows"), {
      target: { value: "/tmp/other" },
    });
    fireEvent.click(saveButton());
    expect(JSON.stringify(onSave.mock.calls[0][0])).not.toContain(
      "sk-should-not-persist",
    );
  });

  it("asks for the credential picture on mount", () => {
    const { sendCommand } = renderPanel();
    expect(sendCommand).toHaveBeenCalledWith("get_credentials", "");
  });

  it("warns that a machine with no usable keyring stores keys in plain text", () => {
    renderPanel({
      settingsStatus: {
        kind: "credentials",
        status: "ok",
        message: "",
        slots: {},
        keyring_writable: false,
        harnesses: {},
      },
    });
    expect(screen.getByText(/No usable keyring backend/)).toBeInTheDocument();
    expect(screen.getByText(/plain text/)).toBeInTheDocument();
  });

  const withEngines = (harnesses: Record<string, string>) =>
    renderPanel({
      settingsStatus: {
        kind: "credentials",
        status: "ok",
        message: "",
        slots: {},
        harnesses,
      },
    });

  it.each([
    [{ claude: "" }, /It is ready\./],
    [{ claude: "no Claude credentials" }, /It cannot run: no Claude credentials\./],
    [{}, /That engine is not installed/],
  ])("says whether the Claude Code engine can run (%j)", (harnesses, line) => {
    withEngines(harnesses);
    expect(screen.getByText(line)).toBeInTheDocument();
  });

  it.each([
    [{ claude: "", deepagents: "" }, true],
    [{ claude: "" }, false],
  ])(
    "offers the OpenAI-compatible endpoint only with the Deep Agents engine (%j)",
    (harnesses, shown) => {
      withEngines(harnesses);
      expect(!!screen.queryByText("Endpoint (base URL)")).toBe(shown);
    },
  );
});

describe("SettingsPanelInline — database", () => {
  it("hides the connection fields until a type is chosen", () => {
    renderPanel();
    expect(screen.queryByPlaceholderText("localhost")).not.toBeInTheDocument();
    fireEvent.change(screen.getByDisplayValue(/results stay in memory/), {
      target: { value: "postgresql" },
    });
    expect(screen.getByPlaceholderText("localhost")).toBeInTheDocument();
  });

  it("tests the draft connection without saving it", () => {
    const { sendCommand, onSave } = renderPanel({
      currentSettings: {
        ...BASE,
        database: {
          type: "postgresql",
          host: "localhost",
          port: 5432,
          database: "pyiron",
          user: "alice",
          table_name: "nodes",
          storage_path: "",
        },
      },
    });
    fireEvent.click(screen.getByRole("button", { name: "Test connection" }));
    const [command, payload] = sendCommand.mock.calls.find(
      (c: string[]) => c[0] === "db_test_connection",
    )!;
    expect(command).toBe("db_test_connection");
    expect(JSON.parse(payload).database.host).toBe("localhost");
    // Blank means "use the stored one" rather than "try an empty password".
    expect(JSON.parse(payload).password).toBeNull();
    expect(onSave).not.toHaveBeenCalled();
  });

  it("pre-fills a new form with the defaults Python supplied", () => {
    // A blank User field invites the user to type their own account name and
    // mistype it, which comes back as `role "..." does not exist`.
    const { onSave } = renderPanel({
      dbDefaults: { host: "localhost", port: 5432, user: "jrn", database: "jrn" },
    });
    fireEvent.change(screen.getByDisplayValue(/results stay in memory/), {
      target: { value: "postgresql" },
    });
    expect(screen.getAllByDisplayValue("jrn")).toHaveLength(2); // user + database
    fireEvent.click(saveButton());
    expect(onSave).toHaveBeenCalledWith(
      expect.objectContaining({
        database: expect.objectContaining({ user: "jrn", database: "jrn" }),
      }),
      "",
    );
  });

  it("leaves a configured connection alone", () => {
    // The defaults are for an empty form; they must not overwrite settings
    // that came back from the config file.
    renderPanel({
      dbDefaults: { user: "jrn", database: "jrn" },
      currentSettings: {
        ...BASE,
        database: { type: "postgresql", host: "h", port: 5432, database: "d", user: "u" },
      },
    });
    expect(screen.getByDisplayValue("u")).toBeInTheDocument();
    expect(screen.queryByDisplayValue("jrn")).not.toBeInTheDocument();
  });

  it("shows the verdict that comes back", () => {
    renderPanel({
      currentSettings: {
        ...BASE,
        database: { type: "postgresql", host: "h", port: 5432, database: "d", user: "u" },
      },
      settingsStatus: {
        kind: "db_test",
        status: "error",
        message: "password authentication failed for user \"u\"",
        nonce: 3,
      },
    });
    expect(
      screen.getByText(/password authentication failed/),
    ).toBeInTheDocument();
  });
});

describe("SettingsPanelInline — code generation", () => {
  it("regenerates when the group style changes", () => {
    const setGroupStyle = jest.fn();
    const onRegenerateCode = jest.fn();
    renderPanel({ setGroupStyle, onRegenerateCode });
    fireEvent.change(screen.getByDisplayValue("groups as @decorator"), {
      target: { value: "list" },
    });
    expect(setGroupStyle).toHaveBeenCalledWith("list");
    expect(onRegenerateCode).toHaveBeenCalledWith("list", true);
  });
});
