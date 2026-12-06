import React from "react";
import { render, screen, fireEvent } from "@testing-library/react";

import AIChat from "../AIChat";
import { AIConfig, ChatMessage } from "../types";

// jsdom does no layout, so the panel's auto-scroll has nothing to call.
beforeAll(() => {
  Element.prototype.scrollIntoView = jest.fn();
});

const message = (over: Partial<ChatMessage>): ChatMessage => ({
  id: "1",
  role: "assistant",
  content: "hello",
  timestamp: "2026-01-01T10:00:00",
  ...over,
});

describe("the control bar", () => {
  it("sends the prompt together with the settings it is showing", () => {
    const onSendMessage = jest.fn();
    render(
      <AIChat
        aiData={[]}
        onSendMessage={onSendMessage}
        aiState={{
          config: {
            harness: "deepagents",
            mode: "edit",
            verify: "constructs",
            max_repairs: 2,
          },
        }}
      />,
    );

    fireEvent.change(screen.getByPlaceholderText(/Type your prompt/), {
      target: { value: "add a Bulk node" },
    });
    fireEvent.click(screen.getByText("Send"));

    expect(onSendMessage).toHaveBeenCalledTimes(1);
    const [text, config] = onSendMessage.mock.calls[0] as [string, AIConfig];
    expect(text).toBe("add a Bulk node");
    expect(config).toMatchObject({
      harness: "deepagents",
      mode: "edit",
      verify: "constructs",
      max_repairs: 2,
    });
  });

  it("opens on the settings Python sent, not on the defaults", () => {
    render(
      <AIChat aiData={[]} aiState={{ config: { mode: "edit", verify: "constructs" } }} />,
    );

    expect((screen.getByTitle(/Start from an empty canvas/) as HTMLSelectElement).value)
      .toBe("edit");
    expect((screen.getByTitle(/'Run it' proves/) as HTMLSelectElement).value)
      .toBe("constructs");
  });

  it("persists a change as soon as it is made", () => {
    const onConfigChange = jest.fn();
    render(<AIChat aiData={[]} onConfigChange={onConfigChange} />);

    fireEvent.change(screen.getByTitle(/Start from an empty canvas/), {
      target: { value: "edit" },
    });

    expect(onConfigChange).toHaveBeenCalledWith(
      expect.objectContaining({ mode: "edit" }),
    );
  });

  it("keeps the user's choice when Python echoes the old settings back", () => {
    const { rerender } = render(
      <AIChat aiData={[]} aiState={{ config: { mode: "create" } }} />,
    );

    fireEvent.change(screen.getByTitle(/Start from an empty canvas/), {
      target: { value: "edit" },
    });
    // A stale ai_state arrives (another tab, or the round trip in flight).
    rerender(<AIChat aiData={[]} aiState={{ config: { mode: "create" } }} />);

    expect((screen.getByTitle(/Start from an empty canvas/) as HTMLSelectElement).value)
      .toBe("edit");
  });

  it("opens on the model Python sent and offers every one that engine has", () => {
    render(
      <AIChat
        aiData={[]}
        aiState={{
          config: { harness: "deepagents", model: "qwen3-32b" },
          models: { deepagents: ["qwen3-32b", "openai-gpt-oss-120b"] },
        }}
      />,
    );

    const select = screen.getByTitle("Which model to ask") as HTMLSelectElement;
    expect(select.value).toBe("qwen3-32b");
    // Regression: an <input list> datalist filtered these against the value in
    // the field, leaving the dropdown showing only the model already chosen.
    expect(Array.from(select.options).map((o) => o.value)).toEqual([
      "qwen3-32b",
      "openai-gpt-oss-120b",
      "__custom__",
    ]);
  });

  it("offers every model of the engine even though one is already chosen", () => {
    render(
      <AIChat
        aiData={[]}
        aiState={{
          config: { model: "sonnet" },
          models: { claude: ["sonnet", "opus", "haiku", "fable"] },
        }}
      />,
    );

    const select = screen.getByTitle("Which model to ask") as HTMLSelectElement;
    expect(Array.from(select.options).map((o) => o.value)).toEqual(
      expect.arrayContaining(["sonnet", "opus", "haiku", "fable"]),
    );
  });

  it("sends a model the list never offered", () => {
    const onSendMessage = jest.fn();
    render(<AIChat aiData={[]} onSendMessage={onSendMessage} />);

    fireEvent.change(screen.getByTitle("Which model to ask"), {
      target: { value: "__custom__" },
    });
    fireEvent.change(screen.getByPlaceholderText("model id"), {
      target: { value: "claude-haiku-4-5-20251001" },
    });
    fireEvent.change(screen.getByPlaceholderText(/Type your prompt/), {
      target: { value: "add a Bulk node" },
    });
    fireEvent.click(screen.getByText("Send"));

    expect(onSendMessage.mock.calls[0][1]).toMatchObject({
      model: "claude-haiku-4-5-20251001",
    });
  });

  it("shows a typed-in model in the free-text field, not as a missing option", () => {
    render(
      <AIChat
        aiData={[]}
        aiState={{
          config: { model: "claude-opus-5" },
          models: { claude: ["sonnet", "opus"] },
        }}
      />,
    );

    expect((screen.getByTitle("Which model to ask") as HTMLSelectElement).value)
      .toBe("__custom__");
    expect((screen.getByPlaceholderText("model id") as HTMLInputElement).value)
      .toBe("claude-opus-5");
  });

  it("reports what the engine said about the model", () => {
    render(
      <AIChat
        aiData={[]}
        aiState={{
          config: { harness: "deepagents", model: "qwen3-32b" },
          models: { deepagents: ["qwen3-32b"] },
          model_check: {
            status: "ok",
            message: "qwen3-32b is available.",
            effective: "qwen3-32b",
            model: "qwen3-32b",
            harness: "deepagents",
          },
        }}
      />,
    );

    expect(screen.getByTitle("qwen3-32b is available.")).toHaveTextContent("✓");
  });

  it("says which model will really be sent when the engine substitutes one", () => {
    render(
      <AIChat
        aiData={[]}
        aiState={{
          config: { harness: "claude", model: "" },
          model_check: {
            status: "replaced",
            message: "No model set — sonnet will be used.",
            effective: "sonnet",
            model: "",
            harness: "claude",
          },
        }}
      />,
    );

    expect(screen.getByText(/sends sonnet/)).toBeInTheDocument();
  });

  it("drops a verdict that is no longer about the model on screen", () => {
    render(
      <AIChat
        aiData={[]}
        aiState={{
          config: { model: "opus" },
          // Still the answer for the model that was set before this one.
          model_check: {
            status: "ok",
            message: "sonnet is available.",
            model: "sonnet",
            harness: "claude",
          },
        }}
      />,
    );

    expect(document.querySelector(".ai-model-check")).toBeNull();
  });

  it("takes the model along when the engine changes under it", () => {
    const onConfigChange = jest.fn();
    render(
      <AIChat
        aiData={[]}
        onConfigChange={onConfigChange}
        aiState={{
          config: { harness: "claude", model: "opus" },
          models: { claude: ["sonnet", "opus"], deepagents: ["qwen3-32b"] },
        }}
      />,
    );

    fireEvent.change(document.querySelector(".ai-harness-select")!, {
      target: { value: "deepagents" },
    });

    // "opus" means nothing to the Deep Agents engine.
    expect(onConfigChange).toHaveBeenCalledWith(
      expect.objectContaining({ harness: "deepagents", model: "qwen3-32b" }),
    );
  });

  it("keeps a model both engines understand", () => {
    const onConfigChange = jest.fn();
    render(
      <AIChat
        aiData={[]}
        onConfigChange={onConfigChange}
        aiState={{
          config: { harness: "claude", model: "shared" },
          models: { claude: ["shared"], deepagents: ["shared", "other"] },
        }}
      />,
    );

    fireEvent.change(document.querySelector(".ai-harness-select")!, {
      target: { value: "deepagents" },
    });

    expect(onConfigChange).toHaveBeenCalledWith(
      expect.objectContaining({ harness: "deepagents", model: "shared" }),
    );
  });

  it("offers exactly the engines Python reports", () => {
    render(
      <AIChat
        aiData={[]}
        aiState={{
          config: { harness: "claude" },
          models: { claude: ["sonnet"], deepagents: [], elsewhere: [] },
        }}
      />,
    );

    const select = document.querySelector(".ai-harness-select") as HTMLSelectElement;
    expect(Array.from(select.options).map((o) => [o.value, o.text])).toEqual([
      ["claude", "Claude Code"],
      ["deepagents", "Deep Agents"],
      ["elsewhere", "elsewhere"],
    ]);
  });

  it("asks the engines for their model lists on request", () => {
    const onRefreshModels = jest.fn();
    render(
      <AIChat
        aiData={[]}
        onRefreshModels={onRefreshModels}
        aiState={{ config: { harness: "deepagents" } }}
      />,
    );

    fireEvent.click(screen.getByTitle(/Ask the engines again/));

    expect(onRefreshModels).toHaveBeenCalledTimes(1);
  });

  it("clamps the repair budget to something the backend will accept", () => {
    const onConfigChange = jest.fn();
    render(<AIChat aiData={[]} onConfigChange={onConfigChange} />);

    fireEvent.change(screen.getByTitle(/How many times/), {
      target: { value: "99" },
    });

    expect(onConfigChange).toHaveBeenCalledWith(
      expect.objectContaining({ max_repairs: 10 }),
    );
  });
});

describe("the prompt field", () => {
  const typeAndPress = (init: KeyboardEventInit) => {
    const onSendMessage = jest.fn();
    // Where the notebook binds "run this cell": on document, in capture.
    const onHostKey = jest.fn();
    document.addEventListener("keydown", onHostKey, true);
    try {
      render(<AIChat aiData={[]} onSendMessage={onSendMessage} />);
      const field = screen.getByPlaceholderText(/Type your prompt/);
      fireEvent.change(field, { target: { value: "build me a workflow" } });
      fireEvent.keyDown(field, { key: "Enter", ...init });
    } finally {
      document.removeEventListener("keydown", onHostKey, true);
    }
    return { onSendMessage, onHostKey };
  };

  it("sends on Enter", () => {
    const { onSendMessage } = typeAndPress({});

    expect(onSendMessage).toHaveBeenCalledWith(
      "build me a workflow",
      expect.anything(),
    );
  });

  it("adds a line on Shift+Enter instead of sending", () => {
    const { onSendMessage } = typeAndPress({ shiftKey: true });

    expect(onSendMessage).not.toHaveBeenCalled();
  });

  // Shift+Enter reaching the host runs the Jupyter cell, which rebuilds the
  // whole GUI and loses the conversation — so neither form may escape.
  it("keeps Shift+Enter away from the Jupyter cell around it", () => {
    expect(typeAndPress({ shiftKey: true }).onHostKey).not.toHaveBeenCalled();
  });

  it("keeps a plain Enter away from it too", () => {
    expect(typeAndPress({}).onHostKey).not.toHaveBeenCalled();
  });
});

describe("while a run is in flight", () => {
  it("offers Stop instead of accepting another prompt", () => {
    const onStop = jest.fn();
    const onSendMessage = jest.fn();
    render(
      <AIChat
        aiData={[]}
        aiState={{ running: true }}
        onStop={onStop}
        onSendMessage={onSendMessage}
      />,
    );

    fireEvent.click(screen.getByText(/Stop/));
    expect(onStop).toHaveBeenCalled();

    expect(screen.getByText("Send")).toBeDisabled();
    expect(screen.getByPlaceholderText(/press Stop/)).toBeDisabled();
    expect(screen.getByTitle(/Start from an empty canvas/)).toBeDisabled();
  });

  it("has no Stop button when nothing is running", () => {
    render(<AIChat aiData={[]} onStop={jest.fn()} />);

    expect(screen.queryByText(/Stop/)).toBeNull();
  });
});

describe("message rendering", () => {
  it("shows a tool call as one line and its detail on demand", () => {
    render(
      <AIChat
        aiData={[
          message({
            role: "tool",
            content: "add_node",
            tool: "add_node",
            toolArgs: '{"label": "al"}',
            toolResult: "Added 'al'.",
          }),
        ]}
      />,
    );

    // Folded into the activity block first, then into the tool line itself.
    expect(screen.queryByText(/Added 'al'/)).toBeNull();
    fireEvent.click(screen.getByText(/1 step/));
    fireEvent.click(screen.getByText(/add_node/));
    expect(screen.getByText(/Added 'al'/)).toBeInTheDocument();
  });

  it("asks about a destructive call and reports the answer back", () => {
    const onConfirm = jest.fn();
    const pending = message({
      role: "confirm",
      content: "The assistant wants to run delete_node.",
      tool: "delete_node",
      toolArgs: '{"label": "al"}',
      pendingId: "p-1",
      status: "pending",
    });
    const { rerender } = render(
      <AIChat aiData={[pending]} onConfirm={onConfirm} />,
    );

    fireEvent.click(screen.getByText("Apply"));
    expect(onConfirm).toHaveBeenCalledWith("p-1", true);

    // Python marks the message once it has been answered.
    rerender(
      <AIChat
        aiData={[{ ...pending, status: "approved" }]}
        onConfirm={onConfirm}
      />,
    );
    expect(screen.queryByText("Apply")).toBeNull();
    expect(screen.getByText("Applied.")).toBeInTheDocument();
  });

  it("shows a question the run ended without as stopped, not as answered", () => {
    render(
      <AIChat
        aiData={[
          message({
            role: "confirm",
            content: "The assistant wants to run delete_node.",
            tool: "delete_node",
            pendingId: "p-3",
            status: "stopped",
          }),
        ]}
      />,
    );
    expect(screen.queryByText("Apply")).toBeNull();
    expect(screen.queryByText("Discarded.")).toBeNull();
    expect(screen.getByText(/Stopped before it was answered/)).toBeInTheDocument();
  });

  it("passes a Discard on as a refusal", () => {
    const onConfirm = jest.fn();
    render(
      <AIChat
        aiData={[
          message({
            role: "confirm",
            content: "run clear_workflow?",
            tool: "clear_workflow",
            pendingId: "p-2",
            status: "pending",
          }),
        ]}
        onConfirm={onConfirm}
      />,
    );

    fireEvent.click(screen.getByText("Discard"));
    expect(onConfirm).toHaveBeenCalledWith("p-2", false);
  });

  it("colours a failed step differently from a finished one", () => {
    render(
      <AIChat
        aiData={[
          message({ id: "a", role: "system", content: "all good", status: "ok" }),
          message({ id: "b", role: "system", content: "it broke", status: "error" }),
        ]}
      />,
    );

    expect(screen.getByText("all good")).toHaveStyle({ color: "#198754" });
    expect(screen.getByText("it broke")).toHaveStyle({ color: "#dc3545" });
  });

  it("shows the workflow a progress line says reached the canvas", () => {
    // On the Claude Code path this message is the only one carrying the
    // listing — the agent writes workflow.py rather than calling a tool — so
    // without it there is no version history to go back through at all.
    render(
      <AIChat
        aiData={[
          message({
            role: "system",
            content: "Applied. The canvas now holds 13 nodes.",
            status: "ok",
            code: "wf = 1",
          }),
        ]}
      />,
    );

    expect(screen.getByText(/Applied\. The canvas now holds/)).toBeInTheDocument();
    expect(screen.getByText("Workflow v1")).toBeInTheDocument();
  });

  it("offers an earlier version back, but not the one already on the canvas", () => {
    const onApplyCode = jest.fn();
    const { container } = render(
      <AIChat
        aiData={[
          message({ id: "a", role: "system", content: "Applied.", code: "wf = 1" }),
          message({ id: "b", role: "system", content: "Applied.", code: "wf = 2" }),
        ]}
        onApplyCode={onApplyCode}
      />,
    );

    expect(screen.getByText("Workflow v1")).toBeInTheDocument();
    expect(screen.getByText("Workflow v2")).toBeInTheDocument();

    // Only v1 can be restored — v2 is what the canvas already holds.
    const applies = container.querySelectorAll(".code-block-apply");
    expect(applies).toHaveLength(1);
    fireEvent.click(applies[0]);
    expect(onApplyCode).toHaveBeenCalledWith("wf = 1");
  });

  it("still renders a plain assistant reply", () => {
    render(<AIChat aiData={[message({ content: "here is your workflow" })]} />);

    expect(screen.getByText("here is your workflow")).toBeInTheDocument();
  });
});


describe("the thought process", () => {
  const thinking = (n: number, content: string): ChatMessage =>
    message({ id: `t${n}`, role: "thinking", content });

  it("shows what the assistant is doing while it is working", () => {
    render(
      <AIChat
        aiData={[
          message({ id: "u", role: "user", content: "build me a workflow" }),
          thinking(1, "Reading the node index"),
          thinking(2, "Wiring Bulk into StaticEnergy"),
        ]}
        aiState={{ running: true }}
      />,
    );

    // Open by itself: waiting with nothing to look at is the thing being fixed.
    expect(screen.getByText("Reading the node index")).toBeInTheDocument();
    expect(screen.getByText("Wiring Bulk into StaticEnergy")).toBeInTheDocument();
    expect(screen.getByText(/2 steps/)).toBeInTheDocument();
  });

  it("folds the steps away once the run is over, and back out on request", () => {
    render(
      <AIChat
        aiData={[
          thinking(1, "Reading the node index"),
          thinking(2, "Wiring Bulk into StaticEnergy"),
          message({ id: "a", role: "assistant", content: "Done." }),
        ]}
        aiState={{ running: false }}
      />,
    );

    expect(screen.queryByText("Reading the node index")).toBeNull();
    expect(screen.getByText("Done.")).toBeInTheDocument();

    fireEvent.click(screen.getByText(/2 steps/));
    expect(screen.getByText("Reading the node index")).toBeInTheDocument();
  });

  it("keeps a block the user closed closed, even while the run continues", () => {
    const { container, rerender } = render(
      <AIChat aiData={[thinking(1, "step one")]} aiState={{ running: true }} />,
    );

    fireEvent.click(screen.getByText(/1 step/));
    expect(container.querySelector(".activity-steps")).toBeNull();

    rerender(
      <AIChat
        aiData={[thinking(1, "step one"), thinking(2, "step two")]}
        aiState={{ running: true }}
      />,
    );
    // Still shut, and the newest step shows only as the summary line.
    expect(container.querySelector(".activity-steps")).toBeNull();
    expect(screen.getByText("step two")).toHaveClass("activity-summary");
  });

  it("groups each stretch of work separately", () => {
    render(
      <AIChat
        aiData={[
          thinking(1, "first attempt"),
          message({ id: "s", role: "system", content: "repair 1/3 — executes_fail" }),
          thinking(2, "second attempt"),
        ]}
        aiState={{ running: false }}
      />,
    );

    expect(screen.getAllByText(/1 step/)).toHaveLength(2);
    expect(screen.getByText(/repair 1\/3/)).toBeInTheDocument();
  });
});

describe("saving and loading a conversation", () => {
  it("saves under the name in the box", () => {
    const onSaveConversation = jest.fn();
    render(
      <AIChat
        aiData={[message({ role: "user", content: "bulk energy of aluminium" })]}
        onSaveConversation={onSaveConversation}
      />,
    );

    fireEvent.change(screen.getByTitle(/Name to save/), {
      target: { value: "al energy" },
    });
    fireEvent.click(screen.getByText("Save"));

    expect(onSaveConversation).toHaveBeenCalledWith("al energy");
  });

  it("suggests a name from the first request when the box is empty", () => {
    const onSaveConversation = jest.fn();
    render(
      <AIChat
        aiData={[message({ role: "user", content: "bulk energy of aluminium" })]}
        onSaveConversation={onSaveConversation}
      />,
    );

    fireEvent.click(screen.getByText("Save"));

    expect(onSaveConversation).toHaveBeenCalledWith("bulk energy of aluminium");
  });

  it("will not save an empty chat", () => {
    const onSaveConversation = jest.fn();
    render(<AIChat aiData={[]} onSaveConversation={onSaveConversation} />);

    fireEvent.click(screen.getByText("Save"));

    expect(onSaveConversation).not.toHaveBeenCalled();
  });

  // Loading one back is the History tab's job now — see AIHistory.test.tsx.
  it("offers the name it will save under as the box's placeholder", () => {
    render(
      <AIChat
        aiData={[message({ role: "user", content: "a sweep over lattice constants" })]}
        onSaveConversation={jest.fn()}
      />,
    );

    expect(
      screen.getByTitle(/Name to save this conversation/),
    ).toHaveAttribute("placeholder", "a sweep over lattice constants");
  });
});
