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
            backend: "openai",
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
      backend: "openai",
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

  it("loads the conversation picked from the list", () => {
    const onLoadConversation = jest.fn();
    render(
      <AIChat
        aiData={[]}
        onLoadConversation={onLoadConversation}
        aiState={{ conversations: ["al energy", "sweep"] }}
      />,
    );

    fireEvent.change(screen.getByTitle(/Replace the chat/), {
      target: { value: "sweep" },
    });

    expect(onLoadConversation).toHaveBeenCalledWith("sweep");
  });
});
