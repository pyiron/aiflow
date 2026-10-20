import React from "react";
import { render, screen, fireEvent } from "@testing-library/react";

import AIChat from "../AIChat";
import AIHistory, { describeEntry, formatSaved, fruitless } from "../AIHistory";
import { ConversationEntry } from "../types";

const entry = (over: Partial<ConversationEntry>): ConversationEntry => ({
  name: "20261007-095007 bulk energy",
  title: "bulk energy of aluminium",
  saved: "2026-10-07T09:50:07",
  messages: 12,
  workflows: 3,
  ...over,
});

// jsdom does no layout, so the chat panel's auto-scroll has nothing to call.
beforeAll(() => {
  Element.prototype.scrollIntoView = jest.fn();
});

describe("a history row", () => {
  it("says when the session ran, what was asked, and what came of it", () => {
    render(
      <AIHistory
        entries={[entry({})]}
        onLoad={jest.fn()}
        onDelete={jest.fn()}
        onOpenWorkflow={jest.fn()}
      />,
    );

    expect(screen.getByText("bulk energy of aluminium")).toBeInTheDocument();
    expect(screen.getByText(/12 messages · 3 workflows/)).toBeInTheDocument();
  });

  it("falls back to the file name when nothing was ever asked", () => {
    render(
      <AIHistory
        entries={[entry({ title: "", name: "unnamed" })]}
        onLoad={jest.fn()}
        onDelete={jest.fn()}
        onOpenWorkflow={jest.fn()}
      />,
    );

    expect(screen.getByText("unnamed")).toBeInTheDocument();
  });

  it("offers one chip per workflow the session produced", () => {
    const onOpenWorkflow = jest.fn();
    render(
      <AIHistory
        entries={[entry({})]}
        onLoad={jest.fn()}
        onDelete={jest.fn()}
        onOpenWorkflow={onOpenWorkflow}
      />,
    );

    expect(screen.getAllByText(/^v\d$/).map((b) => b.textContent)).toEqual([
      "v1",
      "v2",
      "v3",
    ]);

    fireEvent.click(screen.getByText("v2"));
    expect(onOpenWorkflow).toHaveBeenCalledWith(
      "20261007-095007 bulk energy",
      2,
    );
  });

  it("has no chips for a session that never produced a workflow", () => {
    render(
      <AIHistory
        entries={[entry({ workflows: 0 })]}
        onLoad={jest.fn()}
        onDelete={jest.fn()}
        onOpenWorkflow={jest.fn()}
      />,
    );

    expect(screen.queryByText(/^v\d$/)).toBeNull();
    expect(screen.getByText(/12 messages/).textContent).not.toMatch(/workflow/);
  });

  it("loads the session it was asked for", () => {
    const onLoad = jest.fn();
    render(
      <AIHistory
        entries={[entry({}), entry({ name: "another", title: "something else" })]}
        onLoad={onLoad}
        onDelete={jest.fn()}
        onOpenWorkflow={jest.fn()}
      />,
    );

    fireEvent.click(screen.getAllByText("Load chat")[1]);

    expect(onLoad).toHaveBeenCalledWith("another");
  });

  it("marks the session that is open in the Chat tab", () => {
    const { container } = render(
      <AIHistory
        entries={[entry({ name: "open one" }), entry({ name: "other" })]}
        current="open one"
        onLoad={jest.fn()}
        onDelete={jest.fn()}
        onOpenWorkflow={jest.fn()}
      />,
    );

    const rows = container.querySelectorAll(".history-entry");
    expect(rows[0].className).toContain("current");
    expect(rows[1].className).not.toContain("current");
  });
});

describe("deleting a session", () => {
  it("takes two clicks, because the working directory goes with it", () => {
    const onDelete = jest.fn();
    const { container } = render(
      <AIHistory
        entries={[entry({})]}
        onLoad={jest.fn()}
        onDelete={onDelete}
        onOpenWorkflow={jest.fn()}
      />,
    );
    const button = container.querySelector(".history-delete") as HTMLElement;

    fireEvent.click(button);
    expect(onDelete).not.toHaveBeenCalled();
    expect(button.textContent).toBe("Delete?");

    fireEvent.click(button);
    expect(onDelete).toHaveBeenCalledWith("20261007-095007 bulk energy");
  });

  it("disarms itself when the user looks away", () => {
    const onDelete = jest.fn();
    const { container } = render(
      <AIHistory
        entries={[entry({})]}
        onLoad={jest.fn()}
        onDelete={onDelete}
        onOpenWorkflow={jest.fn()}
      />,
    );
    const button = container.querySelector(".history-delete") as HTMLElement;

    fireEvent.click(button);
    fireEvent.blur(button);

    expect(button.textContent).toBe("🗑");
  });
});

describe("clearing out the sessions that produced nothing", () => {
  const mixed = [
    entry({ name: "built something", workflows: 2 }),
    entry({ name: "went nowhere", workflows: 0 }),
    entry({ name: "also nothing", workflows: 0 }),
  ];

  const sweepPanel = (onDeleteMany = jest.fn()) => {
    const view = render(
      <AIHistory
        entries={mixed}
        onLoad={jest.fn()}
        onDelete={jest.fn()}
        onDeleteMany={onDeleteMany}
        onOpenWorkflow={jest.fn()}
      />,
    );
    return { ...view, onDeleteMany };
  };

  it("counts what it would take before taking it", () => {
    sweepPanel();

    expect(screen.getByText("Select 2 without a workflow")).toBeInTheDocument();
  });

  it("marks the rows first, so the user sees the list before agreeing", () => {
    const { container, onDeleteMany } = sweepPanel();

    fireEvent.click(screen.getByText("Select 2 without a workflow"));

    expect(onDeleteMany).not.toHaveBeenCalled();
    const marked = container.querySelectorAll(".history-entry.selected");
    expect(marked).toHaveLength(2);
    // Never the one that built something.
    expect(
      (container.querySelectorAll(".history-entry")[0] as HTMLElement).className,
    ).not.toContain("selected");
  });

  it("removes exactly the marked ones on the second click", () => {
    const { onDeleteMany } = sweepPanel();

    fireEvent.click(screen.getByText("Select 2 without a workflow"));
    fireEvent.click(screen.getByText("Delete 2 marked?"));

    expect(onDeleteMany).toHaveBeenCalledWith(["went nowhere", "also nothing"]);
  });

  it("lets the user back out after seeing what is marked", () => {
    const { container, onDeleteMany } = sweepPanel();
    fireEvent.click(screen.getByText("Select 2 without a workflow"));

    fireEvent.click(screen.getByText("Cancel"));

    expect(onDeleteMany).not.toHaveBeenCalled();
    expect(container.querySelectorAll(".history-entry.selected")).toHaveLength(0);
  });

  it("is not offered when every session built something", () => {
    render(
      <AIHistory
        entries={[entry({ workflows: 1 })]}
        onLoad={jest.fn()}
        onDelete={jest.fn()}
        onDeleteMany={jest.fn()}
        onOpenWorkflow={jest.fn()}
      />,
    );

    expect(screen.queryByText(/without a workflow/)).toBeNull();
  });

  it("does not stay armed once there is nothing left to sweep", () => {
    const { rerender } = render(
      <AIHistory
        entries={mixed}
        onLoad={jest.fn()}
        onDelete={jest.fn()}
        onDeleteMany={jest.fn()}
        onOpenWorkflow={jest.fn()}
      />,
    );
    fireEvent.click(screen.getByText("Select 2 without a workflow"));

    rerender(
      <AIHistory
        entries={[entry({ name: "built something", workflows: 2 })]}
        onLoad={jest.fn()}
        onDelete={jest.fn()}
        onDeleteMany={jest.fn()}
        onOpenWorkflow={jest.fn()}
      />,
    );

    expect(screen.queryByText(/Delete 0 marked/)).toBeNull();
    expect(screen.queryByText("Cancel")).toBeNull();
  });

  it("knows which sessions produced nothing", () => {
    expect(fruitless(mixed)).toEqual(["went nowhere", "also nothing"]);
    expect(fruitless([entry({ workflows: undefined })])).toHaveLength(1);
  });
});

describe("an empty history", () => {
  it("says it fills up on its own rather than looking broken", () => {
    render(
      <AIHistory
        entries={[]}
        onLoad={jest.fn()}
        onDelete={jest.fn()}
        onOpenWorkflow={jest.fn()}
      />,
    );

    expect(screen.getByText(/No sessions yet/)).toBeInTheDocument();
  });
});

describe("the History tab inside the chat panel", () => {
  const panel = (props = {}) =>
    render(
      <AIChat
        aiData={[]}
        aiState={{ history: [entry({})], conversation: "20261007-095007 bulk energy" }}
        onLoadConversation={jest.fn()}
        onDeleteConversation={jest.fn()}
        onOpenWorkflow={jest.fn()}
        onRefreshHistory={jest.fn()}
        {...props}
      />,
    );

  it("opens on the chat, not on the history", () => {
    panel();

    expect(screen.queryByText("bulk energy of aluminium")).toBeNull();
    expect(screen.getByPlaceholderText(/Type your prompt/)).toBeInTheDocument();
  });

  it("asks Python for a fresh list when the tab is opened", () => {
    const onRefreshHistory = jest.fn();
    panel({ onRefreshHistory });

    fireEvent.click(screen.getByText("History"));

    expect(onRefreshHistory).toHaveBeenCalled();
    expect(screen.getByText("bulk energy of aluminium")).toBeInTheDocument();
  });

  it("keeps the prompt the user was typing while they look at the history", () => {
    panel();
    fireEvent.change(screen.getByPlaceholderText(/Type your prompt/), {
      target: { value: "half a thought" },
    });

    fireEvent.click(screen.getByText("History"));
    fireEvent.click(screen.getByText("Chat"));

    expect(
      (screen.getByPlaceholderText(/Type your prompt/) as HTMLTextAreaElement).value,
    ).toBe("half a thought");
  });

  it("goes back to the chat once a session has been loaded", () => {
    const onLoadConversation = jest.fn();
    panel({ onLoadConversation });
    fireEvent.click(screen.getByText("History"));

    fireEvent.click(screen.getByText("Load chat"));

    expect(onLoadConversation).toHaveBeenCalledWith("20261007-095007 bulk energy");
    expect(screen.getByPlaceholderText(/Type your prompt/)).toBeVisible();
  });

  it("puts the chat away and empties the panel on New chat", () => {
    const onNewConversation = jest.fn();
    panel({ onNewConversation });

    fireEvent.click(screen.getByText("New chat"));

    expect(onNewConversation).toHaveBeenCalled();
  });

  it("does not start a new chat out from under a running assistant", () => {
    const onNewConversation = jest.fn();
    panel({ onNewConversation, aiState: { running: true } });

    fireEvent.click(screen.getByText("New chat"));

    expect(onNewConversation).not.toHaveBeenCalled();
  });
});

describe("the row's own summaries", () => {
  it("counts one message and one workflow in the singular", () => {
    expect(describeEntry({ name: "x", messages: 1, workflows: 1 })).toBe(
      "1 message · 1 workflow",
    );
  });

  it("shows an unreadable timestamp as it stands rather than as Invalid Date", () => {
    expect(formatSaved("not a date")).toBe("not a date");
    expect(formatSaved(undefined)).toBe("");
  });
});
