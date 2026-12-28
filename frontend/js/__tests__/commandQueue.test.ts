import { createCommandQueue } from "../commandQueue";

describe("createCommandQueue", () => {
  beforeEach(() => jest.useFakeTimers());
  afterEach(() => jest.useRealTimers());

  it("sends the first command at once", () => {
    const sent: string[] = [];
    const queue = createCommandQueue((m) => sent.push(m), 25);
    queue.push("a");
    expect(sent).toEqual(["a"]);
  });

  it("holds commands pushed in the same tick back and sends each in turn, in order", () => {
    const sent: string[] = [];
    const queue = createCommandQueue((m) => sent.push(m), 25);
    queue.push("change_node_value");
    queue.push("selected_nodes");
    queue.push("run");
    expect(sent).toEqual(["change_node_value"]);
    jest.advanceTimersByTime(25);
    expect(sent).toEqual(["change_node_value", "selected_nodes"]);
    jest.advanceTimersByTime(25);
    expect(sent).toEqual(["change_node_value", "selected_nodes", "run"]);
  });

  it("never has two commands out within the gap", () => {
    const times: number[] = [];
    const queue = createCommandQueue(() => times.push(Date.now()), 25);
    queue.push("a");
    queue.push("b");
    jest.advanceTimersByTime(100);
    expect(times[1] - times[0]).toBeGreaterThanOrEqual(25);
  });

  it("sends a command pushed after the queue went quiet at once", () => {
    const sent: string[] = [];
    const queue = createCommandQueue((m) => sent.push(m), 25);
    queue.push("a");
    jest.advanceTimersByTime(100);
    queue.push("b");
    expect(sent).toEqual(["a", "b"]);
  });

  it("keeps sending when one send throws", () => {
    const sent: string[] = [];
    const queue = createCommandQueue((m) => {
      if (m === "bad") throw new Error("boom");
      sent.push(m);
    }, 25);
    expect(() => queue.push("bad")).not.toThrow();
    queue.push("good");
    jest.advanceTimersByTime(25);
    expect(sent).toEqual(["good"]);
  });
});
