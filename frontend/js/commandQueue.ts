/**
 * The commands the browser sends to Python, one at a time.
 *
 * Every command is a value of the widget model's single `commands` trait, and
 * a value set while an earlier one has not gone out yet replaces it: of two
 * commands set in the same tick only the last arrives.  That is what happens
 * when releasing a slider commits its value and, in the same tick, changes
 * the node selection, so the value was lost.  Pushing through this queue
 * sends the first command at once and every other one `gapMs` after the one
 * before it, in the order pushed.
 */
export interface CommandQueue {
  push(message: string): void;
}

export function createCommandQueue(
  send: (message: string) => void,
  gapMs: number,
): CommandQueue {
  const waiting: string[] = [];
  let busy = false;

  const next = () => {
    const message = waiting.shift();
    if (message === undefined) {
      busy = false;
      return;
    }
    try {
      send(message);
    } catch {
      // One failed send must not stop the commands behind it.
    }
    setTimeout(next, gapMs);
  };

  return {
    push(message) {
      waiting.push(message);
      if (!busy) {
        busy = true;
        next();
      }
    },
  };
}
