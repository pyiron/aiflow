import React, { useState, useMemo, useEffect, useRef } from "react";
import { DbData, DbRow } from "./types";
import { COLOR, BORDER, SURFACE, TEXT, FONT } from "./theme";

interface FilterArgs {
  qualname: string;
  module: string;
  user: string;
  has_output: boolean;
  is_terminal: boolean;
  /** Only nodes handed to a queue and never collected. */
  outstanding: boolean;
  /** Only the cells of this sweep: rows whose master_hash is this hash. */
  master_hash?: string;
}

interface DatabasePanelProps {
  dbData: DbData;
  isVisible: boolean;
  onRefresh: () => void;
  onFilter: (filters: FilterArgs) => void;
  onToDataFrame: (filters: FilterArgs) => void;
  onOpenWorkflow: (id: number) => void;
  onAddAsGroup: (id: number) => void;
  onRecover: (id: number) => void;
  /** Rows whose recovery is still in flight — their button shows a spinner. */
  recoveringIds?: Set<number>;
  /** What happened to a row's queue job — the post-mortem in the Output panel. */
  onJobInfo: (id: number) => void;
  onDeleteNode: (id: number) => void;
  /** Archive a dead job's files and free the cache key for a new submission. */
  onRetry: (id: number) => void;
  /** Complete every outstanding row whose result is already on disk. */
  onCollectReady: () => void;
  maxHeight?: string;
}

/** Whether this row's job ended without ever writing a result.
 *
 * The backend fills ``final_state`` only for a job the live queue has lost and
 * that left nothing behind, so its presence *is* the "this one died" flag —
 * and the one case where Retry, rather than Recover, is what the user wants. */
function jobDied(row: DbRow): boolean {
  return !!row.status && !row.result_ready && !!row.final_state;
}

/* Rendered by the component rather than appended to a stylesheet, for the
 * reason spelled out on `SPIN_CSS` in TabStrip.tsx. */
const SPIN_CSS = `@keyframes pf-db-spin { to { transform: rotate(360deg); } }`;

/** The marker on a row whose result the backend is still collecting. */
function RecoveringMark({ color }: { color: string }) {
  return (
    <svg
      data-testid="db-recovering"
      aria-label="recovering"
      width="9"
      height="9"
      viewBox="0 0 24 24"
      style={{ animation: "pf-db-spin 1s linear infinite", display: "block" }}
    >
      <circle
        cx="12"
        cy="12"
        r="9"
        fill="none"
        stroke={color}
        strokeWidth="4"
        strokeDasharray="42 15"
      />
    </svg>
  );
}

const CELL: React.CSSProperties = {
  padding: "4px 8px",
  borderBottom: `1px solid ${BORDER.light}`,
  fontSize: `${FONT.baseUI}px`,
  whiteSpace: "nowrap",
  overflow: "hidden",
  textOverflow: "ellipsis",
  maxWidth: "160px",
  verticalAlign: "middle",
};

const HEADER_CELL: React.CSSProperties = {
  ...CELL,
  fontWeight: 600,
  background: COLOR.gray100,
  color: TEXT.secondary,
  fontSize: `${FONT.smallUI}px`,
  textTransform: "uppercase",
  letterSpacing: "0.04em",
  position: "sticky",
  top: 0,
  zIndex: 1,
};

const COLUMNS: Array<{ label: string; key: keyof DbRow | null; sortable: boolean }> = [
  { label: "id",         key: "id",          sortable: true  },
  { label: "",           key: null,           sortable: false },
  { label: "qualname",   key: "qualname",     sortable: true  },
  { label: "module",     key: "module",       sortable: true  },
  { label: "version",    key: "version",      sortable: true  },
  { label: "user",       key: "user",         sortable: true  },
  { label: "start_time", key: "start_time",   sortable: true  },
  { label: "cpu (s)",    key: "cpu_time",     sortable: true  },
  { label: "cores",      key: "cores",        sortable: true  },
  { label: "gpu",        key: "gpus",         sortable: true  },
  { label: "output",     key: "has_output",   sortable: true  },
  { label: "size",       key: "file_size",    sortable: true  },
  { label: "terminal",   key: "is_terminal",  sortable: true  },
  { label: "executor",   key: "executor",     sortable: true  },
  { label: "status",     key: "status",       sortable: true  },
];

// The second column carries the row's buttons; an outstanding row now shows up
// to six of them (open, group, collect, job report, retry, delete).  They sit
// next to the id rather than at the end so a narrow panel never scrolls them
// out of reach — the descriptive columns are the ones that may be cut off.
const DEFAULT_WIDTHS = [36, 150, 110, 110, 60, 60, 100, 54, 44, 38, 42, 54, 42, 90, 150];

function formatFileSize(bytes: number | null): string {
  if (bytes == null) return "—";
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(1)} GB`;
  if (bytes >= 1e6) return `${(bytes / 1e6).toFixed(1)} MB`;
  if (bytes >= 1e3) return `${(bytes / 1e3).toFixed(1)} KB`;
  return `${bytes} B`;
}

/** What a row's queue state should read as in the status column.
 *
 * A finished row says nothing — most rows are finished, and a column of
 * "done" carries no information.  A submitted one says as much as is known:
 * the scheduler state and job id while the job runs, "ready to collect" once
 * the result is on disk, and — for a job that is no longer in the queue — how
 * it ended rather than the scheduler's own uninformative "gone", which covers
 * both a job that finished this morning and one that was killed. */
function statusText(row: DbRow): string {
  if (!row.status) return "";
  const job = row.queue_id != null ? ` ${row.queue_id}` : "";
  if (row.result_ready) return `${row.status} · ready to collect${job}`;
  if (jobDied(row)) return `${row.status} · ${row.final_state}${job}`;
  // No result, no job in the queue and nothing in the accounting record: say
  // that in words, because "gone" reads like "collected" and is neither.
  if (row.queue_status === "gone") return `${row.status} · no result${job}`;
  const state = row.queue_status ? ` · ${row.queue_status}${job}` : job ? ` ·${job}` : "";
  return `${row.status}${state}`;
}

// ---------------------------------------------------------------------------
// DfTable — sortable, resizable dynamic table for the "→ DF" export view
// ---------------------------------------------------------------------------
function DfTable({
  columns,
  rows,
  onOpenWorkflow,
  onAddAsGroup,
}: {
  columns: string[];
  rows: unknown[][];
  onOpenWorkflow: (id: number) => void;
  onAddAsGroup: (id: number) => void;
}) {
  const idColIdx = columns.indexOf("id");
  const [sortCol, setSortCol] = useState<number | null>(null);
  const [sortDir, setSortDir] = useState<"asc" | "desc">("asc");
  const [colWidths, setColWidths] = useState<number[]>(() => columns.map(() => 100));
  const [selectedIds, setSelectedIds] = useState<Set<number>>(new Set());
  const [showOnlySelected, setShowOnlySelected] = useState(false);
  const [lastClickedId, setLastClickedId] = useState<number | null>(null);

  useEffect(() => {
    setColWidths(columns.map(() => 100));
    setSortCol(null);
    setSelectedIds(new Set());
    setShowOnlySelected(false);
    setLastClickedId(null);
  }, [columns.join("\0")]);

  const handleSort = (i: number) => {
    if (sortCol === i) setSortDir((d) => (d === "asc" ? "desc" : "asc"));
    else { setSortCol(i); setSortDir("asc"); }
  };

  const startResize = (colIndex: number, e: React.MouseEvent) => {
    e.preventDefault();
    const startX = e.clientX;
    const startW = colWidths[colIndex];
    const onMouseMove = (me: MouseEvent) => {
      const newW = Math.max(40, startW + me.clientX - startX);
      setColWidths((ws) => ws.map((w, i) => (i === colIndex ? newW : w)));
    };
    const onMouseUp = () => {
      document.removeEventListener("mousemove", onMouseMove);
      document.removeEventListener("mouseup", onMouseUp);
    };
    document.addEventListener("mousemove", onMouseMove);
    document.addEventListener("mouseup", onMouseUp);
  };

  const sortedRows = useMemo(() => {
    if (sortCol === null) return rows;
    return [...rows].sort((a, b) => {
      const av = a[sortCol] ?? "";
      const bv = b[sortCol] ?? "";
      if (av < bv) return sortDir === "asc" ? -1 : 1;
      if (av > bv) return sortDir === "asc" ? 1 : -1;
      return 0;
    });
  }, [rows, sortCol, sortDir]);

  const rowId = (row: unknown[]) =>
    idColIdx >= 0 ? Number(row[idColIdx]) : -1;

  const displayedRows = showOnlySelected
    ? sortedRows.filter((r) => selectedIds.has(rowId(r as unknown[])))
    : sortedRows;

  const allDisplayedSelected =
    displayedRows.length > 0 &&
    displayedRows.every((r) => selectedIds.has(rowId(r as unknown[])));

  const handleCheckboxClick = (id: number, e: React.MouseEvent<HTMLInputElement>) => {
    if (e.shiftKey && lastClickedId !== null) {
      // Range-select: add all rows between lastClickedId and id (inclusive).
      const ids = displayedRows.map((r) => rowId(r as unknown[]));
      const lastIdx = ids.indexOf(lastClickedId);
      const currIdx = ids.indexOf(id);
      if (lastIdx >= 0 && currIdx >= 0) {
        const [from, to] = lastIdx < currIdx ? [lastIdx, currIdx] : [currIdx, lastIdx];
        const rangeIds = ids.slice(from, to + 1);
        setSelectedIds((prev) => {
          const next = new Set(prev);
          rangeIds.forEach((rid) => next.add(rid));
          return next;
        });
      }
    } else {
      // Plain click or Cmd/Ctrl+click: toggle individual row.
      setSelectedIds((prev) => {
        const next = new Set(prev);
        if (next.has(id)) next.delete(id); else next.add(id);
        return next;
      });
    }
    setLastClickedId(id);
  };

  const toggleAll = () => {
    setSelectedIds((prev) => {
      const next = new Set(prev);
      if (allDisplayedSelected) {
        displayedRows.forEach((r) => next.delete(rowId(r as unknown[])));
      } else {
        displayedRows.forEach((r) => next.add(rowId(r as unknown[])));
      }
      return next;
    });
  };

  const btnStyle: React.CSSProperties = {
    padding: "3px 10px",
    border: `1px solid ${BORDER.medium}`,
    borderRadius: "3px",
    background: COLOR.white,
    color: TEXT.primary,
    cursor: "pointer",
    fontSize: `${FONT.smallUI}px`,
  };

  return (
    <>
      {selectedIds.size > 0 && (
        <div style={{ display: "flex", gap: "6px", alignItems: "center", padding: "4px 0" }}>
          <span style={{ fontSize: `${FONT.smallUI}px`, color: TEXT.secondary }}>
            {selectedIds.size} selected
          </span>
          {showOnlySelected ? (
            <button
              title="Show every row again, keeping the current selection"
              style={btnStyle}
              onClick={() => setShowOnlySelected(false)}
            >
              Show all
            </button>
          ) : (
            <button
              title="Hide every row that is not selected"
              style={btnStyle}
              onClick={() => setShowOnlySelected(true)}
            >
              Filter to selected
            </button>
          )}
        </div>
      )}
      <table style={{ width: "100%", borderCollapse: "collapse", tableLayout: "fixed", fontSize: `${FONT.baseUI}px` }}>
        <colgroup>
          <col style={{ width: "28px" }} />
          <col style={{ width: "64px" }} />
          {colWidths.map((w, i) => <col key={i} style={{ width: `${w}px` }} />)}
        </colgroup>
        <thead>
          <tr>
            <th style={{ ...HEADER_CELL, cursor: "default", padding: "4px 6px" }}>
              <input
                type="checkbox"
                checked={allDisplayedSelected}
                onChange={toggleAll}
                style={{ cursor: "pointer" }}
              />
            </th>
            <th style={{ ...HEADER_CELL, cursor: "default" }} />
            {columns.map((col, i) => (
              <th
                key={i}
                style={{ ...HEADER_CELL, cursor: "pointer", userSelect: "none", position: "relative" }}
                onClick={() => handleSort(i)}
              >
                {col}
                {sortCol === i ? (sortDir === "asc" ? " ▲" : " ▼") : null}
                <div
                  onMouseDown={(e) => startResize(i, e)}
                  style={{ position: "absolute", right: 0, top: 0, bottom: 0, width: "5px", cursor: "col-resize", zIndex: 2 }}
                />
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {displayedRows.map((row, ri) => {
            const id = rowId(row as unknown[]);
            const checked = selectedIds.has(id);
            return (
              <tr key={ri} style={{ background: checked ? COLOR.accentGlow : ri % 2 === 0 ? COLOR.white : COLOR.gray50 }}>
                <td style={{ ...CELL, padding: "2px 6px" }}>
                  <input
                    type="checkbox"
                    checked={checked}
                    onChange={() => {}}
                    onClick={(e) => handleCheckboxClick(id, e)}
                    style={{ cursor: "pointer" }}
                  />
                </td>
                <td style={{ ...CELL, padding: "2px 4px", overflow: "visible", whiteSpace: "nowrap" }}>
                  <button title="Open upstream workflow as a new canvas tab" onClick={() => onOpenWorkflow(id)}
                    style={{ padding: "2px 6px", border: `1px solid ${COLOR.accent}`, borderRadius: "3px", background: COLOR.accentGlow, color: COLOR.accentText, cursor: "pointer", fontSize: `${FONT.tinyUI}px`, fontWeight: 600 }}>
                    ↗
                  </button>
                  <button title="Add upstream workflow as a group node to current canvas" onClick={() => onAddAsGroup(id)}
                    style={{ marginLeft: "3px", padding: "2px 6px", border: `1px solid ${COLOR.accent}`, borderRadius: "3px", background: COLOR.accentGlow, color: COLOR.accentText, cursor: "pointer", fontSize: `${FONT.tinyUI}px`, fontWeight: 600 }}>
                    ⊕
                  </button>
                </td>
                {(row as unknown[]).map((cell, ci) => (
                  <td key={ci} style={{ ...CELL, maxWidth: "none" }} title={cell !== null && cell !== undefined ? String(cell) : undefined}>
                    {cell === null || cell === undefined ? "—" : String(cell)}
                  </td>
                ))}
              </tr>
            );
          })}
        </tbody>
      </table>
    </>
  );
}

export default function DatabasePanel({
  dbData,
  isVisible,
  onRefresh,
  onFilter,
  onToDataFrame,
  onOpenWorkflow,
  onAddAsGroup,
  onRecover,
  recoveringIds,
  onJobInfo,
  onDeleteNode,
  onRetry,
  onCollectReady,
  maxHeight = "400px",
}: DatabasePanelProps) {
  const [qualname, setQualname] = useState("");
  const [module, setModule] = useState("");
  const [user, setUser] = useState("");
  const [hasOutput, setHasOutput] = useState(false);
  const [isTerminal, setIsTerminal] = useState(false);
  const [outstanding, setOutstanding] = useState(false);
  const [masterHash, setMasterHash] = useState("");

  const [sortCol, setSortCol] = useState<keyof DbRow | null>(null);
  const [sortDir, setSortDir] = useState<"asc" | "desc">("asc");

  const [colWidths, setColWidths] = useState(DEFAULT_WIDTHS);

  // Refs keep current values for the isVisible effect without causing stale closures.
  const filtersRef = useRef({
    qualname, module, user, has_output: hasOutput, is_terminal: isTerminal,
    outstanding, master_hash: masterHash,
  });
  useEffect(() => {
    filtersRef.current = {
      qualname, module, user, has_output: hasOutput, is_terminal: isTerminal,
      outstanding, master_hash: masterHash,
    };
  }, [qualname, module, user, hasOutput, isTerminal, outstanding, masterHash]);

  const dfActiveRef = useRef(!!dbData.df_table);
  useEffect(() => { dfActiveRef.current = !!dbData.df_table; }, [dbData.df_table]);

  // On first activation: load all rows. On re-activation: re-apply last state.
  const initializedRef = useRef(false);
  useEffect(() => {
    if (!isVisible) return;
    if (!initializedRef.current) {
      initializedRef.current = true;
      onRefresh();
      return;
    }
    if (dfActiveRef.current) {
      onToDataFrame(filtersRef.current);
    } else {
      const f = filtersRef.current;
      const hasFilter =
        f.qualname || f.module || f.user || f.has_output || f.is_terminal || f.outstanding ||
        f.master_hash;
      if (hasFilter) onFilter(f);
      else onRefresh();
    }
  }, [isVisible]);

  const currentFilters = () => ({
    qualname, module, user, has_output: hasOutput, is_terminal: isTerminal,
    outstanding, master_hash: masterHash,
  });

  // The cells of one sweep: every executed instance of its template, each
  // stored as its own row with the sweep's hash as master.
  const showCells = (hash: string) => {
    setMasterHash(hash);
    onFilter({ ...currentFilters(), master_hash: hash });
  };
  const clearCells = () => {
    setMasterHash("");
    onFilter({ ...currentFilters(), master_hash: "" });
  };

  const handleFilter = () => {
    onFilter(currentFilters());
  };

  const handleToDataFrame = () => {
    onToDataFrame(currentFilters());
  };

  const handleClear = () => {
    setQualname("");
    setModule("");
    setUser("");
    setHasOutput(false);
    setIsTerminal(false);
    setOutstanding(false);
    setMasterHash("");
    onFilter({
      qualname: "", module: "", user: "", has_output: false, is_terminal: false,
      outstanding: false, master_hash: "",
    });
  };

  // Re-asking the same filter re-reads the queue: the row data the backend
  // sends carries the scheduler state, so "refresh queue" is one more fetch
  // rather than a separate command.
  const handleRefreshQueue = () => {
    onFilter(currentFilters());
  };


  const handleSort = (key: keyof DbRow) => {
    if (sortCol === key) setSortDir((d) => (d === "asc" ? "desc" : "asc"));
    else { setSortCol(key); setSortDir("asc"); }
  };

  const startResize = (colIndex: number, e: React.MouseEvent) => {
    e.preventDefault();
    const startX = e.clientX;
    const startW = colWidths[colIndex];

    const onMouseMove = (me: MouseEvent) => {
      const newW = Math.max(30, startW + me.clientX - startX);
      setColWidths((ws) => ws.map((w, i) => (i === colIndex ? newW : w)));
    };
    const onMouseUp = () => {
      document.removeEventListener("mousemove", onMouseMove);
      document.removeEventListener("mouseup", onMouseUp);
    };
    document.addEventListener("mousemove", onMouseMove);
    document.addEventListener("mouseup", onMouseUp);
  };

  const inputStyle: React.CSSProperties = {
    padding: "3px 6px",
    border: `1px solid ${BORDER.medium}`,
    borderRadius: "3px",
    fontSize: `${FONT.smallUI}px`,
    background: COLOR.white,
    color: TEXT.primary,
    minWidth: 0,
    flex: 1,
  };

  const btnStyle = (accent?: boolean): React.CSSProperties => ({
    padding: "3px 10px",
    border: `1px solid ${accent ? COLOR.accent : BORDER.medium}`,
    borderRadius: "3px",
    background: accent ? COLOR.accentGlow : COLOR.white,
    color: accent ? COLOR.accentText : TEXT.primary,
    cursor: "pointer",
    fontSize: `${FONT.smallUI}px`,
    fontWeight: accent ? 600 : 400,
    flexShrink: 0,
  });

  const rows: DbRow[] = dbData.rows ?? [];

  // Jobs that have finished and are only waiting to be written down.  The
  // count is the whole reason the header button exists: one press instead of
  // one Recover — and one canvas tab — per row.
  const readyCount = useMemo(
    () => rows.filter((row) => row.status && row.result_ready).length,
    [rows],
  );

  const sortedRows = useMemo(() => {
    if (!sortCol) return rows;
    return [...rows].sort((a, b) => {
      const av = a[sortCol] ?? "";
      const bv = b[sortCol] ?? "";
      if (av < bv) return sortDir === "asc" ? -1 : 1;
      if (av > bv) return sortDir === "asc" ? 1 : -1;
      return 0;
    });
  }, [rows, sortCol, sortDir]);

  return (
    <div
      style={{
        display: "flex",
        flexDirection: "column",
        border: `1px solid ${BORDER.light}`,
        borderRadius: "4px",
        overflow: "hidden",
        height: "100%",
        boxSizing: "border-box",
      }}
    >
      <style>{SPIN_CSS}</style>
      {/* Header */}
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          padding: "6px 10px",
          background: COLOR.gray100,
          borderBottom: `1px solid ${BORDER.light}`,
          flexShrink: 0,
        }}
      >
        <span
          style={{ fontWeight: 600, fontSize: `${FONT.baseUI}px`, color: TEXT.primary }}
        >
          Database
          {dbData.status === "ok" && (
            <span
              style={{
                marginLeft: "8px",
                fontWeight: 400,
                fontSize: `${FONT.smallUI}px`,
                color: TEXT.secondary,
              }}
            >
              {rows.length} row{rows.length !== 1 ? "s" : ""}
            </span>
          )}
        </span>
        <span style={{ display: "flex", gap: "6px", alignItems: "center" }}>
          {readyCount > 0 && (
            <button
              style={btnStyle(true)}
              onClick={onCollectReady}
              title={
                `Write the results of the ${readyCount} finished job(s) into the ` +
                `database. No canvas tabs, no runs — the jobs are done, this only ` +
                `collects them.`
              }
            >
              ⇩ Collect ready ({readyCount})
            </button>
          )}
          <button
            style={btnStyle()}
            onClick={onRefresh}
            title="Re-read the table from the database, including the queue state of any outstanding job"
          >
            ↻ Refresh
          </button>
        </span>
      </div>

      {/* Filter bar */}
      <div
        style={{
          display: "flex",
          gap: "6px",
          alignItems: "center",
          padding: "5px 8px",
          background: SURFACE.sidebar,
          borderBottom: `1px solid ${BORDER.light}`,
          flexShrink: 0,
          flexWrap: "wrap",
        }}
      >
        <input
          style={inputStyle}
          placeholder="qualname"
          value={qualname}
          onChange={(e) => setQualname(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && handleFilter()}
        />
        <input
          style={inputStyle}
          placeholder="module"
          value={module}
          onChange={(e) => setModule(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && handleFilter()}
        />
        <input
          style={{ ...inputStyle, maxWidth: "80px" }}
          placeholder="user"
          value={user}
          onChange={(e) => setUser(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && handleFilter()}
        />
        <label
          style={{
            display: "flex",
            alignItems: "center",
            gap: "4px",
            fontSize: `${FONT.smallUI}px`,
            color: TEXT.secondary,
            cursor: "pointer",
            flexShrink: 0,
          }}
        >
          <input
            type="checkbox"
            checked={hasOutput}
            onChange={(e) => setHasOutput(e.target.checked)}
          />
          has output
        </label>
        <label
          style={{
            display: "flex",
            alignItems: "center",
            gap: "4px",
            fontSize: `${FONT.smallUI}px`,
            color: TEXT.secondary,
            cursor: "pointer",
            flexShrink: 0,
          }}
        >
          <input
            type="checkbox"
            checked={isTerminal}
            onChange={(e) => setIsTerminal(e.target.checked)}
          />
          terminal
        </label>
        <label
          style={{
            display: "flex",
            alignItems: "center",
            gap: "4px",
            fontSize: `${FONT.smallUI}px`,
            color: TEXT.secondary,
            cursor: "pointer",
            flexShrink: 0,
          }}
          title="Only nodes sent to a queue whose result has not been collected"
        >
          <input
            type="checkbox"
            checked={outstanding}
            onChange={(e) => setOutstanding(e.target.checked)}
          />
          outstanding
        </label>
        {masterHash ? (
          <button
            style={btnStyle()}
            onClick={clearCells}
            title="Showing only the cells of one sweep — click to show every row again"
          >
            cells of {masterHash.slice(0, 8)} ✕
          </button>
        ) : null}
        {dbData.df_table ? (
          <button style={btnStyle()} onClick={handleFilter} title="Return to table view">
            ← Table
          </button>
        ) : (
          <>
            <button
              style={btnStyle(true)}
              onClick={handleFilter}
              title="Apply the search text and the filters above to the table"
            >
              Filter
            </button>
            <button
              style={btnStyle()}
              onClick={handleRefreshQueue}
              title="Ask the scheduler again for the state of the submitted jobs"
            >
              ↻ Queue
            </button>
            <button style={btnStyle()} onClick={handleToDataFrame} title="Export filtered rows as a pandas DataFrame shown here">
              → DF
            </button>
            <button
              style={btnStyle()}
              onClick={handleClear}
              title="Reset the search text and all filters, and show the whole table again"
            >
              Clear
            </button>
          </>
        )}
      </div>

      {/* Body */}
      <div
        style={{
          flex: 1,
          overflow: "auto",
          background: COLOR.white,
          minHeight: 0,
          paddingBottom: "1px",
        }}
      >
        {dbData.df_table ? (
          <DfTable
            columns={dbData.df_table.columns}
            rows={dbData.df_table.rows}
            onOpenWorkflow={onOpenWorkflow}
            onAddAsGroup={onAddAsGroup}
          />
        ) : dbData.status === "no_db" ? (
          <div
            style={{
              padding: "20px",
              color: TEXT.secondary,
              fontStyle: "italic",
              fontSize: `${FONT.baseUI}px`,
              textAlign: "center",
            }}
          >
            No database connected. Pass <code>db=</code> to PyironFlow.
          </div>
        ) : rows.length === 0 ? (
          <div
            style={{
              padding: "20px",
              color: TEXT.secondary,
              fontStyle: "italic",
              fontSize: `${FONT.baseUI}px`,
              textAlign: "center",
            }}
          >
            No rows found.
          </div>
        ) : (
          <table
            style={{
              width: "100%",
              borderCollapse: "collapse",
              tableLayout: "fixed",
              fontSize: `${FONT.baseUI}px`,
            }}
          >
            <colgroup>
              {colWidths.map((w, i) => (
                <col key={i} style={{ width: `${w}px` }} />
              ))}
            </colgroup>
            <thead>
              <tr>
                {COLUMNS.map((col, colIndex) => (
                  <th
                    key={col.label + colIndex}
                    style={{
                      ...HEADER_CELL,
                      cursor: col.sortable ? "pointer" : "default",
                      userSelect: "none",
                    }}
                    onClick={
                      col.sortable && col.key
                        ? () => handleSort(col.key!)
                        : undefined
                    }
                  >
                    {col.label}
                    {col.key && sortCol === col.key
                      ? sortDir === "asc"
                        ? " ▲"
                        : " ▼"
                      : null}
                    {colIndex < COLUMNS.length - 1 && (
                      <div
                        onMouseDown={(e) => startResize(colIndex, e)}
                        style={{
                          position: "absolute",
                          right: 0,
                          top: 0,
                          bottom: 0,
                          width: "5px",
                          cursor: "col-resize",
                          zIndex: 2,
                        }}
                      />
                    )}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {sortedRows.map((row) => (
                <tr
                  key={row.id}
                  style={{ background: row.id % 2 === 0 ? COLOR.white : COLOR.gray50 }}
                >
                  <td style={{ ...CELL, color: TEXT.secondary }}>{row.id}</td>
                  <td style={{ ...CELL, padding: "2px 4px" }}>
                    <button
                      title="Open upstream workflow as a new canvas tab"
                      onClick={() => onOpenWorkflow(row.id)}
                      style={{
                        padding: "2px 6px",
                        border: `1px solid ${COLOR.accent}`,
                        borderRadius: "3px",
                        background: COLOR.accentGlow,
                        color: COLOR.accentText,
                        cursor: "pointer",
                        fontSize: `${FONT.tinyUI}px`,
                        fontWeight: 600,
                      }}
                    >
                      ↗
                    </button>
                    <button
                      title="Add upstream workflow as a group node to current canvas"
                      onClick={() => onAddAsGroup(row.id)}
                      style={{
                        marginLeft: "3px",
                        padding: "2px 6px",
                        border: `1px solid ${COLOR.accent}`,
                        borderRadius: "3px",
                        background: COLOR.accentGlow,
                        color: COLOR.accentText,
                        cursor: "pointer",
                        fontSize: `${FONT.tinyUI}px`,
                        fontWeight: 600,
                      }}
                    >
                      ⊕
                    </button>
                    {row.status ? (
                      (() => {
                        const busy = !!recoveringIds?.has(row.id);
                        const tint = row.result_ready
                          ? COLOR.success
                          : COLOR.accent;
                        return (
                          <button
                            title={
                              busy
                                ? "Collecting the result — this can take a while"
                                : row.result_ready
                                  ? "Collect the finished job's result into a new canvas tab"
                                  : "Reopen the workflow as submitted; collects the result once the job has written one"
                            }
                            disabled={busy}
                            onClick={() => onRecover(row.id)}
                            style={{
                              marginLeft: "3px",
                              padding: "2px 6px",
                              border: `1px solid ${tint}`,
                              borderRadius: "3px",
                              background: row.result_ready
                                ? COLOR.white
                                : COLOR.accentGlow,
                              color: row.result_ready
                                ? COLOR.success
                                : COLOR.accentText,
                              cursor: busy ? "progress" : "pointer",
                              fontSize: `${FONT.tinyUI}px`,
                              fontWeight: 600,
                            }}
                          >
                            {busy ? <RecoveringMark color={tint} /> : "⇩"}
                          </button>
                        );
                      })()
                    ) : null}
                    {row.queue_id != null ? (
                      <button
                        title="What happened to this queue job: scheduler state, resources, working directory and the tail of what it wrote"
                        onClick={() => onJobInfo(row.id)}
                        style={{
                          marginLeft: "3px",
                          padding: "2px 6px",
                          border: `1px solid ${BORDER.medium}`,
                          borderRadius: "3px",
                          background: COLOR.white,
                          color: TEXT.primary,
                          cursor: "pointer",
                          fontSize: `${FONT.tinyUI}px`,
                          fontWeight: 600,
                        }}
                      >
                        🔍
                      </button>
                    ) : null}
                    {row.n_cells > 0 ? (
                      <button
                        title={
                          `This sweep ran its template ${row.n_cells} time(s); each ` +
                          `cell is stored as its own row. Show only those rows.`
                        }
                        onClick={() => showCells(row.hash_full)}
                        style={{
                          marginLeft: "3px",
                          padding: "2px 6px",
                          border: `1px solid ${BORDER.medium}`,
                          borderRadius: "3px",
                          background: COLOR.white,
                          color: TEXT.primary,
                          cursor: "pointer",
                          fontSize: `${FONT.tinyUI}px`,
                          fontWeight: 600,
                        }}
                      >
                        Cells ({row.n_cells})
                      </button>
                    ) : null}
                    {jobDied(row) ? (
                      <button
                        title={
                          `Job ${row.queue_id} ended as ${row.final_state} without a ` +
                          `result. This archives its files and frees the cache key; ` +
                          `nothing is submitted until you press Run.`
                        }
                        onClick={() => onRetry(row.id)}
                        style={{
                          marginLeft: "3px",
                          padding: "2px 6px",
                          border: `1px solid ${COLOR.error}`,
                          borderRadius: "3px",
                          background: COLOR.white,
                          color: COLOR.error,
                          cursor: "pointer",
                          fontSize: `${FONT.tinyUI}px`,
                          fontWeight: 600,
                        }}
                      >
                        ↻
                      </button>
                    ) : null}
                    <button
                      title={
                        "Delete this node from the database, with any dependency " +
                        "nothing else uses, its stored output, and its working " +
                        "directory and queue cache files. Shows what would go, and " +
                        "how much disk it frees; nothing is removed until you confirm."
                      }
                      onClick={() => onDeleteNode(row.id)}
                      style={{
                        marginLeft: "3px",
                        padding: "2px 6px",
                        border: `1px solid ${BORDER.medium}`,
                        borderRadius: "3px",
                        background: COLOR.white,
                        color: TEXT.secondary,
                        cursor: "pointer",
                        fontSize: `${FONT.tinyUI}px`,
                        fontWeight: 600,
                      }}
                    >
                      🗑
                    </button>
                  </td>
                  <td
                    style={{ ...CELL, color: COLOR.accentText, fontWeight: 500 }}
                    title={row.qualname}
                  >
                    {row.qualname || "—"}
                  </td>
                  <td style={CELL} title={row.module}>
                    {row.module || "—"}
                  </td>
                  <td style={{ ...CELL, color: TEXT.secondary }} title={row.version}>
                    {row.version || "—"}
                  </td>
                  <td style={CELL} title={row.user}>
                    {row.user || "—"}
                  </td>
                  <td
                    style={{ ...CELL, color: TEXT.secondary, fontSize: `${FONT.smallUI}px` }}
                    title={row.start_time}
                  >
                    {row.start_time ? row.start_time.replace("T", " ").slice(0, 19) : "—"}
                  </td>
                  <td style={{ ...CELL, color: TEXT.secondary }}>
                    {row.cpu_time > 0 ? row.cpu_time.toFixed(1) : "—"}
                  </td>
                  {/* Both come from the executor's row, so they are empty for a
                      node that ran in this process — there is no job to size. */}
                  <td
                    style={{ ...CELL, color: TEXT.secondary, textAlign: "right" }}
                    title={
                      row.cores == null
                        ? "No executor on this row, so no job was sized."
                        : `${row.cores} core(s) requested — cores × ` +
                          "threads_per_core, which is what the batch script asks for."
                    }
                  >
                    {row.cores ?? "—"}
                  </td>
                  <td
                    style={{ ...CELL, color: TEXT.secondary, textAlign: "right" }}
                    title={
                      row.gpus == null
                        ? "No executor on this row, so no job was sized."
                        : row.gpus === 0
                          ? "No GPUs configured."
                          : `${row.gpus} GPU(s) configured. Note that executorlib's ` +
                            "file scheduler drops gpus_per_core before submitting, " +
                            "so the queue was not actually asked for them."
                    }
                  >
                    {row.gpus ?? "—"}
                  </td>
                  <td style={{ ...CELL, textAlign: "center" }}>
                    {row.has_output ? (
                      <span style={{ color: COLOR.success }}>✓</span>
                    ) : (
                      <span style={{ color: TEXT.muted }}>—</span>
                    )}
                  </td>
                  <td style={{ ...CELL, color: TEXT.secondary, textAlign: "right" }}>
                    {formatFileSize(row.file_size)}
                  </td>
                  <td style={{ ...CELL, textAlign: "center" }}>
                    {row.is_terminal ? (
                      <span style={{ color: COLOR.accentText }}>✓</span>
                    ) : (
                      <span style={{ color: TEXT.muted }}>—</span>
                    )}
                  </td>
                  <td
                    style={{ ...CELL, color: TEXT.secondary, fontSize: `${FONT.smallUI}px`, fontFamily: "monospace" }}
                    title={row.executor || undefined}
                  >
                    {row.executor ? row.executor.slice(0, 8) + "..." : "—"}
                  </td>
                  <td
                    style={{
                      ...CELL,
                      fontSize: `${FONT.smallUI}px`,
                      color: row.result_ready
                        ? COLOR.success
                        : row.status
                          ? COLOR.accentText
                          : TEXT.muted,
                      fontWeight: row.status ? 600 : 400,
                    }}
                    title={statusText(row) || "collected"}
                  >
                    {statusText(row) || "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
