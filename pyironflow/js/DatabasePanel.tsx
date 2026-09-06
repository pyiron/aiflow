import React, { useState, useMemo, useEffect, useRef } from "react";
import { DbData, DbRow } from "./types";
import { COLOR, BORDER, SURFACE, TEXT, FONT } from "./theme";

interface FilterArgs {
  qualname: string;
  module: string;
  user: string;
  has_output: boolean;
  is_terminal: boolean;
}

interface DatabasePanelProps {
  dbData: DbData;
  isVisible: boolean;
  onRefresh: () => void;
  onFilter: (filters: FilterArgs) => void;
  onToDataFrame: (filters: FilterArgs) => void;
  onOpenWorkflow: (id: number) => void;
  onAddAsGroup: (id: number) => void;
  maxHeight?: string;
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
  { label: "qualname",   key: "qualname",     sortable: true  },
  { label: "module",     key: "module",       sortable: true  },
  { label: "version",    key: "version",      sortable: true  },
  { label: "user",       key: "user",         sortable: true  },
  { label: "start_time", key: "start_time",   sortable: true  },
  { label: "cpu (s)",    key: "cpu_time",     sortable: true  },
  { label: "output",     key: "has_output",   sortable: true  },
  { label: "terminal",   key: "is_terminal",  sortable: true  },
  { label: "executor",   key: "executor",     sortable: true  },
  { label: "",           key: null,           sortable: false },
];

const DEFAULT_WIDTHS = [36, 110, 110, 60, 60, 100, 54, 42, 42, 90, 52];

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
            <button style={btnStyle} onClick={() => setShowOnlySelected(false)}>
              Show all
            </button>
          ) : (
            <button style={btnStyle} onClick={() => setShowOnlySelected(true)}>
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
  maxHeight = "400px",
}: DatabasePanelProps) {
  const [qualname, setQualname] = useState("");
  const [module, setModule] = useState("");
  const [user, setUser] = useState("");
  const [hasOutput, setHasOutput] = useState(false);
  const [isTerminal, setIsTerminal] = useState(false);

  const [sortCol, setSortCol] = useState<keyof DbRow | null>(null);
  const [sortDir, setSortDir] = useState<"asc" | "desc">("asc");

  const [colWidths, setColWidths] = useState(DEFAULT_WIDTHS);

  // Refs keep current values for the isVisible effect without causing stale closures.
  const filtersRef = useRef({ qualname, module, user, has_output: hasOutput, is_terminal: isTerminal });
  useEffect(() => {
    filtersRef.current = { qualname, module, user, has_output: hasOutput, is_terminal: isTerminal };
  }, [qualname, module, user, hasOutput, isTerminal]);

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
      const hasFilter = f.qualname || f.module || f.user || f.has_output || f.is_terminal;
      if (hasFilter) onFilter(f);
      else onRefresh();
    }
  }, [isVisible]);

  const currentFilters = () => ({
    qualname, module, user, has_output: hasOutput, is_terminal: isTerminal,
  });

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
    onFilter({ qualname: "", module: "", user: "", has_output: false, is_terminal: false });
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
        <button style={btnStyle()} onClick={onRefresh}>
          ↻ Refresh
        </button>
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
        {dbData.df_table ? (
          <button style={btnStyle()} onClick={handleFilter} title="Return to table view">
            ← Table
          </button>
        ) : (
          <>
            <button style={btnStyle(true)} onClick={handleFilter}>
              Filter
            </button>
            <button style={btnStyle()} onClick={handleToDataFrame} title="Export filtered rows as a pandas DataFrame shown here">
              → DF
            </button>
            <button style={btnStyle()} onClick={handleClear}>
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
                  <td style={{ ...CELL, textAlign: "center" }}>
                    {row.has_output ? (
                      <span style={{ color: COLOR.success }}>✓</span>
                    ) : (
                      <span style={{ color: TEXT.muted }}>—</span>
                    )}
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
