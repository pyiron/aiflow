"""``IterToDataFrame``: a sweep that collects its cells in a pandas DataFrame.

The benchmark's sweeps need a table, with one row per cell, a column per swept
label and per output, and an ``error`` column for the cells that failed.  The
sweep itself — parallel execution, per-cell storage, cluster recovery — is
:func:`aiflow.core.sweep.run_sweep`, the engine under ``Map``; this
module only arranges its results.
"""

from dataclasses import fields, is_dataclass
from typing import Any

import pandas as pd

from aiflow.core import Node, as_function_node
from aiflow.core.sweep import run_sweep

#: What the table records for a cell that failed (pandas reads it as missing);
#: ``run_sweep`` itself gives ``None``.
_NAN = float("nan")


def _is_sequence(value) -> bool:
    """Whether *value* is a tuple, list, numpy array or similar — not text."""
    return (
        not isinstance(value, (str, bytes, dict))
        and hasattr(value, "__len__")
        and hasattr(value, "__getitem__")
    )


def _sweep_labels(input_label: str) -> list[str]:
    """The swept port names in a comma-separated ``input_label``."""
    return [label.strip() for label in str(input_label).split(",") if label.strip()]


def _sweep_items(labels: list[str], value) -> list:
    """The per-label entries of one multi-label sweep value, in label order."""
    if isinstance(value, dict):
        return [value[label] for label in labels]
    return list(value)


def _expand_df_columns(data_dict: dict):
    """
    If any output column in *data_dict* contains ``pd.DataFrame`` values,
    replace that column with the individual columns of the inner DataFrame.

    Single-row inner DataFrames
        Each inner column is spread directly into the outer dict.  Returns a
        plain ``dict`` so the caller can still pass it to ``pd.DataFrame()``.

    Multi-row inner DataFrames
        Inner rows are concatenated; scalar column values are repeated for
        every inner row.  Returns a fully merged ``pd.DataFrame`` so the
        caller can return it immediately.

    The input-label column (the first column, a scalar) is left in place and
    is always the leftmost column in the result.
    """

    # Identify which columns hold DataFrame values (skip plain scalars/NaN).
    df_cols: dict[str, tuple] = {}
    for col, vals in data_dict.items():
        first_df = next((v for v in vals if isinstance(v, pd.DataFrame)), None)
        if first_df is not None:
            df_cols[col] = (vals, list(first_df.columns))

    if not df_cols:
        return data_dict  # nothing to expand — fast path

    scalar_cols = {col: vals for col, vals in data_dict.items() if col not in df_cols}
    n = len(next(iter(data_dict.values())))

    has_multi = any(
        isinstance(v, pd.DataFrame) and len(v) > 1
        for vals, _ in df_cols.values()
        for v in vals
    )

    if not has_multi:
        # ── single-row case: spread inner columns into the dict ──────────
        new_dict: dict[str, list] = dict(scalar_cols)
        for col, (vals, inner_cols) in df_cols.items():
            for icol in inner_cols:
                new_dict[icol] = []
            for v in vals:
                if isinstance(v, pd.DataFrame) and len(v) >= 1:
                    for icol in inner_cols:
                        new_dict[icol].append(v[icol].iloc[0])
                else:
                    for icol in inner_cols:
                        new_dict[icol].append(_NAN)
        return new_dict

    else:
        # ── multi-row case: concat inner frames, repeat scalar values ────
        frames = []
        for i in range(n):
            inner_parts = []
            for col, (vals, inner_cols) in df_cols.items():
                v = vals[i]
                if isinstance(v, pd.DataFrame):
                    inner_parts.append(v.reset_index(drop=True))
                else:
                    inner_parts.append(pd.DataFrame({c: [_NAN] for c in inner_cols}))

            n_inner = max((len(df) for df in inner_parts), default=1)

            parts = []
            if scalar_cols:
                parts.append(
                    pd.DataFrame(
                        {col: [vals[i]] * n_inner for col, vals in scalar_cols.items()}
                    )
                )
            parts.extend(p.reset_index(drop=True) for p in inner_parts)
            frames.append(pd.concat(parts, axis=1))

        return pd.concat(frames, ignore_index=True)


# --- Node iteration to DataFrame ---
@as_function_node
def IterToDataFrame(
    node: Node,
    input_label: str,
    values: list,
    debug: bool = False,
    executor: object = None,
    store: bool = False,
):
    """
    Iterate over ``values`` feeding each element into ``node`` under the name
    ``input_label`` and collect the results in a pandas DataFrame.

    New feature:
        – If the node returns a *dataclass* instance, each field of the
          dataclass becomes its own column in the DataFrame.
        – Several inputs can be swept together: give ``input_label`` as a
          comma-separated list (``"task_index,model,rep"``) and make every
          element of ``values`` a tuple with one entry per label, or a dict
          keyed by label (the keys must match).  Each label gets its own
          column.  For a full grid, wire a node that returns the cartesian
          product, or collect the tuples with ``utilities.ListOf``.
        – The swept ports belong to the sweep: they are set for every cell and
          restored afterwards, the canvas hides them on the template, and a
          value set on one in code is ignored with a warning.
        – ``store=True`` on the *template* stores every cell as its own row
          (linked to this sweep, restored on re-run).  On a cluster executor
          the cells are check-pointed regardless and can be collected after a
          crash; with ``non_modal`` the sweep submits them and returns.

    Parameters
    ----------
    node : Node
        The node that will be executed for each value.
    input_label : str
        Name of the input attribute on ``node`` that receives each element of
        ``values`` — or several names, comma-separated, to sweep them jointly.
    values : list
        Iterable of input values (a numpy array works too); tuples of matching length when
        ``input_label`` names several ports.
    debug : bool, optional
        Print debugging information.
    executor : concurrent.futures.Executor, optional
        If supplied, the iteration runs in parallel using the executor.
    store : bool, optional
        Used by decorator to implement hash storage (if set to True)

    Returns
    -------
    pd.DataFrame
        DataFrame where each column corresponds to an input or an output
        field.  When the node returns a dataclass, each field of the
        dataclass is a separate column.
    """

    # ------------------------------------------------------------------
    # 1️⃣ Run the node over all values
    # ------------------------------------------------------------------
    out_lst, inp_lst, err_lst = run_sweep(
        node,
        input_label,
        values,
        copy_results=True,
        collect_errors=True,
        debug=debug,
        executor=executor,
    )
    out_lst = [_NAN if err is not None else out for out, err in zip(out_lst, err_lst)]

    # ------------------------------------------------------------------
    # 2️⃣ Prepare a dict that will be fed to pd.DataFrame
    # ------------------------------------------------------------------
    data_dict: dict[str, list[Any]] = {}

    # ------------------------------------------------------------------
    # 2.1 Input column(s) – one per swept label, avoiding name clashes
    #     with node outputs
    # ------------------------------------------------------------------
    output_labels = [label for label in node.outputs.keys() if label != "self"]
    labels = _sweep_labels(input_label)
    for idx, label in enumerate(labels):
        column = f"input_{label}" if label in output_labels else label
        data_dict[column] = (
            inp_lst
            if len(labels) == 1
            else [_sweep_items(labels, value)[idx] for value in inp_lst]
        )

    # ------------------------------------------------------------------
    # 3️⃣ Analyse the first output to decide how to unpack the rest
    # ------------------------------------------------------------------
    first_out = next(
        (o for o, e in zip(out_lst, err_lst) if e is None),
        None,
    )

    # Helper: is the result a dataclass instance?
    def _is_dataclass_instance(obj: Any) -> bool:
        return is_dataclass(obj) and not isinstance(obj, type)

    # ------------------------------------------------------------------
    # 3.1 Tuple / list / array output (multiple scalar outputs)
    # ------------------------------------------------------------------
    multi_output = _is_sequence(first_out) and len(first_out) == len(output_labels)
    # print("multioutput: ", multi_output, len(output_labels), output_labels, _is_dataclass_instance(first_out))

    # ------------------------------------------------------------------
    # 3.2 Dataclass output – each field becomes a column
    # ------------------------------------------------------------------
    if _is_dataclass_instance(first_out):
        # Extract field names once – they will be the column names
        dc_fields = [f.name for f in fields(first_out)]

        # Initialise a list for each field
        for f_name in dc_fields:
            data_dict[f_name] = []

        # Fill the column lists
        for out in out_lst:
            # Defensive: if a particular iteration returned something else,
            # fall back to NaN for all fields.
            if _is_dataclass_instance(out):
                for f_name in dc_fields:
                    data_dict[f_name].append(getattr(out, f_name))
            else:
                for f_name in dc_fields:
                    data_dict[f_name].append(_NAN)

    # ------------------------------------------------------------------
    # 3.3 Regular scalar / single‑value output
    # ------------------------------------------------------------------
    elif multi_output:
        # Node returns a sequence that matches the declared output labels
        for idx, label in enumerate(output_labels):
            data_dict[label] = [
                out[idx] if e is None else _NAN for out, e in zip(out_lst, err_lst)
            ]

    else:
        # Node returns a single scalar (or a single object) per iteration
        if len(output_labels) == 1:
            # Simple case – one declared output
            data_dict[output_labels[0]] = out_lst
        else:
            # Ambiguous case – more declared outputs than we can unpack.
            # We store the whole object under each label (the original
            # behaviour) – this mirrors the previous implementation.
            for label in output_labels:
                data_dict[label] = out_lst

    # ------------------------------------------------------------------
    # 3.4 Error column — only added when at least one row errored
    # ------------------------------------------------------------------
    if any(e is not None for e in err_lst):
        data_dict["error"] = [e if e is not None else "" for e in err_lst]

    # ------------------------------------------------------------------
    # 3.5 Expand any output column whose values are DataFrames
    # ------------------------------------------------------------------
    expanded = _expand_df_columns(data_dict)
    if isinstance(expanded, pd.DataFrame):
        return expanded  # multi-row expansion already produced a DataFrame
    data_dict = expanded

    # ------------------------------------------------------------------
    # 4️⃣ Build the DataFrame (fallback to raw dict on error)
    # ------------------------------------------------------------------
    try:
        df = pd.DataFrame(data_dict)
    except Exception as e:
        print(f"Error creating DataFrame: {e}")
        df = pd.DataFrame.from_dict(data_dict, orient="columns")

    return df
