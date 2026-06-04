# PyIron Workflow Creation Guide  

This document explains how to write a **pyiron** workflow for a given task using specified nodes. It is formatted for both human readers and LLMs, with clear sections and properly fenced code blocks.

---  

## 1. Task & Node Metadata  

- **Task**: `{task}`  
- **Node metadata**: `{node_meta_data}`  

*(Replace the placeholders with the actual task description and node parameters.)*  

---  

## 2. Basic Workflow Template  

Below is the minimal template you should follow when constructing a workflow.

```python
from core import Workflow

# Import all required nodes
from pyiron_nodes.atomistic.structure.build import Bulk
from pyiron_nodes.atomistic.structure.transform import CreateVacancy

# Create the workflow instance
wf = Workflow("myWorkflow")          # or Workflow(label="myWorkflow")

# Add nodes to the workflow
wf.bulk = Bulk(name="Al", cubic=True)
wf.vacancy = CreateVacancy(
    structure=wf.bulk.outputs.structure,
    index=0,
)
```

**Important:**  
- Do **not** create a `Project` object (e.g., `proj = Project("...")`).  
- Only import nodes that are explicitly listed in the metadata.  
- If you need extra functionality, define additional nodes as shown in the next section.

---  

## 3. Adding Custom Nodes  

When a required operation is missing, you can create a new node using the `@as_function_node` decorator.

```python
from core import as_function_node

@as_function_node
def my_missing_function(arg1: int, arg2: str) -> str:
    """
    Example custom node.

    Parameters
    ----------
    arg1 : int
        An integer argument.
    arg2 : str
        A string argument.

    Returns
    -------
    str
        Concatenated result of ``arg2`` and ``arg1``.
    """
    # Initialise the result variable (fallback value)
    result = ""

    # Main logic – assign to ``result`` only
    result = arg2 + str(arg1)

    # Single return statement at the end
    return result
```

### Rules for `@as_function_node`  

1. **Single return statement** – it must be the last line of the function.  
2. **Return a variable (or tuple of variables)**, never a literal, function call, or collection literal.  
3. **All arguments and the return type must have explicit type hints.**  
4. **Docstring** (NumPy style) is recommended but optional.  
5. **No early returns** – use conditional branches to assign to the result variable, then return it once.  
6. **Provide a sensible default** for the result variable so the function always returns a valid object.

---  

## 4. Checklist Before Submitting a Node  

| ✅ Requirement | How to Verify |
|----------------|---------------|
| Only one `return` statement | Scan the function – exactly one line starts with `return`. |
| Returned object is a variable (or tuple) | The `return` line is `return var` or `return var1, var2`. |
| No literals, calls, or collection literals in the return | The returned name must be defined earlier. |
| Variable defined before the return | The variable appears in an assignment statement prior to `return`. |
| Type hints for all arguments and return value | Each argument and the return annotation are explicit (`int`, `str`, `List[str]`, etc.). |
| Optional NumPy‑style docstring | Includes *Parameters* and *Returns* sections. |
| No early returns | All conditional logic only assigns to the result variable. |
| Fallback/default value | The result variable is initialised (e.g., `result = []`). |

---  

## 5. Goal – Output Only the Python Source Code  

When you generate the final workflow (or custom node), wrap **all** Python code in a single fenced block:

\`\`\`python  
# ... complete, runnable code ...  
\`\`\`

- No extra text, headings, or stray back‑ticks should appear **inside** the fenced block.  
- The block must be syntactically correct so that an extraction utility can retrieve it without modification.

---  

## 6. Example: Full Workflow with a Custom Node  

```python
from core import Workflow, as_function_node
from pyiron_nodes.atomistic.structure.build import Bulk
from pyiron_nodes.atomistic.structure.transform import CreateVacancy

# ----------------------------------------------------------------------
# Custom node (if needed)
# ----------------------------------------------------------------------
@as_function_node
def add_suffix(structure_name: str, suffix: str) -> str:
    """
    Append a suffix to a structure name.

    Parameters
    ----------
    structure_name : str
        Base name of the structure.
    suffix : str
        Suffix to append.

    Returns
    -------
    str
        New structure name with the suffix.
    """
    result = structure_name + "_" + suffix
    return result

# ----------------------------------------------------------------------
# Workflow definition
# ----------------------------------------------------------------------
wf = Workflow("myWorkflow")

# Node 1: Build bulk structure
wf.bulk = Bulk(name="Al", cubic=True)

# (Optional) Use the custom node to modify the name
wf.modified_name = add_suffix(
    structure_name=wf.bulk.outputs.structure_name,
    suffix="vac",
)

# Node 2: Create a vacancy using the (possibly) modified structure
wf.vacancy = CreateVacancy(
    structure=wf.bulk.outputs.structure,
    index=0,
)

# End of workflow
```

---  

*Follow the guidelines above to construct any pyiron workflow while ensuring the generated code is clean, deterministic, and ready for automated extraction.*