# Copy Button and Code Regeneration Implementation

## Overview

This implementation adds a copy button to the Output widget in the GUI along with configurable options for regenerating source code. The features specifically target source code output from the `convert_to_code` command.

## Features Added

### 1. Copy Button
- **Location**: Header of the OutputPanel component (alongside the Clear button)
- **Functionality**: 
  - Copies raw Python source code to clipboard
  - Extracts text from HTML-formatted code (pygments-highlighted)
  - Shows "Copied!" feedback for 2 seconds after successful copy
  - Handles both plain text and MIME-encapsulated HTML output

### 2. Source Code Detection
- **Automatic Detection**: The system detects when output is source code by checking:
  - Single MIME part with `mime_type: "text/html"`
  - Presence of inline pygments formatting (e.g., `style="color:"`, `style="background:"`)
  - Presence of pygments-specific font styling (`font-family: 'JetBrains Mono'`)
- **Scope**: Only detects `convert_to_code` output, not `source` command output
- **Note**: Works with pygments `noclasses=True` formatter option (inline styles)

### 3. Configuration UI
- **Visibility**: Only shown when source code is detected
- **Location**: Header of the OutputPanel, between divider and Copy button
- **Controls**:
  - **group_style dropdown**: 
    - Options: `"decorator"` (default) or `"list"`
    - Controls how GroupNodes are rendered in the generated code
  - **inline_local_nodes checkbox**:
    - Default: checked
    - Controls whether local nodes (__main__, Jupyter, etc.) are inlined as source code or omitted
- **Behavior**: Options reset to defaults when new source code output appears

### 4. Code Regeneration
- **Backend Command**: `regenerate_code_with_options`
- **Payload**: JSON string with `groupStyle` and `inlineLocalNodes` parameters
- **Behavior**: 
  - Calls `graph_to_workflow_code()` with updated options
  - Returns new pygments-highlighted HTML to display
  - Logs the options used for debugging

## Technical Implementation

### Frontend Changes

#### `pyironflow/js/OutputPanel.tsx`

**New Helper Functions:**
```typescript
// Detects if output is pygments-highlighted source code
function isSourceCodeOutput(mimeParts: MimeOutput[]): boolean

// Extracts raw Python code from HTML-formatted output
function extractSourceCodeFromHtml(html: string): string
```

**New Props:**
```typescript
interface OutputPanelProps {
  // ... existing props ...
  onRegenerateCode?: (groupStyle: "list" | "decorator", inlineLocalNodes: boolean) => void;
}
```

**New State:**
- `copyFeedback`: String for showing "Copied!" or "Failed" status
- `groupStyle`: Current group style option ("decorator" | "list")
- `inlineLocalNodes`: Current inline local nodes option (boolean)

**New UI Elements:**
- Copy button in header
- Configuration controls (conditionally rendered for source code)

**Copy Logic:**
```typescript
const handleCopy = () => {
  let textToCopy = "";
  
  if (hasPlain) {
    textToCopy = outputData;
  } else if (isSourceCode && hasRich) {
    textToCopy = extractSourceCodeFromHtml(mimeParts[0].data);
  }
  
  if (textToCopy) {
    navigator.clipboard.writeText(textToCopy)
      .then(() => {
        setCopyFeedback("Copied!");
        setTimeout(() => setCopyFeedback(""), 2000);
      })
      .catch((err) => {
        setCopyFeedback("Failed");
        setTimeout(() => setCopyFeedback(""), 2000);
      });
  }
};
```

#### `pyironflow/js/App.tsx`

**New Handler:**
```typescript
const handleRegenerateCode = useCallback(
  (groupStyle: "list" | "decorator", inlineLocalNodes: boolean) => {
    sendCommand(
      "regenerate_code_with_options",
      JSON.stringify({ groupStyle, inlineLocalNodes })
    );
  },
  [sendCommand],
);
```

**Updated JSX:**
```typescript
<OutputPanel
  outputData={outputData}
  outputMime={outputMime}
  onClear={handleClearOutput}
  onRegenerateCode={handleRegenerateCode}  // New prop
  title="Output"
  maxHeight={`${panelHeight}px`}
/>
```

### Backend Changes

#### `pyironflow/src/pyironflow/flow_widget.py`

**New Command Handler:**
```python
def _cmd_regenerate_code_with_options(self, payload: str):
    """Regenerate code with custom group_style and inline_local_nodes options."""
    try:
        from core.graph_to_workflow import graph_to_workflow_code

        # Parse the options from payload
        options = json.loads(payload)
        group_style = options.get("groupStyle", "decorator")
        inline_local_nodes = options.get("inlineLocalNodes", True)

        self._add_log_entry(
            "info",
            f"Regenerating code with group_style={group_style}, "
            f"inline_local_nodes={inline_local_nodes}"
        )

        code = graph_to_workflow_code(
            self.graph,
            workflow_name=self.graph.label,
            group_style=group_style,
            inline_local_nodes=inline_local_nodes,
        )
        
        # Highlight and return to frontend
        highlighted = pygments.highlight(
            code,
            pygments.lexers.PythonLexer(),
            pygments.formatters.HtmlFormatter(
                style="friendly",
                noclasses=True,
                prestyles=(
                    "margin:0;padding:10px;font-size:12px;"
                    "font-family:'JetBrains Mono','Fira Code',monospace;"
                    "border-radius:6px;overflow-x:auto;"
                ),
            ),
        )
        
        self._set_mime_output(
            [
                {
                    "mime_type": "text/html",
                    "data": highlighted,
                    "metadata": {},
                }
            ]
        )
        self._hide_ipy_output()
        self._add_log_entry("info", "Code regenerated successfully.")
        
    except Exception as e:
        self._add_log_entry("error", f"regenerate_code_with_options: {e}")
        self._add_log_entry("error", traceback.format_exc()[:600])
```

**Command Registration:**
```python
elif command == "regenerate_code_with_options":
    self._cmd_regenerate_code_with_options(payload)
```

## Usage

### For Users

1. **Convert Workflow to Code**
   - Click the "Code" button in the toolbar (ControlButton with CodeIcon)
   - The generated Python code appears in the Output panel

2. **Copy Code**
   - Click the "Copy" button in the Output panel header
   - The raw Python source code is copied to your clipboard
   - Button shows "Copied!" feedback

3. **Regenerate with Different Options**
   - When source code is visible, configuration controls appear in the header
   - Change **group_style** dropdown to "decorator" or "list":
     - **decorator**: Uses `@group_node` decorator (default, cleaner)
     - **list**: Uses list assignment notation (e.g., `wf.prep = [wf.load, wf.clean]`)
   - Toggle **inline local** checkbox:
     - **checked**: Includes local node definitions as `@as_function_node` (default)
     - **unchecked**: Omits local node definitions (imports won't work)
   - The code automatically regenerates with the new options

### For Developers

#### Adding New Options

To add additional code generation options:

1. **Frontend (OutputPanel.tsx)**:
   - Add state variable for the new option
   - Add UI control in the conditionally rendered section
   - Include the option in `handleRegenerateCode` call

2. **Frontend (App.tsx)**:
   - Update `handleRegenerateCode` signature to include new parameter
   - Pass it in the `sendCommand` payload

3. **Backend (flow_widget.py)**:
   - Extract new option from payload in `_cmd_regenerate_code_with_options`
   - Pass to `graph_to_workflow_code()` call
   - Log the option for debugging

#### Extending Source Code Detection

To modify source code detection logic:

Edit `isSourceCodeOutput()` in `OutputPanel.tsx`:
```typescript
function isSourceCodeOutput(mimeParts: MimeOutput[]): boolean {
  // Add or modify detection criteria
  // Current: Single HTML part with pygments formatting
}
```

## Testing

### Backend Tests

```python
from core import Graph, Node
from core.graph_to_workflow import graph_to_workflow_code

# Create test graph
g = Graph('test')
n1 = Node(label='double')
n2 = Node(label='add_ten')
g.add_node(n1)
g.add_node(n2)

# Test different options
code1 = graph_to_workflow_code(g, workflow_name='test')
code2 = graph_to_workflow_code(g, workflow_name='test', group_style='list')
code3 = graph_to_workflow_code(g, workflow_name='test', inline_local_nodes=False)

assert 'import' in code1
assert len(code2) > 0
assert len(code3) > 0
```

### Frontend Tests

The frontend was built successfully:
```bash
cd pyironflow/js && npm run build
```

Build output: `src/pyironflow/static/widget.js` (1.8mb) ✓

## Dependencies

### Frontend
- React Hooks: `useState`, `useEffect`, `useCallback`
- Clipboard API: `navigator.clipboard.writeText()` (browser native)

### Backend
- `core.graph_to_workflow.graph_to_workflow_code`
- `pygments` for syntax highlighting
- `json` for payload parsing

## Browser Compatibility

- **Clipboard API**: Required for copy functionality
  - Supported in all modern browsers (Chrome 66+, Firefox 63+, Safari 13.1+)
  - Falls back gracefully with "Failed" feedback if not available

- **DOMParser**: Required for HTML-to-text extraction
  - Supported in all modern browsers
  - Native browser API

## Future Enhancements

Potential improvements:

1. **Option Persistence**: Save user preferences (group_style, inline_local_nodes) in browser localStorage
2. **Multiple Code Copies**: Support copying different formats (raw code, HTML, Markdown)
3. **Export Options**: Add buttons to download code as .py file
4. **Syntax Selection**: Support different code generators beyond `graph_to_workflow_code`
5. **Error Recovery**: Better handling when source extraction fails

## Related Files

- `pyironflow/js/OutputPanel.tsx` - Main component with copy button and configuration UI
- `pyironflow/js/App.tsx` - Passes regeneration callback
- `pyironflow/src/pyironflow/flow_widget.py` - Backend handler for code regeneration
- `pyiron_core/src/core/graph_to_workflow.py` - Core code generation function

## Example Output

### Default (decorator, inline_local_nodes=True)
```python
from ... import Workflow
from core.nodes.groups import group_node
from core import as_function_node

@as_function_node
def [...](...):
    ...

wf = Workflow("test")

wf.double = Double(...)
wf.add_ten = AddTen(...)
```

### List Style (group_style="list")
```python
from ... import Workflow

wf = Workflow("test")

wf.double = Double(...)
wf.add_ten = AddTen(...)
wf.prep = [wf.double, wf.add_ten]
wf.prep.inputs.a = wf.double.inputs.x
```

### No Inline (inline_local_nodes=False)
```python
from ... import Workflow
from ... import Double, AddTen

wf = Workflow("test")

wf.double = Double(...)
wf.add_ten = AddTen(...)
```

## Summary

This implementation provides a seamless user experience for:
- Copying generated Python code from the GUI
- Configuring code generation options on-the-fly
- Regenerating code with different formatting choices

All changes are backward compatible and don't affect existing functionality. The configuration UI only appears when relevant, keeping the interface clean.