# Database and Storage Path Implementation

## Overview

Implemented support for flexible database and storage path configuration in the Workflow system. This allows workflows to use database storage (with PostgreSQL), file-based storage, or both, with proper separation for production vs test environments.

## Key Changes

### 1. Graph Class (`pyiron_core/src/core/graph.py`)

#### Added `storage_path` parameter to `__init__`:
```python
def __init__(self, label="", force_module_reload=None, db=None, storage_path=None):
    ...
    # Database connection for hash-based node storage
    self._db = db
    
    # Storage path for HDF5 files (optional, independent from db)
    # Priority when resolving store path:
    # 1. Database's storage_path (if db has it)
    # 2. Graph's storage_path (if set)
    # 3. Global DATA_STORAGE (fallback)
    self._storage_path = storage_path
```

#### Updated `_handle_node_storage()` with priority order:
The method now checks for storage paths in this order:
1. Database's `storage_path` (if db has it and exists)
2. Graph's `storage_path` (if set)
3. Global `DATA_STORAGE` (fallback)

```python
if db is not None and hasattr(db, "storage_path"):
    store_path = db.storage_path
    log("info", f"  Store path (from db): {store_path}")
elif self._storage_path is not None:
    store_path = self._storage_path
    log("info", f"  Store path (from graph): {store_path}")
else:
    # Fallback to global DATA_STORAGE
    store_path = getattr(pyiron_database, "DATA_STORAGE", None)
    log("info", f"  Store path (global): {store_path}")
```

### 2. Workflow Class (`pyiron_core/src/core/workflow.py`)

#### Updated `__init__` to accept `db` and `storage_path`:
```python
def __init__(self, name: str, db=None, storage_path=None):
    super().__setattr__(
        "_graph", 
        Graph(label=name, db=db, storage_path=storage_path)
    )
    ...
```

#### Added properties for convenient access:
```python
@property
def db(self):
    """Get the database connection."""
    return self._graph._db

@db.setter
def db(self, value):
    """Set the database connection."""
    self._graph._db = value

@property
def storage_path(self):
    """Get the storage path for HDF5 files."""
    return self._graph._storage_path

@storage_path.setter
def storage_path(self, value):
    """Set the storage path for HDF5 files."""
    self._graph._storage_path = value
```

#### Updated `run()` method:
```python
def run(self, db=None, executor=None, ...):
    # Use instance database if not provided
    if db is None:
        db = self._graph._db
    ...
```

#### Updated `copy()` method:
```python
def copy(self) -> "Workflow":
    new_wf = Workflow(
        self.name,
        db=self._graph._db,
        storage_path=self._graph._storage_path
    )
    new_wf._graph = self._graph.copy()
    # Preserve _db and _storage_path on the copied graph
    new_wf._graph._db = self._graph._db
    new_wf._graph._storage_path = self._graph._storage_path
    ...
    return new_wf
```

## Usage Patterns

### Pattern 1: With Database Only
Use database for both metadata storage (PostgreSQL) and file storage (HDF5).

```python
import pyiron_database

# Initialize database with table-specific storage
db = pyiron_database.PostgreSQLInstanceDatabase(
    connection_str="postgresql://localhost/mydb",
    table_name="production_nodes",  # Separate table for production data
    storage_path="production"  # Files go to: ~/.pyiron_core_data/.storage/production/
)
db.init()

# Create workflow with database
wf = Workflow("production_workflow", db=db)

wf.Bulk = Bulk(name='Na', cubic=True)
wf.Linspace = Linspace(x_min=2, x_max=5, num_points=10)
wf.IterToDataFrame = IterToDataFrame(
    node=wf.Bulk,
    input_label='a',
    values=wf.Linspace.outputs.linspace,
    store=True
)

# Run - uses database.storage_path
wf._graph.pull_node("IterToDataFrame")
# Logs:
# [Storage] Store path (from db): production
```

### Pattern 2: With Storage Path Only
Use file-based storage without database.

```python
# Create workflow with storage path (no database)
wf = Workflow("test_workflow", storage_path="test")

wf.Bulk = Bulk(name='Na', cubic=True)
wf.Linspace = Linspace(x_min=2, x_max=5, num_points=10)
wf.IterToDataFrame = IterToDataFrame(
    node=wf.Bulk,
    input_label='a',
    values=wf.Linspace.outputs.linspace,
    store=True
)

# Run - uses workflow storage_path
wf._graph.pull_node("IterToDataFrame")
# Logs:
# [Storage] Store path (from graph): test
# Files go to: ~/.pyiron_core_data/.storage/test/
```

### Pattern 3: With Both (storage_path overrides db.storage_path)
```python
db = pyiron_database.PostgreSQLInstanceDatabase(
    connection_str="postgresql://localhost/mydb",
    table_name="production_nodes",
    storage_path="production"  # Default for this db
)

# Override with custom path
wf = Workflow("custom_workflow", db=db, storage_path="custom_override")

wf.IterToDataFrame = IterToDataFrame(..., store=True)

wf._graph.pull_node("IterToDataFrame")
# Logs:
# [Storage] Store path (from graph): custom_override
# Files go to: ~/.pyiron_core_data/.storage/custom_override/
# (NOT db.storage_path)
```

### Pattern 4: Neither (uses global fallback)
```python
# No configuration - uses global default
wf = Workflow("default_workflow")

wf.IterToDataFrame = IterToDataFrame(..., store=True)

wf._graph.pull_node("IterToDataFrame")
# Logs:
# [Storage] Store path (global): ~/.pyiron_core_data/.storage
```

### Pattern 5: Modify After Creation
```python
# Create workflow without configuration
wf = Workflow("flexible_workflow")

wf.IterToDataFrame = IterToDataFrame(..., store=True)

# Set storage path later
wf.storage_path = "late_config"

# Run
wf._graph.pull_node("IterToDataFrame")
# Files go to: ~/.pyiron_core_data/.storage/late_config/
```

### Pattern 6: Workflow Copy Preserves Settings
```python
# Original workflow with settings
wf1 = Workflow("original", db=db, storage_path="original")
wf1.copy()  # Returns new workflow with same db and storage_path

# The copy can be modified independently
wf2 = wf1.copy()
wf2.storage_path = "copy_unique"  # Doesn't affect wf1
```

## Storage Path Resolution Priority

When resolving the storage path for node storage:

1. **Database's `storage_path`** - If a database is provided and has a `storage_path` attribute
2. **Graph's `storage_path`** - If set on the workflow/graph
3. **Global `DATA_STORAGE`** - Fallback to the global directory (usually `~/.pyiron_core_data/.storage`)

This allows flexible configuration:
- Set once at workflow creation
- Override per execution
- Use different paths for different workflows
- Separate test and production environments

## Benefits

### 1. **Single Point of Entry**
Set all configuration when creating the workflow:
```python
wf = Workflow("my_workflow", db=db, storage_path="my_storage")
```

### 2. **Automatic Propagation**
All methods automatically use the configured settings:
- `wf.run()` - uses instance db and storage_path
- `wf._graph.pull_node()` - uses instance db and storage_path
- Copy operations preserve settings

### 3. **Production vs Test Separation**
Use different tables and storage paths for different environments:
```python
# Production
prod_db = PostgreSQLInstanceDatabase(..., table_name="prod_nodes", storage_path="production")
wf_prod = Workflow("prod", db=prod_db)

# Test
test_db = PostgreSQLInstanceDatabase(..., table_name="test_nodes", storage_path="test")
wf_test = Workflow("test", db=test_db)

# Clean test data without affecting production
test_db.drop()  # Only drops "test_nodes" table
# Test storage files are in "test/" directory, separate from "production/"
```

### 4. **Backward Compatible**
All parameters are optional:
```python
# Old code still works
wf = Workflow("my_workflow")  # Uses global storage
wf.run()  # No database
```

### 5. **Flexible Combinations**
Use database only, storage only, both, or neither:
```python
# Database only (for metadata) + db storage_path
db = PostgreSQLInstanceDatabase(..., storage_path="db_storage")
wf = Workflow("with_db", db=db)

# Storage only (for local files, no DB)
wf = Workflow("storage_only", storage_path="local_files")

# Both (storage_path overrides db)
wf = Workflow("both", db=db, storage_path="override")

# Neither (global fallback)
wf = Workflow("minimal")
```

## Migration Guide

If you have existing workflows:

### Old Code (Database not passed to workflow):
```python
from pyiron_nodes.atomistic.structure.build import Bulk
from core import Workflow

wf = Workflow("iter_demo_1")
wf.Bulk = Bulk(name='Na', cubic=True)
wf.IterToDataFrame = IterToDataFrame(node=wf.Bulk, store=True)

# Database passed to run() 
wf.run(db=db)
```

### New Code (Database passed to workflow):
```python
from pyiron_nodes.atomistic.structure.build import Bulk
from core import Workflow
import pyiron_database

# Initialize database with table and storage settings
db = pyiron_database.PostgreSQLInstanceDatabase(
    connection_str=connection_str,
    table_name="test",  # Separate table for unit tests
    storage_path="test"  # Separate storage directory
)
db.init()

# Pass db to workflow at creation
wf = Workflow("iter_demo_1", db=db)
wf.Bulk = Bulk(name='Na', cubic=True)
wf.IterToDataFrame = IterToDataFrame(node=wf.Bulk, store=True)

# Run - automatically uses wf.db
wf._graph.pull_node("IterToDataFrame")
# Or equivalently:
wf.run()
```

## Testing Recommendations

### Test Setups
Use separate tables and storage for tests:
```python
test_db = PostgreSQLInstanceDatabase(
    connection_str="postgresql://localhost/test_db",
    table_name="test_nodes",
    storage_path="test_data"
)
test_db.init()

wf_test = Workflow("test_workflow", db=test_db)
# ... test code ...

# Clean up after tests
test_db.drop()  # Only drops test_nodes table
# Storage files remain in test_data/ for inspection
```

### Production Setup
Use production-specific tables and storage:
```python
prod_db = PostgreSQLInstanceDatabase(
    connection_str="postgresql://localhost/prod_db",
    table_name="production_nodes",
    storage_path="production"
)
prod_db.init()

wf_prod = Workflow("production_workflow", db=prod_db)
# ... production code ...
```

## Summary

- ✅ `db` and `storage_path` can be set at workflow creation
- ✅ Storage path priority: db > graph > global
- ✅ Backward compatible with existing code
- ✅ Properties allow getting/setting after creation
- ✅ Workflow operations (run, pull, copy) preserve settings
- ✅ Perfect separation for test vs production environments