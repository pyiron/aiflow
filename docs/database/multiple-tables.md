# Multiple Table Names Feature for PostgreSQLInstanceDatabase

## Overview

The `PostgreSQLInstanceDatabase` class has been enhanced to support multiple table names, allowing you to create separate, isolated database instances for different purposes (e.g., production, testing, development).

## Key Features

### 1. Separate Tables
Each database instance uses its own PostgreSQL table, preventing data cross-contamination.

### 2. Separate Storage
Each instance automatically uses a dedicated directory for HDF5 files, based on the table name.

### 3. Isolated Cleanup
You can drop or clean up individual instances without affecting others.

## API Changes

### Constructor
```python
PostgreSQLInstanceDatabase(
    connection_string: str,
    table_name: str = "nodes",      # NEW: Name of the PostgreSQL table
    storage_path: str | None = None,  # NEW: Custom HDF5 storage path
    echo: bool = False
)
```

**Parameters:**
- `connection_string`: PostgreSQL connection string (e.g., `"postgresql://user:password@localhost:5432/db"`)
- `table_name`: Name of the table to use (default: `"nodes"`)
  - Different instances with different names use completely separate tables
- `storage_path`: Path for HDF5 file storage
  - If `None`: Uses `<base_storage>/<table_name>`
  - If specified: Uses the custom path
- `echo`: Enable SQLAlchemy echo mode (SQL logging)

### New Method: `cleanup_storage()`
```python
def cleanup_storage(self) -> None
```
Removes all `.hdf5` files from the storage directory associated with this database instance.

- Does **not** delete the directory itself, only the files
- Does **not** drop the SQL table
- Useful for cleaning up test data between test runs

### Modified Methods
All existing CRUD methods (`create()`, `read()`, `update()`, `delete()`) automatically operate on the correct table based on the `table_name` parameter.

## Usage Examples

### Production vs Testing

```python
from aiflow.database.instance_database.PostgreSQLInstanceDatabase import PostgreSQLInstanceDatabase

connection_string = "postgresql://user:password@localhost:5432/mydb"

# Production database
prod_db = PostgreSQLInstanceDatabase(
    connection_string=connection_string,
    table_name="nodes"  # Production data
)
prod_db.init()

# Test database (completely isolated!)
test_db = PostgreSQLInstanceDatabase(
    connection_string=connection_string,
    table_name="nodes_test"  # Test data, separate table
)
test_db.init()

# Run tests with test_db...

# Clean up test database without affecting production
test_db.drop()           # Drop the "nodes_test" table
test_db.cleanup_storage()  # Remove all test HDF5 files
```

### Unit Test Fixture

```python
import pytest
from aiflow.database.instance_database.PostgreSQLInstanceDatabase import PostgreSQLInstanceDatabase

@pytest.fixture
def test_db():
    """Create a fresh test database for each test."""
    db = PostgreSQLInstanceDatabase(
        connection_string="postgresql://test:test@localhost:5432/test",
        table_name="nodes_fixture"
    )
    db.init()
    yield db
    
    # Cleanup after test
    db.drop()
    db.cleanup_storage()

def test_something(test_db):
    # Use test_db for testing
    pass
```

### Custom Storage Path

```python
# Use an absolute path for storage
custom_db = PostgreSQLInstanceDatabase(
    connection_string="postgresql://...",
    table_name="custom_nodes",
    storage_path="/tmp/my_custom_storage"
)

# Storage will be: /tmp/my_custom_storage
print(f"Storage: {custom_db.storage_path}")
```

### Multiple Environments

```python
# Development, Staging, Production - all separate
dev_db = PostgreSQLInstanceDatabase(conn, table_name="nodes_dev")
staging_db = PostgreSQLInstanceDatabase(conn, table_name="nodes_staging")
prod_db = PostgreSQLInstanceDatabase(conn, table_name="nodes")

# Each uses its own table:
# - "nodes_dev"
# - "nodes_staging"
# - "nodes"
```

## Storage Directory Structure

When `storage_path=None` (default):

```
~/pyiron_core_data/.storage/
├── nodes/               # Default table storage
│   ├── abc123.hdf5
│   └── def456.hdf5
├── nodes_test/          # Test table storage
│   └── xyz789.hdf5
└── custom_nodes/        # Custom table storage
    └── aaa111.hdf5
```

## Workflow Integration

The `storage_path` attribute is automatically set on each database instance:

```python
db = PostgreSQLInstanceDatabase(
    connection_string="postgresql://...",
    table_name="my_table"
)

# Access the storage path
storage_dir = db.storage_path  # e.g., ~/pyiron_core_data/.storage/my_table

# Use it with workflows
from aiflow.core import Workflow
wf = Workflow("my_workflow", db=db, storage_path=db.storage_path)
```

## Benefits

1. **Test Isolation**: Run unit tests without affecting production data
2. **Parallel Development**: Multiple developers can use separate tables
3. **Easy Cleanup**: Drop test tables and storage without touching production
4. **Flexible Storage**: Customize where HDF5 files are stored
5. **No Cross-Contamination**: Completely separate data for each environment

## Migration Guide

### Before (Single Table)
```python
db = PostgreSQLInstanceDatabase(connection_string)
db.init()  # Creates single "nodes" table
```

### After (Multiple Tables)
```python
# Production (default behavior preserved)
prod_db = PostgreSQLInstanceDatabase(connection_string)
prod_db.init()  # Still creates "nodes" table

# Testing (new capability)
test_db = PostgreSQLInstanceDatabase(
    connection_string,
    table_name="nodes_test"
)
test_db.init()  # Creates separate "nodes_test" table
```

**Backward Compatibility:** The default `table_name="nodes"` maintains compatibility with existing code.

## See Also

- [multiple_tables_example.py](multiple_tables_example.py) for more detailed examples
- `src/aiflow/database/instance_database/InstanceDatabase.py` for the base class documentation