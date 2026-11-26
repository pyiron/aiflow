# PostgreSQL Tables

## Overview

`PostgreSQLInstanceDatabase` records stored node results in a PostgreSQL
table.  Each instance uses the table named by `table_name`, so several
instances can share one server for different purposes (e.g. production,
testing, development):

- **Separate tables**: each database instance uses its own PostgreSQL table.
- **Separate storage**: each instance keeps its HDF5 files in a directory of its own, named after the table by default.
- **Isolated cleanup**: you can drop or clean up one instance without affecting the others.

It needs the `database` extra (`pip install "aiflow[database]"`) and a
PostgreSQL server.

## Constructor

```{.python notest}
class PostgreSQLInstanceDatabase:
    def __init__(
        self,
        connection_string: str,
        table_name: str = "nodes",
        storage_path: str | None = None,
        echo: bool = False,
        inactivity_timeout: float = 600,
    ) -> None: ...
```

**Parameters:**
- `connection_string`: PostgreSQL connection string (e.g., `"postgresql://user:password@localhost:5432/db"`)
- `table_name`: Name of the table to use (default: `"nodes"`)
  - Different instances with different names use completely separate tables
- `storage_path`: Path for HDF5 file storage
  - If `None`: Uses `<data>/<table_name>`
  - A relative path is taken relative to `<data>`, an absolute one as it is
- `echo`: Enable SQLAlchemy echo mode (SQL logging)
- `inactivity_timeout`: Seconds without a database call after which the
  idle connections are released; `0` disables it

`<data>` is the `data` entry of the section `core` in
`~/.pyiron_aiflow_config.json` when the database is created
(`~/pyiron_core_data/.storage` by default).  The directory is created when the
first result is written into it.

There is one instance per `(connection_string, table_name)` pair: constructing
it again with the same two arguments returns the existing instance, and its
other arguments are ignored.

### `cleanup_storage()`
```{.python notest}
def cleanup_storage(self) -> None: ...
```
Removes all `.hdf5` files from the storage directory associated with this database instance.

- Does **not** delete the directory itself, only the files
- Does **not** drop the SQL table
- Useful for cleaning up test data between test runs

### `drop()`
Drops the SQL table.

## Usage Examples

### Production vs Testing

```{.python notest}
from aiflow.database import PostgreSQLInstanceDatabase

connection_string = "postgresql://user:password@localhost:5432/mydb"

# Production database
prod_db = PostgreSQLInstanceDatabase(
    connection_string=connection_string,
    table_name="nodes",  # Production data
)
prod_db.init()

# Test database (completely isolated!)
test_db = PostgreSQLInstanceDatabase(
    connection_string=connection_string,
    table_name="nodes_test",  # Test data, separate table
)
test_db.init()

# Run tests with test_db...

# Clean up test database without affecting production
test_db.drop()  # Drop the "nodes_test" table
test_db.cleanup_storage()  # Remove all test HDF5 files
```

### Unit Test Fixture

```python
import pytest

from aiflow.database import PostgreSQLInstanceDatabase


@pytest.fixture
def test_db():
    """Create a fresh test database for each test."""
    db = PostgreSQLInstanceDatabase(
        connection_string="postgresql://test:test@localhost:5432/test",
        table_name="nodes_fixture",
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

```{.python notest}
# Use an absolute path for storage
custom_db = PostgreSQLInstanceDatabase(
    connection_string="postgresql://user:password@localhost:5432/mydb",
    table_name="custom_nodes",
    storage_path="/tmp/my_custom_storage",
)

# Storage will be: /tmp/my_custom_storage
print(f"Storage: {custom_db.storage_path}")
```

### Multiple Environments

```{.python continuation}
# Development, Staging, Production - all separate
conn = "postgresql://user:password@localhost:5432/mydb"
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

A `PostgreSQLInstanceDatabase` is a result store
(`aiflow.core.CheckpointStore`).  Pass it to a workflow as its store; nodes with
`store=True` are recorded in its table, and their HDF5 files go to its
`storage_path`:

```{.python continuation}
from aiflow.core import Workflow

db = PostgreSQLInstanceDatabase(
    connection_string="postgresql://user:password@localhost:5432/mydb",
    table_name="my_table",
)
print(db.storage_path)  # e.g., ~/pyiron_core_data/.storage/my_table

wf = Workflow("my_workflow", store=db)  # or wf.run(store=db)
```

## See Also

- `aiflow.core.ResultStore` and `aiflow.core.CheckpointStore` for the store interface it implements
- [Hash-based storage](../execution/executors.md#hash-based-storage) for which store a run uses
