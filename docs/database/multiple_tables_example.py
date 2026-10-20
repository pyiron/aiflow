"""
Example: Using Multiple PostgreSQL Table Names

This example demonstrates how to use PostgreSQLInstanceDatabase with
different table names for separate use cases like production and testing.

The key features:
- Separate tables for different environments
- Separate HDF5 storage directories
- Ability to drop/cleanup without affecting other environments
"""

from aiflow.database.instance_database.PostgreSQLInstanceDatabase import PostgreSQLInstanceDatabase

def example_usage():
    """
    demonstrates creating multiple database instances with different table names.
    """
    
    # Connection string to your PostgreSQL database
    connection_string = "postgresql://user:password@localhost:5432/mydatabase"
    
    # Create production database instance
    # Uses default table name "nodes"
    prod_db = PostgreSQLInstanceDatabase(
        connection_string=connection_string,
        table_name="nodes",  # Production table
        storage_path=None,   # Will use base_storage / "nodes"
        echo=False
    )
    
    # Create test database instance
    # Uses different table name "nodes_test"
    test_db = PostgreSQLInstanceDatabase(
        connection_string=connection_string,
        table_name="nodes_test",  # Test table (separate from production!)
        storage_path=None,        # Will use base_storage / "nodes_test"
        echo=False
    )
    
    # Initialize both databases (creates tables)
    prod_db.init()
    test_db.init()
    
    # Now you can:
    # 1. Store data in test database without affecting production
    # 2. Run your unit tests
    # 3. Drop test database or cleanup test storage
    
    # Clean up test database completely
    test_db.drop()  # Drops the "nodes_test" table
    test_db.cleanup_storage()  # Removes all HDF5 files in test storage
    
    # Production database remains completely unaffected!


def unit_test_setup():
    """
    Example of setting up database fixtures for unit tests.
    """
    
    connection_string = "postgresql://test:test@localhost:5432/test_db"
    
    # Create a test database instance
    test_db = PostgreSQLInstanceDatabase(
        connection_string=connection_string,
        table_name="nodes_fixture",  # Unique table for tests
        echo=False
    )
    
    # Initialize the test database
    test_db.init()
    
    # Use test_db in your tests...
    
    # After tests, clean up
    try:
        test_db.drop()
        test_db.cleanup_storage()
    except Exception as e:
        print(f"Cleanup error: {e}")


def custom_storage_path_example():
    """
    Example of using a custom storage path.
    """
    
    connection_string = "postgresql://user:password@localhost:5432/mydatabase"
    
    # Use an explicit custom storage path
    custom_db = PostgreSQLInstanceDatabase(
        connection_string=connection_string,
        table_name="custom_nodes",
        storage_path="/tmp/my_custom_storage",  # Absolute path
        echo=False
    )
    
    # Initialize
    custom_db.init()
    
    # The storage_path will be: /tmp/my_custom_storage
    print(f"Storage path: {custom_db.storage_path}")


if __name__ == "__main__":
    print("See the examples above for usage patterns.")
    print("\nMain features:")
    print("- table_name: Creates separate tables (e.g., 'nodes', 'nodes_test')")
    print("- storage_path: Custom directory for HDF5 files")
    print("- cleanup_storage(): Remove all HDF5 files without dropping table")
    print("- drop(): Drop the SQL table")