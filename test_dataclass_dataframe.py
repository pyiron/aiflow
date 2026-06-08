#!/usr/bin/env python3
"""Test serialization of DataFrame containing OutputAtoms (dataclass)"""

import sys
sys.path.insert(0, 'pyiron_core/src')
sys.path.insert(0, 'pyiron_nodes/src')
sys.path.insert(0, 'pyiron_database/src')

import pandas as pd
import pickle
from pyiron_database.obj_reconstruction.util import serialize_obj, deserialize_obj
from pyiron_nodes.atomistic.structure._atoms import OutputAtoms
import numpy as np

def main():
    # Create an OutputAtoms instance
    atoms = OutputAtoms(
        symbols=['Al', 'Al', 'Ca', 'Ca'],
        positions=np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3]]),
        cell=np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
        pbc=[True, True, True]
    )

    print("✓ Created OutputAtoms")

    # Put it in a DataFrame
    df = pd.DataFrame({
        'structure': [atoms, atoms],
        'energy': [4.094372, -7.395605]
    })

    print("✓ Created DataFrame with OutputAtoms")
    print(df)

    # Try to serialize
    print("\n--- Serialization Step ---")
    try:
        serialized = serialize_obj(df)
        print("✓ serialize_obj() succeeded")
    except Exception as e:
        print(f"✗ serialize_obj() FAILED: {e}")
        import traceback
        traceback.print_exc()
        return 1

    # Try to pickle
    print("\n--- Pickling Step ---")
    try:
        pickled = pickle.dumps(serialized)
        print(f"✓ pickle.dumps() succeeded (size: {len(pickled)} bytes)")
    except Exception as e:
        print(f"✗ pickle.dumps() FAILED: {e}")
        import traceback
        traceback.print_exc()
        return 1

    # Try to unpickle
    print("\n--- Unpickling Step ---")
    try:
        unpickled = pickle.loads(pickled)
        print("✓ pickle.loads() succeeded")
    except Exception as e:
        print(f"✗ pickle.loads() FAILED: {e}")
        import traceback
        traceback.print_exc()
        return 1

    # Try to deserialize
    print("\n--- Deserialization Step ---")
    try:
        restored = deserialize_obj(unpickled)
        print("✓ deserialize_obj() succeeded")
    except Exception as e:
        print(f"✗ deserialize_obj() FAILED: {e}")
        import traceback
        traceback.print_exc()
        return 1

    print("\n--- Verification ---")
    print("Restored DataFrame:")
    print(restored)
    
    # Check if structure column is valid
    if 'structure' in restored.columns:
        print(f"\n✓ Structure column present")
        print(f"  Type: {type(restored['structure'].iloc[0])}")
        print(f"  First entry: {restored['structure'].iloc[0]}")
    
    print("\n✅ All tests passed!")
    return 0

if __name__ == '__main__':
    sys.exit(main())