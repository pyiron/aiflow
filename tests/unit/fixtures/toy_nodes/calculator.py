from aiflow.core import as_function_node


@as_function_node
def StaticEnergy(structure: dict = None):
    """A made-up energy that depends on the lattice constant."""
    energy = -3.0 + 0.1 * (float(structure["a"]) - 4.05) ** 2
    return energy
