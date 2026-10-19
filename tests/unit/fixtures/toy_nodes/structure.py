from aiflow.core import as_function_node


@as_function_node
def Bulk(
    name: str = "Al",
    crystalstructure: str = "fcc",
    a: float = 4.05,
    cubic: bool = False,
):
    """A bulk crystal, described by a plain dict."""
    structure = {
        "name": name,
        "crystalstructure": crystalstructure,
        "a": a,
        "cubic": cubic,
    }
    return structure
