"""Read and write text and JSON files.

Pure Python, like the rest of the stdlib.  A read node is cached by its path
like any node by its inputs, so a stored result does not notice the file
changing; leave ``store`` off on read nodes whose file changes.
"""

from aiflow.core import as_function_node


@as_function_node
def ReadText(path: str, encoding: str = "utf-8"):
    """The contents of the text file at ``path``."""
    from aiflow.core.paths import expand_user_path

    text = expand_user_path(path).read_text(encoding=encoding)
    return text


@as_function_node
def WriteText(text: str, path: str, encoding: str = "utf-8"):
    """Write ``text`` to the file at ``path``, replacing it; returns ``path``."""
    from aiflow.core.paths import expand_user_path

    expand_user_path(path).write_text(text, encoding=encoding)
    return path


@as_function_node
def ReadJSON(path: str):
    """The JSON document in the file at ``path``, as Python objects."""
    import json

    from aiflow.core.paths import expand_user_path

    data = json.loads(expand_user_path(path).read_text(encoding="utf-8"))
    return data


@as_function_node
def WriteJSON(data, path: str, indent: int = 2):
    """Write ``data`` as JSON to the file at ``path``, replacing it; returns ``path``."""
    import json

    from aiflow.core.paths import expand_user_path

    expand_user_path(path).write_text(json.dumps(data, indent=indent), encoding="utf-8")
    return path
