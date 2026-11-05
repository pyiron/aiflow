from . import flow_widget, gui, gui_config, gui_utilities, reactflow, treeview
from .gui import Graph, PyironFlow, PyironFlowWidget
from .gui_utilities import GuiGraph

try:
    from IPython.core.getipython import get_ipython

    _ip = get_ipython()
    if _ip is not None:
        _ip.run_line_magic("matplotlib", "inline")
        import matplotlib.pyplot as plt

        plt.ioff()
except Exception:
    pass
