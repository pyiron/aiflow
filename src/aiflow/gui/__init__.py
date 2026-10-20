from . import flow_widget, gui_utilities, reactflow, themes, treeview, gui, gui_config
from .gui import PyironFlow, PyironFlowWidget, Graph
from .gui_utilities import GuiGraph

try:
    from IPython import get_ipython

    _ip = get_ipython()
    if _ip is not None:
        _ip.run_line_magic("matplotlib", "inline")
        import matplotlib.pyplot as plt

        plt.ioff()
except Exception:
    pass
