# import pytest
# import ipywidgets as widgets

# from pyironflow.gui import PyironFlow, PyironFlowWidget, Graph

# def _create_flow():
#     """Create a PyironFlow instance with default settings for testing."""
#     # Use a temporary workflow path and nodes path (not used in these tests)
#     return PyironFlow()

# def test_initial_tab_exists():
#     flow = _create_flow()
#     # Initially there should be one workflow tab and the '+' tab
#     assert len(flow.wf_widgets) == 1
#     assert len(flow.tab_widget.titles) == 2
#     assert flow.tab_widget.titles[-1] == "+"

# def test_delete_only_tab_creates_new_default():
#     flow = _create_flow()
#     # Delete the only existing workflow tab
#     flow.delete_tab(0)

#     # After deletion a new default workflow should have been created
#     assert len(flow.wf_widgets) == 1
#     assert len(flow.tab_widget.titles) == 2
#     # The default label is "Workflow" (as used in the constructor)
#     assert flow.tab_widget.titles[0] == "Workflow"
#     assert flow.tab_widget.titles[-1] == "+"

# def test_add_and_delete_tab():
#     flow = _create_flow()

#     # Simulate clicking the '+' tab to add a new workflow
#     plus_index = len(flow.tab_widget.titles) - 1
#     flow.tab_widget.selected_index = plus_index
#     flow.on_tab_change({"new": plus_index, "name": "selected_index"})

#     # Now there should be two workflow tabs plus the '+' tab
#     assert len(flow.wf_widgets) == 2
#     assert len(flow.tab_widget.titles) == 3
#     assert flow.tab_widget.titles[-1] == "+"

#     # Delete the first workflow tab (index 0)
#     flow.delete_tab(0)

#     # After deletion, one workflow tab should remain (the one that was added)
#     assert len(flow.wf_widgets) == 1
#     assert len(flow.tab_widget.titles) == 2
#     # The remaining workflow should have the label that was assigned during creation
#     # The label format is "Workflow_{index}" where index is the tab position
#     remaining_title = flow.tab_widget.titles[0]
#     assert remaining_title.startswith("Workflow_")
#     assert flow.tab_widget.titles[-1] == "+"
