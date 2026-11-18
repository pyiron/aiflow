"""``aiflow.core.stdlib.files``: reading and writing text and JSON files."""

from aiflow.core import Workflow
from aiflow.core.stdlib import files as f


def test_text_round_trips_through_a_file(tmp_path):
    path = str(tmp_path / "note.txt")
    assert f.WriteText(text="Grüße\n", path=path).run() == path
    assert f.ReadText(path=path).run() == "Grüße\n"


def test_json_round_trips_through_a_file(tmp_path):
    data = {"element": "Al", "a": [4.05, 4.06], "relaxed": True, "note": None}
    path = str(tmp_path / "data.json")
    assert f.WriteJSON(data=data, path=path).run() == path
    assert f.ReadJSON(path=path).run() == data


def test_a_write_feeds_its_path_to_a_read(tmp_path):
    wf = Workflow("files")
    wf.write = f.WriteJSON(data=[1, 2, 3], path=str(tmp_path / "x.json"))
    wf.read = f.ReadJSON(path=wf.write)
    wf.run()
    assert wf.read.outputs.data.value == [1, 2, 3]
