"""The design a fresh launch of the app opens (agent_docs/files.md)."""

from raycrafter.core.model import DEFAULT_DESIGN_FILE, OpticalModel


def test_default_design_is_packaged_and_untitled():
    assert DEFAULT_DESIGN_FILE.is_file()
    model = OpticalModel(add_default_lens=False)
    model.start_default_design()
    assert model.state.elements
    assert model.project_path is None
    assert not model.has_unsaved_changes()
