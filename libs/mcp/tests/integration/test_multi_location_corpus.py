"""RED contract for composing one MCP corpus from ordered TF locations.

This is the consumer-side half of alexsosn/ugarit-context-parsing#28.
Core cfabric.Fabric already supports ordered multiple locations; these tests
require CorpusManager to preserve that capability without breaking scalar paths.
"""

from pathlib import Path

import pytest

from cfabric_mcp.corpus_manager import CorpusManager


def _feature_only_module(tmp_path: Path) -> Path:
    module = tmp_path / "module"
    module.mkdir()
    (module / "module_label.tf").write_text(
        "@node\n"
        "@valueType=str\n"
        "@description=feature-only composition contract\n"
        "\n"
        "one\n"
        "two\n"
        "three\n"
        "four\n"
        "five\n",
        encoding="utf-8",
    )
    return module


def test_scalar_str_and_path_remain_backward_compatible(mini_corpus_path):
    manager = CorpusManager()

    string_info = manager.load(mini_corpus_path, name="string-path")
    assert string_info.name == "string-path"
    assert manager.get_api("string-path").F.otype.maxSlot == 5

    path_info = manager.load(Path(mini_corpus_path), name="path-object")
    assert path_info.name == "path-object"
    assert manager.get_api("path-object").F.otype.maxSlot == 5


def test_ordered_list_composes_feature_only_second_location(mini_corpus_path, tmp_path):
    module = _feature_only_module(tmp_path)
    manager = CorpusManager()

    info = manager.load([mini_corpus_path, module], name="composed")
    fabric, api = manager.get("composed")

    assert tuple(Path(path).resolve() for path in fabric.locations) == (
        Path(mini_corpus_path).resolve(),
        module.resolve(),
    )
    assert api.F.otype.maxSlot == 5
    assert api.F.otype.maxNode == 8
    assert "module_label" in info.node_features
    assert api.Fs("module_label", warn=False).v(1) == "one"
    assert api.Fs("module_label", warn=False).v(5) == "five"


def test_ordered_tuple_preserves_default_name_from_base_location(mini_corpus_path, tmp_path):
    module = _feature_only_module(tmp_path)
    manager = CorpusManager()

    info = manager.load((Path(mini_corpus_path), module))

    assert info.name == Path(mini_corpus_path).resolve().name
    assert manager.current == info.name
    assert manager.get_api(info.name).Fs("module_label", warn=False).v(3) == "three"


def test_empty_location_iterable_fails_explicitly():
    manager = CorpusManager()

    with pytest.raises(ValueError, match="at least one"):
        manager.load([])


def test_missing_member_location_fails_before_fabric(mini_corpus_path, tmp_path):
    manager = CorpusManager()
    missing = tmp_path / "missing-module"

    with pytest.raises(FileNotFoundError, match="Corpus path not found"):
        manager.load([mini_corpus_path, missing])


def test_non_directory_member_location_fails_before_fabric(mini_corpus_path, tmp_path):
    manager = CorpusManager()
    not_directory = tmp_path / "module.tf"
    not_directory.write_text("not a directory", encoding="utf-8")

    with pytest.raises(NotADirectoryError, match="not a directory"):
        manager.load([mini_corpus_path, not_directory])


def test_public_compiled_load_preserves_selection_and_does_not_compile(mini_corpus_path, tmp_path):
    import cfabric
    import shutil

    source = tmp_path / "source"
    shutil.copytree(mini_corpus_path, source, ignore=shutil.ignore_patterns(".cf*", ".tf"))
    module = _feature_only_module(tmp_path)
    artifact = tmp_path / "opaque-compiled-artifact"
    locations = [str(source), str(module)]
    assert cfabric.Fabric(locations=locations, silent="deep").compile(str(artifact), silent="deep")
    stamp = artifact.stat().st_mtime_ns
    manager = CorpusManager()
    info = manager.load(locations, name="prepared", features=["module_label"], compiled_path=artifact)
    assert info.name == "prepared"
    api = manager.get_api("prepared")
    assert api.F.module_label.v(1) == "one"
    assert api.F.otype.maxSlot == 5
    assert "module_label" in api.Fall()
    assert "number" not in api.Fall()
    assert artifact.stat().st_mtime_ns == stamp
    # The explicitly compiled object is outside either source directory.
    assert not list(source.glob(".cf*"))
    assert not list(module.glob(".cf*"))


def test_failed_explicit_open_never_falls_back_to_native_load(mini_corpus_path, tmp_path):
    import cfabric
    import shutil

    source = tmp_path / "source"
    shutil.copytree(mini_corpus_path, source, ignore=shutil.ignore_patterns(".cf*", ".tf"))
    artifact = tmp_path / "opaque-compiled-artifact"
    assert cfabric.Fabric(locations=str(source), silent="deep").compile(str(artifact), silent="deep")
    manager = CorpusManager()
    manager.load(source, name="prepared", compiled_path=artifact)
    previous = manager.get_api("prepared")
    for bad_path in (tmp_path / "missing", tmp_path / "corrupt"):
        if bad_path.name == "corrupt":
            bad_path.write_bytes(b"not a compiled corpus")
        with pytest.raises(Exception) as exc:
            manager.load(source, name="prepared", compiled_path=bad_path)
        assert not isinstance(exc.value, TypeError), "missing public compiled_path API"
        assert manager.get_api("prepared") is previous
        assert manager.current == "prepared"
        assert not list(source.glob(".cf*"))
    with pytest.raises(RuntimeError, match="Failed to load"):
        manager.load(source, name="prepared", features=["missing_feature"], compiled_path=artifact)
    assert manager.get_api("prepared") is previous
    assert not list(source.glob(".cf*"))
