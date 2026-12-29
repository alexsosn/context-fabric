"""Public explicit-open contract, independent of the MCP consumer."""
from __future__ import annotations

import shutil
from typing import assert_type

import pytest

from cfabric import Fabric
from cfabric._core import Corpus


@pytest.fixture
def compiled(mini_corpus_path, tmp_path):
    source = tmp_path / "source"
    shutil.copytree(mini_corpus_path, source, ignore=shutil.ignore_patterns(".cf*", ".tf"))
    artifact = tmp_path / "opaque"
    fabric = Fabric(locations=str(source), silent="deep")
    assert fabric.compile(str(artifact), silent="deep")
    return source, artifact


@pytest.mark.parametrize("features", ["pos parent", ["pos", "parent"], [], ""])
def test_explicit_selection_matches_native_load(compiled, tmp_path, features):
    source, artifact = compiled
    other = tmp_path / "comparison"
    shutil.copytree(source, other)
    expected = Fabric(locations=str(other), silent="deep").load(features)
    assert expected
    fabric = Fabric(locations=str(source), silent="deep")
    before = artifact.stat().st_mtime_ns
    api = fabric.openMapped(str(artifact), features=features)
    assert api
    assert set(api.Fall()) == set(expected.Fall())
    assert set(api.Eall()) == set(expected.Eall())
    assert api.F.otype.maxNode == expected.F.otype.maxNode
    assert artifact.stat().st_mtime_ns == before
    assert not list(source.glob(".cf*"))


def test_default_and_none_keep_all_features(compiled):
    source, artifact = compiled
    fabric = Fabric(locations=str(source), silent="deep")
    api = assert_type(fabric.openMapped(str(artifact)), Corpus)
    explicit_none = assert_type(fabric.openMapped(str(artifact), features=None), Corpus)
    assert "number" in api.Fall()
    assert "parent" in api.Eall()
    assert set(explicit_none.Fall()) == set(api.Fall())
    assert set(explicit_none.Eall()) == set(api.Eall())


def test_failed_selection_preserves_previous_api(compiled):
    source, artifact = compiled
    fabric = Fabric(locations=str(source), silent="deep")
    previous = fabric.openMapped(str(artifact), features=["pos"])
    assert previous
    assert fabric.openMapped(str(artifact), features=["missing_feature"]) is False
    assert fabric.api is previous
    assert fabric.featuresRequested == ["pos"]
    assert fabric.load("number", add=True) is True
    assert "number" in previous.Fall()
    assert not list(source.glob(".cf*"))
