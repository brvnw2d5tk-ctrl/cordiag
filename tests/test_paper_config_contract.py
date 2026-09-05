"""Contracts for paper parameter overlays and public CLI/API boundaries."""

from __future__ import annotations

import inspect
from pathlib import Path
import re

import pytest

from cordiag import cli, tg, zpg

PUBLIC_ROOT = Path(__file__).resolve().parents[1]

def test_paper_zpg_overlay_uses_the_cli_and_api_parameter_name():
    config = cli.parse_config(str(PUBLIC_ROOT / "configs" / "paper_zpg.yaml"))

    assert config == {"n_perms": 1000, "seed": 42, "cv": "loocv"}
    assert cli.validated_parameters("zpg", config) == config
    assert "n_perms" in inspect.signature(zpg.compute_zpg).parameters
    assert "groups" not in inspect.signature(zpg.compute_zpg).parameters

def test_paper_tg_overlay_uses_cli_and_api_parameter_names():
    config = cli.parse_config(str(PUBLIC_ROOT / "configs" / "paper_tg.yaml"))

    assert config == {
        "n_permutations": 1000,
        "n_bootstrap": 1000,
        "n_subsamples": 20,
        "seed": 42,
    }
    assert cli.validated_parameters("tg", config) == config
    signature = inspect.signature(tg.compute_transportability_gap).parameters
    assert {"n_permutations", "n_bootstrap", "n_subsamples", "groups"} <= set(signature)

@pytest.mark.parametrize("command", ["zpg", "tg"])
def test_cli_rejects_unknown_config_keys_instead_of_silently_ignoring_them(command):
    with pytest.raises(ValueError, match="unsupported .* config key"):
        cli.validated_parameters(command, {"permutations": 1000})

def test_release_metadata_is_fixed_at_0_1_3():
    pyproject = (PUBLIC_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    citation = (PUBLIC_ROOT / "CITATION.cff").read_text(encoding="utf-8")

    assert re.search(r'^version = "0\.1\.3"$', pyproject, flags=re.MULTILINE)
    assert re.search(r"^version: 0\.1\.3$", citation, flags=re.MULTILINE)
    assert re.search(r"^date-released: 2026-09-05$", citation, flags=re.MULTILINE)
    assert __import__("cordiag").__version__ == "0.1.3"

