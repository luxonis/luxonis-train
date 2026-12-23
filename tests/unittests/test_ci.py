from pathlib import Path

import pytest

pytest_plugins = ["pytester"]


def test_documentation_changes_start_ci():
    workflow = Path(".github/workflows/ci.yaml").read_text()
    pull_request = workflow.partition("  pull_request:\n")[2].partition(
        "\n\n"
    )[0]
    documentation_paths = {
        line.strip()
        for line in pull_request.splitlines()
        if ".md" in line or ".gitignore" in line
    }
    assert documentation_paths == {'- ".gitignore"', '- "**/*.md"'}


def test_local_only_skips_private_downloads(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("LOCAL_ONLY", "true")
    pytester.makeini("[pytest]\n")
    pytester.makepyfile(
        test_local_only="""
        import pytest

        from tests.conftest import (
            data_dir, gcs_data, parking_lot_dataset, test_datasets
        )
        from tests.unittests.test_losses.test_utils import load_checkpoint

        @pytest.fixture
        def coco_dataset():
            return "local"

        def test_local_access(test_datasets):
            assert test_datasets.coco_dataset == "local"
            with pytest.raises(pytest.skip.Exception):
                _ = test_datasets.parking_lot_dataset
            with pytest.raises(pytest.skip.Exception):
                load_checkpoint("missing.pt")
        """
    )
    pytester.inline_run().assertoutcome(passed=1)
