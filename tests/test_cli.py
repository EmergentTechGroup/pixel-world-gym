"""The ``pixel-gym`` entry point imports and every subcommand renders --help."""

import pytest
from typer.testing import CliRunner

from pixel_world_gym.cli import app

runner = CliRunner()


def test_root_help_lists_commands():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0, result.output
    for name in ("eval", "train", "play", "rollout", "status"):
        assert name in result.output


@pytest.mark.parametrize("command", ["eval", "train", "play", "rollout", "status"])
def test_subcommand_help(command):
    result = runner.invoke(app, [command, "--help"])
    assert result.exit_code == 0, result.output
