import json
import shutil

from pyciam_hpc import cli
from pyciam_hpc import config as cfg


def test_resolve_prints_the_config_and_hash(capsys):
    assert cli.main(["resolve", "--site", "rcc", "--project", "inequality"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["run"].endswith(f"/inequality/{out['hash'][:12]}")
    assert out["scenarios"][-1] == "income-local.climate-local"


def test_plan_prints_each_stage(capsys):
    argv = ["plan", "--site", "local", "--project", "inequality", "--subset", "smoke"]
    assert cli.main([*argv, "--scenarios", "fulladapt", "--run-id", "smoke1"]) == 0
    out = capsys.readouterr().out
    for stage in range(1, 7):
        assert f"\nstage {stage} " in out
    assert "/Volumes/cil/coastal/pyciam/inputs/legacy/sliiders-ir.zarr" in out


def test_config_errors_exit_2(capsys):
    assert cli.main(["plan", "--site", "rcc", "--project", "inequality", "--set", "x=1"]) == 2
    assert "the config files set no x" in capsys.readouterr().err


def test_plan_says_which_input_is_not_set(capsys, tmp_path, monkeypatch):
    config_dir = shutil.copytree(cfg.CONFIG_DIR, tmp_path / "config")
    text = (config_dir / "projects" / "inequality.toml").read_text()
    lines = [line for line in text.splitlines() if not line.startswith("coastal_gadmids")]
    renamed = 'project = "inland"\nstages = "inequality"'
    text = "\n".join(lines).replace('project = "inequality"', renamed)
    (config_dir / "projects" / "inland.toml").write_text(text)
    monkeypatch.setattr(cfg, "CONFIG_DIR", config_dir)
    argv = ["plan", "--site", "rcc", "--project", "inland"]
    assert cli.main([*argv, "--scenarios", "income-local.climate-local"]) == 0
    out = capsys.readouterr().out
    assert "reads  coastal_gadmids: inputs.coastal_gadmids is not set" in out


def test_plan_of_a_project_with_trajectories(capsys):
    assert cli.main(["plan", "--site", "rcc", "--project", "regional-scc"]) == 0
    out = capsys.readouterr().out
    assert "reads  samples: " in out and "exists binmap: " in out
    assert "\nstage 4 calc: adapt:income-local.climate-local" in out
    assert "optimize:" not in out and "_gadmid" not in out
