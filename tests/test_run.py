import json
import subprocess
import sys

import pytest
from conftest import OVERRIDES

from pyciam_hpc import cli


def step(run, command, name, *extra):
    argv = [command, "--site", "test", "--project", "inequality", "--scenarios", "fulladapt"]
    for override in OVERRIDES:
        argv += ["--set", override]
    return cli.main([*argv, "--run-id", "r1", name, *extra])


def test_run_and_probe_a_chain_of_steps(run, model, capsys):
    calc = "calc:income-local.climate-local"
    assert step(run, "probe", "sliiders:income-local") == 1
    assert step(run, "run", "sliiders:income-local") == 0
    assert step(run, "probe", "sliiders:income-local") == 0
    assert step(run, "run", "sliiders:income-local") == 0
    assert "exists" in capsys.readouterr().out.splitlines()[-1]
    # a step whose input is not there
    assert step(run, "run", "refa:income-local") == 2
    assert "reads seg, which does not exist" in capsys.readouterr().err
    assert step(run, "run", "sliiders-seg:income-local") == 0

    # an array: the stores first, then one shard each
    assert step(run, "run", "refa:income-local", "--shard", "0/2") == 2
    assert "write its stores first, with --template" in capsys.readouterr().err
    assert step(run, "run", "refa:income-local", "--template") == 0
    assert step(run, "probe", "refa:income-local") == 1
    assert "4 of 4 tasks unfinished" in capsys.readouterr().out
    assert step(run, "run", "refa:income-local", "--shard", "0/2") == 0
    assert "shard 0/2, 2 unfinished tasks" in capsys.readouterr().out
    assert step(run, "probe", "refa:income-local") == 1
    assert step(run, "run", "refa:income-local", "--shard", "1/2") == 0
    assert step(run, "probe", "refa:income-local") == 0
    assert step(run, "run", "refa:income-local", "--shard", "1/2") == 0
    assert "0 unfinished tasks" in capsys.readouterr().out

    # one process: stores and every task
    assert step(run, "run", calc) == 0
    assert step(run, "probe", calc) == 0
    assert step(run, "run", calc, "--overwrite") == 2
    assert step(run, "run", calc.replace("calc", "optimize")) == 0
    # two tasks at once, each in a process of its own
    assert step(run, "run", calc.replace("calc", "aggregate"), "--workers", "2") == 0
    assert step(run, "probe", calc.replace("calc", "aggregate")) == 0
    (record,) = (run().records / "aggregate" / "income-local.climate-local").glob("*.json")
    entry = json.loads(record.read_text())
    assert entry["workers"] == 2 and sorted(entry["tasks"]["done"]) == [[0], [1]]
    assert entry["tasks"]["failed"] == [] and entry["peak_rss_mb"] > 0
    assert entry["task_seconds"]["max"] >= entry["task_seconds"]["median"]
    capsys.readouterr()


def stage(run, number, *extra):
    argv = ["stage", "--site", "test", "--project", "inequality", "--scenarios", "fulladapt"]
    for override in OVERRIDES:
        argv += ["--set", override]
    return cli.main([*argv, "--run-id", "r1", str(number), *extra])


def test_a_stage_runs_its_unfinished_steps_in_order(run, model, capsys):
    scenario = "income-local.climate-local"
    # its SLR stores are existing results: stage 1 has nothing to run
    assert stage(run, 1) == 0 and not run().records.exists()
    # a stage whose inputs are not there
    assert stage(run, 3) == 2
    assert "reads seg, which does not exist" in capsys.readouterr().err
    assert stage(run, 2) == 0
    assert step(run, "probe", "sliiders-seg:income-local") == 0
    for number in (3, 4, 5):
        assert stage(run, number) == 0
    assert step(run, "probe", f"optimize:{scenario}") == 0
    assert stage(run, 6, "--workers", "2") == 0
    assert step(run, "probe", f"aggregate:{scenario}") == 0
    # each step left a record, with the stage's command
    records = [json.loads(p.read_text()) for p in sorted(run().records.rglob("*.json"))]
    assert sorted(entry["step"].partition(":")[0] for entry in records) == [
        "aggregate", "calc", "optimize", "refa", "sliiders", "sliiders-seg",
    ]  # fmt: skip
    assert all(entry["command"][0] == "stage" and entry["outcome"] == "done" for entry in records)
    (last,) = (entry for entry in records if entry["step"].startswith("aggregate"))
    assert last["workers"] == 2 and last["command"][-3:] == ["6", "--workers", "2"]
    capsys.readouterr()
    # again: nothing is left of it
    assert stage(run, 4) == 0
    assert "0 unfinished tasks" in capsys.readouterr().out


def test_a_stage_stops_at_the_step_that_does_not_finish(run, model, monkeypatch, capsys):
    from pyciam_hpc import stages

    assert stage(run, 2) == 0 and stage(run, 3) == 0

    def fail(*args, **kwargs):
        raise stages.StepError("calc: 1 of 4 tasks failed")

    monkeypatch.setattr(stages, "run_tasks", fail)
    assert stage(run, 4) == 1
    assert "1 of 4 tasks failed" in capsys.readouterr().err
    (record,) = (run().records / "calc").rglob("*.json")
    assert json.loads(record.read_text())["outcome"] == "tasks failed"


def test_tasks_run_at_once_when_the_package_runs_as_a_module(run, model, tmp_path, capsys):
    scenario = "income-local.climate-local"
    for name in ("sliiders", "sliiders-seg", "refa", f"calc:{scenario}", f"optimize:{scenario}"):
        assert step(run, "run", name if ":" in name else f"{name}:income-local") == 0
    capsys.readouterr()
    # as a job runs it: the same run, through the local site
    argv = [sys.executable, "-m", "pyciam_hpc", "run", "--site", "local", "--project", "inequality"]
    roots = [f'site.roots.cil="{tmp_path}/cil"', f'site.roots.work="{tmp_path}/work"']
    for override in [*OVERRIDES, *roots]:
        argv += ["--set", override]
    argv += ["--scenarios", "fulladapt", "--run-id", "r1", f"aggregate:{scenario}"]
    done = subprocess.run([*argv, "--workers", "2"], check=False, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert "shard 0/1, 2 unfinished tasks" in done.stdout and done.stdout.count(" done in ") == 2


def test_run_refuses_what_does_not_run(run, capsys):
    assert step(run, "run", "slr") == 2
    assert "slr is an existing result and does not run" in capsys.readouterr().err
    assert step(run, "run", "refa:income-global") == 2
    assert "is not a step of this run; steps: slr, sliiders:income-local" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        step(run, "run", "sliiders:income-local", "--shard", "2/2")
    assert "'2/2' is not K/N with K below N" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        step(run, "run", "sliiders:income-local", "--workers", "0")
    assert "'0' is not a positive number" in capsys.readouterr().err


def test_plan_tells_existing_results_from_writes(capsys):
    assert cli.main(["plan", "--site", "local", "--project", "inequality"]) == 0
    out = capsys.readouterr().out
    assert "\n  exists slr: /Volumes/cil/coastal/pyciam/references/" in out
    assert "\n  writes refa: " in out
    argv = ["plan", "--site", "local", "--project", "inequality", "--existing"]
    assert cli.main([*argv, "refa:income-local=/x/refa.zarr"]) == 0
    assert "\n  exists refa: /x/refa.zarr" in capsys.readouterr().out
