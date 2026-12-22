"""The runs file the workflow reads."""

import pytest

from pyciam_hpc import config as cfg
from pyciam_hpc import manifest, runs
from pyciam_hpc.config import ConfigError

FILE = """
site = "test"

[defaults.regional-scc]
scenarios = ["optimal", "fixedadapt"]
partition = "amd"
set = { "trajectories.chunk" = 4, "socioeconomics.source" = "store" }
existing = { slr = "{work}/slr.zarr" }

[defaults.regional-scc.jobs]
inputs = { cpus = 1, mem = "8G", minutes = 60 }
refa = { cpus = 2, mem = "4G", minutes = 30 }
calc = { cpus = 4, mem = "500M", minutes = 180 }
aggregate = { cpus = 2, mem = "4G", minutes = 30 }
percapita = { cpus = 1, mem = "4G", minutes = 30 }

[[run]]
name = "base"
project = "regional-scc"

[[run]]
name = "fixed"
project = "regional-scc"
subset = "pair"
engine = "regional-scc"
partition = "cil"
scenarios = ["optimal"]
set = { "trajectories.batch" = 7 }
existing = { "refa:income-local" = "{work}/refa.zarr" }
jobs = { calc = { cpus = 8, mem = "1G", minutes = 10 } }

[[run]]
name = "paper"
project = "inequality"
scenarios = ["fulladapt"]
"""


@pytest.fixture
def listed(run, tmp_path):
    """Runs of a file for the test site."""

    def make(text=FILE):
        path = tmp_path / "runs.toml"
        path.write_text(text)
        return runs.load(path)

    return make


def test_a_run_takes_what_it_does_not_give_from_its_projects_defaults(listed):
    found = listed()
    assert list(found) == ["base", "fixed", "paper"]
    base, fixed, paper = found.values()
    assert (base.config.engine, base.config.subset.name) == ("pyciam-dike-km2", "full")
    assert [s.id for s in base.config.scenarios] == [
        "income-local.climate-local",
        "income-own_2000_2014.climate-local.method-rescale",
    ]
    assert base.config.trajectories.chunk == 4 and base.config.trajectories.batch == 50
    assert base.overrides == ("trajectories.chunk=4", 'socioeconomics.source="store"')
    # a run's own keys win, and its tables add to the defaults'
    assert (fixed.config.engine, fixed.config.stages) == ("regional-scc", "regional-scc")
    assert fixed.config.subset.name == "pair" and len(fixed.config.scenarios) == 1
    assert fixed.config.trajectories.chunk == 4 and fixed.config.trajectories.batch == 7
    assert sorted(fixed.config.existing) == ["binmap", "refa:income-local", "slr"]
    assert fixed.jobs["calc"] == runs.StageJob(8, "1G", 10) and fixed.jobs["refa"].cpus == 2
    assert fixed.jobs["calc"].mem_mb == 8 * 1024 and base.jobs["calc"].mem_mb == 4 * 500
    assert paper.config.project == "inequality" and not paper.jobs
    assert base.config.hash != fixed.config.hash


def test_the_layers_of_a_run_resolve_it_for_the_cli(listed):
    fixed = listed()["fixed"]
    words = fixed.layers
    assert words[:6] == ["--site", "test", "--project", "regional-scc", "--subset", "pair"]
    assert words[6:8] == ["--scenarios", "income-local.climate-local"]
    assert words[-2:] == ["--run-id", "fixed"]
    sets = [words[i + 1] for i, word in enumerate(words) if word == "--set"]
    assert sets == [
        "trajectories.chunk=4",
        'socioeconomics.source="store"',
        "trajectories.batch=7",
        'engine="regional-scc"',
    ]
    existing = [words[i + 1] for i, word in enumerate(words) if word == "--existing"]
    again = cfg.resolve("test", "regional-scc", "pair", sets, ["optimal"], existing)
    assert again.hash == fixed.config.hash and again.to_dict() == fixed.config.to_dict()


def test_a_run_has_a_job_for_each_stage_with_steps_to_make(listed):
    found = listed()
    base, fixed, paper = found.values()
    local = "income-local.climate-local"
    assert list(base.steps) == [2, 3, 4, 6, 7]
    assert base.steps[2] == ["sliiders:income-local", "sliiders-seg:income-local"]
    assert base.steps[4] == [f"adapt:{local}"]
    assert base.steps[7][-2:] == ["combine", "gmsl"]
    # refA is given: stage 3 has nothing to make, and stage 2 no store for it
    assert list(fixed.steps) == [2, 4, 6, 7] and fixed.steps[2] == ["sliiders:income-local"]
    folder = fixed.paths.run / "snakemake"
    assert fixed.paths.run.name == "fixed" and fixed.marker(4) == folder / "4-calc.done"
    assert fixed.before(2) == [] and fixed.before(4) == [folder / "2-inputs.done"]
    assert fixed.before(7) == [folder / "6-aggregate.done"]
    assert base.job(4).cpus == 4 and fixed.job(4).minutes == 10
    assert list(paper.steps) == [2, 3, 4, 5, 6]
    with pytest.raises(ConfigError, match="paper has no job for its stage inputs"):
        paper.job(2)
    lines = runs.listing({"base": base, "fixed": fixed})
    assert lines[0].startswith("base: regional-scc, full, engine pyciam-dike-km2, config ")
    assert "  stage 4 calc: 4 cores, 1 GB, 180 min on amd (at most 12.0 core hours)" in lines[4]
    assert lines[-1] == "2 runs, 9 jobs, at most 19 core hours"


def test_a_job_runs_the_stage_in_the_sites_partition_and_command(listed):
    base, fixed, _ = listed().values()
    assert base.slurm == {"slurm_account": "cil", "slurm_partition": "amd", "qos": "amd-qos"}
    assert fixed.slurm == {"slurm_account": "cil", "slurm_partition": "cil", "qos": "cil"}
    lines = fixed.shell(4, 8).splitlines()
    assert lines[0] == "set +eu" and lines[2] == "set -euo pipefail"
    assert lines[3] == f"mkdir -p {fixed.paths.outputs}" and lines[4] == f"cd {manifest.REPO}"
    assert lines[5].startswith("pyciam-hpc stage --site test --project regional-scc --subset pair")
    assert lines[5].endswith("--run-id fixed 4 --workers 8")
    assert "--set 'engine=\"regional-scc\"'" in lines[5]


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('name = "fixed"', 'name = "base"', "run 'base': named twice"),
        ('name = "fixed"', 'name = "a b"', "letters, digits"),
        ('name = "paper"\n', "", "run None: name is missing"),
        ('partition = "cil"', 'queue = "cil"', "run 'fixed': unknown keys queue"),
        ('partition = "amd"', 'queue = "amd"', "defaults have unknown keys queue"),
        ("calc = { cpus = 8,", "costs = { cpus = 8,", "jobs.costs is no stage; stages are slr"),
        ("cpus = 8, mem", "cores = 8, mem", "jobs.calc takes cpus, mem and minutes"),
        ('mem = "1G"', 'mem = "1"', "jobs.calc: cpus and minutes are positive, and mem is"),
        ('site = "test"', "place = 1", "unknown keys place"),
    ],
)
def test_a_runs_file_is_checked(listed, old, new, message):
    assert old in FILE
    with pytest.raises(ConfigError, match=message):
        listed(FILE.replace(old, new))


def test_a_run_names_a_partition_of_the_site(listed):
    fixed = listed(FILE.replace('partition = "cil"', 'partition = "caslake"'))["fixed"]
    with pytest.raises(ConfigError, match="partition 'caslake' is not one of cil, amd"):
        dict(fixed.slurm)


def test_the_runs_of_the_repository_resolve():
    found = runs.load()
    assert len(found) == len({run.config.hash for run in found.values()})
    for run in found.values():
        assert run.site == "rcc" and run.paths.run.name == run.name
        command, roots = runs.command(run.config, run.paths), run.paths.roots
        # the site has the image of the run's engine, and the image sees the run's roots
        assert f"-{run.config.engine}.sif python " in command
        assert f",{roots['work']},{roots['outputs']} " in command
        for stage in run.steps:
            assert run.job(stage).cpus >= 1
    assert runs.listing(found)[-1].startswith(f"{len(found)} runs, ")
