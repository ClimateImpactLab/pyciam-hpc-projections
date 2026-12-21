import dataclasses
import shutil
from pathlib import Path

import pytest

from pyciam_hpc import config as cfg
from pyciam_hpc import registry
from pyciam_hpc.config import ConfigError, Roots
from pyciam_hpc.paths import RunPaths, expand_roots


@pytest.fixture(autouse=True)
def user(monkeypatch):
    monkeypatch.setenv("USER", "someone")
    monkeypatch.setenv("LOGNAME", "someone")


def run(site="rcc", scenarios=None, **kwargs):
    return RunPaths(cfg.resolve(site, "inequality", scenarios=scenarios, **kwargs), "r1")


def by_stage(steps):
    out = {}
    for step in steps:
        out.setdefault(step.stage, []).append(step.name)
    return out


def test_rcc_roots():
    roots = run().roots
    assert roots["work"] == Path("/scratch/midway3/someone/pyciam-hpc")
    assert roots["inputs"] == Path("/project/cil/coastal/pyciam/inputs")
    assert roots["outputs"] == Path("/project/cil/coastal/pyciam/outputs")


def test_local_roots_write_only_under_work():
    paths = run("local")
    assert paths.roots["work"] == Path.home() / "pyciam-hpc-work"
    assert paths.outputs.is_relative_to(paths.roots["work"])
    assert paths.roots["inputs"] == Path("/Volumes/cil/coastal/pyciam/inputs")


@pytest.mark.parametrize(
    "work, message",
    [
        ("{nowhere}/w", "unknown placeholder"),
        ("{outputs}/w", "refer to each other"),
        ("w", "absolute"),
    ],
)
def test_bad_roots(work, message):
    roots = Roots(cil="/c", project="{cil}/p", inputs="{project}/i", outputs="{work}/o", work=work)
    with pytest.raises(ConfigError, match=message):
        expand_roots(roots)


def test_default_plan():
    paths = run()
    assert by_stage(paths.plan()) == {
        1: ["slr", "slr:climate-global"],
        2: [
            "sliiders:income-global.weights-coastal_pop_2014",
            "sliiders:income-local",
            "sliiders-seg:income-local",
        ],
        3: ["refa:income-local"],
        4: [f"calc:{s.id}" for s in paths.config.scenarios],
        5: [f"optimize:{s.id}" for s in paths.config.scenarios],
        6: [f"aggregate:{s.id}" for s in paths.config.scenarios],
    }


def test_fulladapt_alone_needs_no_global_climate_or_global_rho():
    stages = by_stage(run(scenarios=["fulladapt"]).plan())
    assert stages[1] == ["slr"]
    assert stages[2] == ["sliiders:income-local", "sliiders-seg:income-local"]


def test_stage_1_is_an_existing_result():
    paths = run()
    slr, slr_global = paths.plan()[:2]
    assert slr.stage == 1 and slr.existing and slr_global.existing
    assert not slr.reads and not slr_global.reads
    legacy = paths.roots["project"] / "references" / "inequality" / "legacy-2026-10" / "slr"
    assert dict(slr.writes) == {"slr": legacy / "ar6-tlim-1000samples.zarr"}
    assert paths.slr("global") == legacy / "ar6-tlim-1000samples-globalclimate.zarr"
    assert all(step.existing == (step.stage == 1) for step in paths.plan())
    refa = paths.step("refa:income-local")
    assert refa.reads["slr"] == slr.writes["slr"]


def test_any_step_takes_an_existing_result():
    scenario = cfg.resolve("rcc", "inequality", scenarios=["fulladapt"]).scenarios[0]
    paths = run(scenarios=["fulladapt"], existing=["refa:income-local=/project/x/refa.zarr"])
    assert paths.step("refa:income-local").existing
    assert paths.step(f"calc:{scenario.id}").reads["refa"] == Path("/project/x/refa.zarr")
    # stages 4 and 5 write one store: the result of 5 stands for both
    paths = run(scenarios=["fulladapt"], existing=[f"optimize:{scenario.id}=/project/x/c.zarr"])
    assert paths.step(f"calc:{scenario.id}").existing
    assert paths.step(f"aggregate:{scenario.id}").reads["costs"] == Path("/project/x/c.zarr")
    with pytest.raises(ConfigError, match=r"existing result of calc:.*, which is not written"):
        run(scenarios=["fulladapt"], existing=[f"calc:{scenario.id}=/project/x/c.zarr"]).plan()


@pytest.mark.parametrize(
    "entry, message",
    [
        ("refa=relative/refa.zarr", "not an absolute path"),
        ("refas:income-local=/x/refa.zarr", "not a step name"),
        ("aggregate:income-local.climate-local=/x/f.zarr", "a path for each of final, gadmid"),
    ],
)
def test_bad_existing_results(entry, message):
    with pytest.raises(ConfigError, match=message):
        run(existing=[entry])


@pytest.mark.parametrize("site", ["rcc", "local"])
def test_every_read_is_an_input_or_an_earlier_write(site):
    paths = run(site)
    written = set()
    for step in paths.plan():
        for path in step.reads.values():
            if path.is_relative_to(paths.run):
                assert path in written, f"{step.name} reads {path} before any step writes it"
            else:
                assert path.is_relative_to(paths.roots["cil"]), path
        written |= set(step.writes.values())


@pytest.mark.parametrize("site", ["rcc", "local"])
def test_writes_stay_in_the_run_and_its_outputs(site):
    paths = run(site)
    for step in paths.plan():
        if step.existing:
            continue
        for path in step.writes.values():
            assert path.is_relative_to(paths.run) or path.is_relative_to(paths.outputs)
            assert not any(path.is_relative_to(r) for r in paths.read_only)


def test_every_configured_input_is_read():
    paths = run()
    read = {p for step in paths.plan() for p in step.reads.values()}
    for name in paths.config.inputs:
        assert paths.input(name) in read, name


def test_a_plan_is_made_without_an_input_the_project_does_not_set(tmp_path):
    config_dir = shutil.copytree(cfg.CONFIG_DIR, tmp_path / "config")
    text = (config_dir / "projects" / "inequality.toml").read_text()
    lines = [line for line in text.splitlines() if not line.startswith("coastal_gadmids")]
    renamed = 'project = "inland"\nstages = "inequality"'
    text = "\n".join(lines).replace('project = "inequality"', renamed)
    (config_dir / "projects" / "inland.toml").write_text(text)
    scenario = ["income-local.climate-local"]
    config = cfg.resolve("rcc", "inland", scenarios=scenario, config_dir=config_dir)
    paths = RunPaths(config, "r1")
    assert "coastal_gadmids" not in config.inputs
    assert paths.step(f"aggregate:{scenario[0]}").reads["coastal_gadmids"] is None
    assert paths.step("sliiders:income-local").reads["sliiders_ir"] == paths.input("sliiders_ir")


def readers(source):
    """The run paths of the regional project with this source, and the steps that read
    each of its inputs."""
    national = "income-global.climate-local.weights-national_pop_ssp2_iiasa_2010"
    config = cfg.resolve(
        "rcc",
        "regional-scc",
        scenarios=["optimal", national],
        overrides=[f'socioeconomics.source="{source}"'],
    )
    paths = RunPaths(config, "r1")
    found = {name: [] for name in config.inputs}
    for step in paths.plan():
        for name in config.inputs:
            if paths.input(name) in step.reads.values():
                found[name].append(step.name)
    return paths, found


def test_every_input_of_the_regional_project_is_read():
    weighted = "sliiders:income-global.weights-national_pop_ssp2_iiasa_2010"
    people = [
        weighted,
        "percapita:income-global.climate-local.weights-national_pop_ssp2_iiasa_2010",
        "percapita:income-local.climate-local",
    ]
    assert cfg.resolve("rcc", "regional-scc").from_panel
    # the panel gives the IR store its income and population, and the population by region
    paths, panel = readers("panel")
    assert panel["panel"] == ["socioeconomics", *people]
    assert panel["sliiders_ir"] == ["slr", "socioeconomics"]
    assert paths.sliiders_ir == paths.run / "stores/socioeconomics/sliiders-ir.zarr"
    assert paths.step("sliiders:income-local").reads["sliiders_ir"] == paths.sliiders_ir
    assert sorted(name for name in panel if not panel[name]) == [
        "national_population",
        "population",
    ]
    # with the store, the input store is read as it is and two inputs give the population
    paths, store = readers("store")
    assert "socioeconomics" not in [step.name for step in paths.plan()]
    assert store["sliiders_ir"] == ["slr", weighted, "sliiders:income-local"]
    assert store["national_population"] == store["population"] == people
    assert [name for name in store if not store[name]] == ["panel"]
    assert paths.config.hash != cfg.resolve("rcc", "regional-scc").hash


def test_a_regenerated_refa_gets_its_own_stores():
    globaladapt = registry.load_names(cfg.CONFIG_DIR / "scenarios.toml")["regional-scc"][
        "globaladapt"
    ]
    paths = run()
    shared = paths.config.scenarios[0]
    paths.config = dataclasses.replace(paths.config, scenarios=(shared, globaladapt))
    stages = by_stage(paths.plan())
    key = globaladapt.income_key
    assert f"sliiders-seg:{key}" in stages[2]
    assert stages[3] == [f"refa:{key}", "refa:income-local"]
    assert paths.refa(globaladapt) != paths.refa(shared)


def test_finals_are_named_by_scenario():
    paths = run()
    glocal = paths.config.scenarios[1]
    assert paths.final(glocal).name == f"{glocal.id}.zarr"
    assert paths.final(glocal, "gadmid_coastal").name == f"{glocal.id}_gadmid_coastal.zarr"
    with pytest.raises(ValueError):
        paths.final(glocal, "coastal")


def test_writes_are_refused_outside_the_roots():
    paths = run()
    for path in (paths.roots["inputs"] / "legacy" / "x.zarr", "/home/someone/x.zarr"):
        with pytest.raises(ConfigError, match="outside the work and outputs roots"):
            paths.check_writable(path)
    # outputs on the read-only mount
    with pytest.raises(ConfigError, match="read-only"):
        run("local", overrides=["site.roots.outputs={project}/outputs"])
    # work on the project space, under the old repositories
    with pytest.raises(ConfigError, match="read-only"):
        run(overrides=["site.roots.work={cil}/home_dirs/someone/w"])


@pytest.mark.parametrize("run_id", ["", "../up", "a/b", ".hidden"])
def test_run_ids(run_id):
    with pytest.raises(ConfigError, match="run id"):
        RunPaths(cfg.resolve("rcc", "inequality"), run_id)
