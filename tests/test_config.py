import re
import shutil
from collections.abc import Mapping

import pytest

from pyciam_hpc import config as cfg
from pyciam_hpc.config import ConfigError


@pytest.fixture
def config_dir(tmp_path):
    """A copy of config/ to break."""
    return shutil.copytree(cfg.CONFIG_DIR, tmp_path / "config")


def test_inequality_defaults():
    c = cfg.resolve("rcc", "inequality")
    assert [s.id for s in c.scenarios] == [
        "income-global.climate-global.weights-coastal_pop_2014",
        "income-global.climate-local.weights-coastal_pop_2014",
        "income-local.climate-local",
    ]
    assert c.slr.name == "ar6"
    assert c.dollars == cfg.Dollars(store_year=2019, output_year=2019)
    assert c.vsl == cfg.VSL("store", 10_950_000.0, 2019, "epa_scaled", 1.0)
    assert sorted(c.existing) == ["slr", "slr:climate-global"]
    assert c.subset == cfg.Subset()
    assert len(c.params) == 25


def test_params_are_the_numbers_earlier_runs_read():
    """Earlier runs read params.json with pandas.read_json, which on x86-64 scales a
    decimal's digits in double arithmetic: 0.3 and 1.7 come out one unit in the last
    place higher, enough to move NPV in its last digits."""

    def as_pandas(text):
        whole, _, digits = text.partition(".")
        fraction = 0.0
        for digit in digits:
            fraction = fraction * 10.0 + int(digit)
        return int(whole) + fraction * float(f"1e-{len(digits)}")

    params = cfg.resolve("rcc", "inequality").params
    decimals = {k: v for k, v in params.items() if isinstance(v, float)}
    assert len(decimals) == 12
    for name, value in decimals.items():
        assert as_pandas(f"{value:.6g}") == value, name
    assert params["pcfixedfrac"] == 0.30000000000000004
    assert params["wall_width2height"] == 1.7000000000000002


def test_layers_in_order():
    smoke = cfg.resolve("rcc", "inequality", subset="smoke")
    assert smoke.subset.segments == ("seg_00001", "seg_00002")
    assert smoke.subset.samples == 5
    assert smoke.chunks.sample == 100
    over = cfg.resolve("rcc", "inequality", "smoke", ["subset.samples=3"])
    assert over.subset.samples == 3
    # whole segments, each once, with every sample
    segments = cfg.resolve("rcc", "inequality", subset="stratified").subset.segments
    assert len(segments) == 304 and list(segments) == sorted(set(segments))
    assert cfg.resolve("rcc", "inequality", subset="stratified").subset.samples == 0


@pytest.mark.parametrize(
    "override, key, expected",
    [
        ("chunks.seg=4", ("chunks", "seg"), 4),
        ("output.years=[2050]", ("output", "years"), (2050,)),
        ("vsl.elasticity=1", ("vsl", "elasticity"), 1.0),
        ("site.roots.work=/tmp/w", ("site", "roots", "work"), "/tmp/w"),
        ("params.dr=0.03", ("params", "dr"), 0.03),
    ],
)
def test_overrides_are_read_as_toml(override, key, expected):
    value = cfg.resolve("rcc", "inequality", overrides=[override])
    for k in key:
        value = value[k] if isinstance(value, Mapping) else getattr(value, k)
    assert value == expected


@pytest.mark.parametrize("override", ["slr.samples=5", "params.d_r=0.03", "site.root.work=/x"])
def test_overrides_name_existing_keys(override):
    with pytest.raises(ConfigError, match="the config files set no"):
        cfg.resolve("rcc", "inequality", overrides=[override])


def test_override_types_are_checked():
    with pytest.raises(ConfigError, match=re.escape("chunks.seg: expected an integer")):
        cfg.resolve("rcc", "inequality", overrides=["chunks.seg=abc"])
    with pytest.raises(ConfigError, match=re.escape("vsl.base: expected a number")):
        cfg.resolve("rcc", "inequality", overrides=["vsl.base=abc"])


def test_unknown_key_in_a_file_fails(config_dir):
    path = config_dir / "projects" / "inequality.toml"
    path.write_text(path.read_text().replace("[chunks]\n", "[chunks]\nsegs = 2\n"))
    with pytest.raises(ConfigError, match="chunks: unknown keys segs"):
        cfg.resolve("rcc", "inequality", config_dir=config_dir)


def test_missing_key_fails(config_dir):
    path = config_dir / "projects" / "inequality.toml"
    path.write_text(path.read_text().replace("store_year = 2019\n", ""))
    with pytest.raises(ConfigError, match=re.escape("dollars.store_year: missing")):
        cfg.resolve("rcc", "inequality", config_dir=config_dir)


def test_unknown_layer_names_list_the_known_ones():
    with pytest.raises(ConfigError, match=re.escape("no sites/midway2.toml; known: local, rcc")):
        cfg.resolve("midway2", "inequality")
    with pytest.raises(
        ConfigError,
        match=re.escape("no subsets/tiny.toml; known: small, smoke, smoke-scc, stratified"),
    ):
        cfg.resolve("rcc", "inequality", "tiny")


def test_engine_must_exist():
    with pytest.raises(ConfigError, match="engine 'other' has no file"):
        cfg.resolve("rcc", "inequality", overrides=["engine=other"])


def test_an_engine_runs_the_projects_its_file_names(config_dir):
    base = cfg.resolve("rcc", "regional-scc")
    other = cfg.resolve("rcc", "regional-scc", overrides=["engine=regional-scc"])
    assert (base.engine, other.engine) == ("pyciam-dike-km2", "regional-scc")
    # another pyCIAM gives other results
    assert other.hash != base.hash
    with pytest.raises(ConfigError, match="the stages of inequality do not run with it"):
        cfg.resolve("rcc", "inequality", overrides=["engine=regional-scc"])
    third = 'name = "third"\nprojects = ["inequality"]\nrequires = []\n'
    (config_dir / "engines" / "third.toml").write_text(third)
    with pytest.raises(ConfigError, match="the stages of regional-scc do not run with it"):
        cfg.resolve("rcc", "regional-scc", overrides=["engine=third"], config_dir=config_dir)
    config = cfg.resolve("rcc", "inequality", overrides=["engine=third"], config_dir=config_dir)
    assert (config.engine, config.stages) == ("third", "inequality")


def test_a_project_runs_its_stages_or_those_its_file_names(config_dir):
    text = (config_dir / "projects" / "inequality.toml").read_text()

    def resolve(project, first, overrides=()):
        (config_dir / "projects" / f"{project}.toml").write_text(
            text.replace('project = "inequality"', first)
        )
        layers = {"overrides": overrides, "scenarios": ["income-local.climate-local"]}
        return cfg.resolve("rcc", project, config_dir=config_dir, **layers)

    paper = resolve("paper", 'project = "paper"\nstages = "inequality"')
    assert (paper.project, paper.stages) == ("paper", "inequality")
    assert paper.hash != cfg.resolve("rcc", "inequality").hash
    with pytest.raises(ConfigError, match="a project's file sets it"):
        resolve("paper", 'project = "paper"\nstages = "inequality"', ['stages="regional-scc"'])
    with pytest.raises(ConfigError, match="paper runs the stages of another project"):
        resolve("second", 'project = "second"\nstages = "paper"')
    with pytest.raises(ConfigError, match="the stages of paper do not run with it"):
        resolve("paper", 'project = "paper"')


def test_scenarios_by_name_or_id_once_each():
    c = cfg.resolve(
        "rcc", "inequality", scenarios=["glocal", "global_income_local_climate", "fulladapt"]
    )
    assert [s.id for s in c.scenarios] == [
        "income-global.climate-local.weights-coastal_pop_2014",
        "income-local.climate-local",
    ]


def test_unsupported_scenarios_are_refused():
    with pytest.raises(ConfigError, match="not a scenario name for inequality"):
        cfg.resolve("rcc", "inequality", scenarios=["globaladapt"])
    fixedadapt = "income-own_2000_2014.climate-local.method-rescale"
    with pytest.raises(ConfigError, match=f"{fixedadapt} rescales costs that only a project"):
        cfg.resolve("rcc", "inequality", scenarios=[fixedadapt])
    assert (
        cfg.resolve("rcc", "regional-scc", scenarios=["fixedadapt"]).scenarios[0].id == fixedadapt
    )


def test_hash_ignores_site_and_scenarios():
    base = cfg.resolve("rcc", "inequality").hash
    assert cfg.resolve("local", "inequality").hash == base
    assert cfg.resolve("rcc", "inequality", scenarios=["fulladapt"]).hash == base
    assert cfg.resolve("rcc", "inequality", overrides=["site.roots.work=/tmp/w"]).hash == base


@pytest.mark.parametrize(
    "override, message",
    [
        ("chunks.optimize_sample=250", "not a multiple of chunks.sample = 100"),
        ("dollars.output_year=2100", "gdpdef.csv has no 2100"),
        ("vsl.base_year=1900", "gdpdef.csv has no 1900"),
        ("vsl.source=income", "vsl.source = 'income': the stages do not support it"),
        ("vsl.source=table", "is not one of store, income"),
        ("vsl.scaling=usa", "is not one of epa_scaled, iso, popavg, row, fixed"),
        ("vsl.base=0", "base must be positive"),
    ],
)
def test_values_are_checked(override, message):
    with pytest.raises(ConfigError, match=re.escape(message)):
        cfg.resolve("rcc", "inequality", overrides=[override])


def test_existing_results_from_the_command_line():
    c = cfg.resolve("rcc", "inequality", existing=["refa:income-local=/x/refa.zarr"])
    assert c.existing["refa:income-local"] == "/x/refa.zarr" and "slr" in c.existing
    assert c.hash != cfg.resolve("rcc", "inequality").hash
    with pytest.raises(ConfigError, match="is not STEP=PATH"):
        cfg.resolve("rcc", "inequality", existing=["refa:income-local"])


@pytest.mark.parametrize(
    "override",
    ["params.dr=0.03", "chunks.sample=50", "dollars.output_year=2025", "vsl.elasticity=0.5"],
)
def test_hash_follows_what_decides_the_stores(override):
    base = cfg.resolve("rcc", "inequality").hash
    assert cfg.resolve("rcc", "inequality", overrides=[override]).hash != base
    assert cfg.resolve("rcc", "inequality", "smoke").hash != base


def test_hash_is_stable():
    # changes only when a stage's inputs or settings change; update it then
    assert cfg.resolve("rcc", "inequality").hash[:12] == "abe9a5de691c"
    assert cfg.resolve("rcc", "regional-scc").hash[:12] == "aeaa49506598"
    assert cfg.resolve("rcc", "regional-scc", "stratified").hash[:12] == "7b1cd6641c4c"
    # and with pyCIAM 1.5.0
    earlier = ["engine=regional-scc"]
    assert cfg.resolve("rcc", "regional-scc", overrides=earlier).hash[:12] == "b8eefc73f889"
    stratified = cfg.resolve("rcc", "regional-scc", "stratified", overrides=earlier)
    assert stratified.hash[:12] == "0168dcc9f35d"


def test_config_is_frozen():
    c = cfg.resolve("rcc", "inequality")
    with pytest.raises(AttributeError):
        c.engine = "other"
    with pytest.raises(TypeError):
        c.params["dr"] = 0.03


def test_later_options_leave_earlier_hashes_alone(tmp_path):
    # a run folder takes one hash, and a subset's name is part of it
    assert cfg.resolve("rcc", "inequality", "stratified").hash[:12] == "85365f59bcfa"
    assert cfg.resolve("rcc", "inequality").trajectories is None
    regional = cfg.resolve("rcc", "regional-scc")
    assert regional.trajectories.chunk == 1000 and regional.trajectories.elev_slices == 0
    assert "trajectories" in regional.to_dict()
    other = cfg.resolve("rcc", "regional-scc", overrides=["trajectories.batch=7"])
    assert other.hash != regional.hash


@pytest.mark.parametrize("override", ["trajectories.chunk=0", "trajectories.elev_slices=-1"])
def test_bad_trajectories(override):
    with pytest.raises(ConfigError, match="trajectories: chunk and batch must be positive"):
        cfg.resolve("rcc", "regional-scc", overrides=[override])


def test_the_smoke_subset_of_a_project_with_trajectories():
    c = cfg.resolve("rcc", "regional-scc", "smoke-scc")
    assert c.subset.years == (2020, 2099) and len(c.subset.segments) == 2
    assert c.hash != cfg.resolve("rcc", "regional-scc").hash
    with pytest.raises(ConfigError, match=r"subset\.years and subset\.batches are years and"):
        cfg.resolve("rcc", "inequality", "smoke-scc")


def test_the_small_subset_is_part_of_stratified():
    c = cfg.resolve("rcc", "regional-scc", "small")
    assert len(c.subset.segments) == 125 and c.subset.batches == (0, 1)
    assert not c.subset.years
    stratified = cfg.resolve("rcc", "regional-scc", "stratified").subset.segments
    assert set(c.subset.segments) < set(stratified)
