import hashlib
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest
import xarray as xr
from conftest import OVERRIDES

from pyciam_hpc import cli, deflator, manifest, stages
from pyciam_hpc.config import ConfigError


def test_fingerprint_tells_a_changed_store(tmp_path):
    ds = xr.Dataset({"x": ("a", [1.0, 2.0])}, coords={"a": [1, 2]})
    ds.to_zarr(tmp_path / "s.zarr", zarr_format=2)
    first = manifest.fingerprint(tmp_path / "s.zarr")
    assert first["files"] > 3 and first["bytes"] > 0 and len(first["metadata_sha256"]) == 64
    assert manifest.fingerprint(tmp_path / "s.zarr") == first
    ds.assign_attrs(note="other").to_zarr(tmp_path / "s.zarr", mode="w", zarr_format=2)
    assert manifest.fingerprint(tmp_path / "s.zarr")["metadata_sha256"] != first["metadata_sha256"]
    (tmp_path / "s.zarr" / "x" / "0").unlink()
    assert manifest.fingerprint(tmp_path / "s.zarr")["files"] == first["files"] - 1
    with pytest.raises(ConfigError, match="does not exist"):
        manifest.fingerprint(tmp_path / "none.zarr")


def test_the_manifest_says_what_the_run_is(run):
    paths = run(["fulladapt", "global"])
    found = manifest.ensure(paths.config, paths)
    assert found == json.loads(paths.manifest.read_text())
    assert found["config_hash"] == paths.config.hash and found["config"]["project"] == "inequality"
    assert found["dollars"]["factor"] == 1 and found["dollars"]["output_year"] == 2019
    assert any("fred.stlouisfed.org/series/GDPDEF" in line for line in found["dollars"]["deflator"])
    assert any(line.startswith("Retrieved: ") for line in found["dollars"]["deflator"])
    assert sorted(found["inputs"]) == sorted(paths.config.inputs)
    assert sorted(found["existing"]) == ["slr", "slr:climate-global"]
    assert found["existing"]["slr"]["slr"]["path"] == str(paths.slr("local"))
    assert found["code"]["version"] == manifest.__version__
    assert found["engine"] == {"name": "pyciam-dike-km2", **manifest.engine()}
    assert len(found["engine"]["commit"]) == 40 and found["engine"]["version"]
    # written once
    assert manifest.ensure(paths.config, paths)["created"] == found["created"]


def test_a_run_folder_keeps_one_pyciam(run, monkeypatch):
    paths = run()
    found = manifest.ensure(paths.config, paths)
    other = {**manifest.engine(), "commit": "0" * 40}
    monkeypatch.setattr(manifest, "engine", lambda: other)
    with pytest.raises(ConfigError, match=f"pyCIAM at {found['engine']['commit'][:7]}.*at 0000000"):
        manifest.ensure(paths.config, paths)
    # a manifest without its pyCIAM, as the earlier ones, takes any
    del found["engine"]
    paths.manifest.write_text(json.dumps(found))
    manifest.ensure(paths.config, paths)


def test_the_manifest_records_the_factor_applied(run):
    paths = run(overrides=["dollars.output_year=2025"])
    found = manifest.ensure(paths.config, paths)
    assert found["dollars"]["factor"] == deflator.factor(2019, 2025)


def test_a_run_folder_keeps_one_config(run):
    paths = run()
    manifest.ensure(paths.config, paths)
    other = run(overrides=["params.dr=0.03"])
    with pytest.raises(
        ConfigError, match=r"holds a run with config hash .*; give another --run-id"
    ):
        manifest.ensure(other.config, other)
    # more scenarios are the same run
    more = run(["fulladapt", "glocal"])
    manifest.ensure(more.config, more)


def test_an_existing_result_must_be_there(run):
    paths = run(existing=["refa:income-local=/nowhere/refa.zarr"])
    with pytest.raises(ConfigError, match=r"/nowhere/refa\.zarr does not exist"):
        manifest.ensure(paths.config, paths)


def test_each_execution_leaves_a_record(run, monkeypatch):
    paths = run()
    step = paths.step("refa:income-local")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "7")
    with manifest.record(paths, step, ["run", "refa:income-local"]) as entry:
        entry["outcome"] = "done"
    with pytest.raises(RuntimeError), manifest.record(paths, step, ["run"]):
        raise RuntimeError
    records = sorted((paths.records / "refa" / "income-local").glob("*.json"))
    first, second = (json.loads(p.read_text()) for p in records)
    assert {first["outcome"], second["outcome"]} == {"done", "failed"}
    assert first["step"] == "refa:income-local" and first["slurm"] == {"SLURM_ARRAY_TASK_ID": "7"}
    assert first["engine"]["commit"] and first["engine"]["version"]
    assert first["finished"] >= first["started"] and first["image"] is None
    assert first["machine"]["cpu"] and "numpy_simd" in first["machine"]
    assert first["machine"]["threads"]["OPENBLAS_NUM_THREADS"] == "1"
    assert first["peak_rss_mb"] > 0


def test_a_process_gives_its_numerical_libraries_one_thread(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    code = (
        "import sys, pyciam_hpc; assert 'numpy' not in sys.modules; "
        "import json, numpy, threadpoolctl; from pyciam_hpc import manifest; "
        "pools = [pool['num_threads'] for pool in threadpoolctl.threadpool_info()]; "
        "print(json.dumps([pools, manifest.machine()['threads']]))"
    )
    done = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    pools, threads = json.loads(done.stdout)
    # the libraries threadpoolctl knows, which NumPy's on Linux is one of
    assert set(pools) <= {1}
    assert threads["OMP_NUM_THREADS"] == "1" and set(threads.values()) == {"1"}


def test_releases_run_from_a_clean_clone(monkeypatch):
    def git(output):
        return lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout=output)

    monkeypatch.setattr(subprocess, "run", git(" M README.md\n"))
    monkeypatch.setattr(manifest, "__version__", "0.1.0.dev0")
    assert manifest.code()["dirty"] is True
    monkeypatch.setattr(manifest, "__version__", "0.1.0")
    with pytest.raises(ConfigError, match="runs from a clean clone"):
        manifest.code()
    monkeypatch.setattr(subprocess, "run", git(""))
    assert manifest.code() == {"version": "0.1.0", "commit": "", "dirty": False}


def test_run_writes_the_manifest_and_a_record(run, capsys):
    argv = ["run", "--site", "test", "--project", "inequality", "--scenarios", "fulladapt"]
    for override in OVERRIDES:
        argv += ["--set", override]
    assert cli.main([*argv, "--run-id", "r1", "sliiders:income-local"]) == 0
    paths = run()
    assert json.loads(paths.manifest.read_text())["config_hash"] == paths.config.hash
    (record,) = (paths.records / "sliiders" / "income-local").glob("*.json")
    assert json.loads(record.read_text())["outcome"] == "done"
    # another config in the same run folder
    assert (
        cli.main([*argv, "--set", "params.dr=0.03", "--run-id", "r1", "sliiders:income-local"]) == 2
    )
    assert "give another --run-id" in capsys.readouterr().err


def test_an_input_of_one_file_is_fingerprinted_whole(tmp_path):
    names = tmp_path / "names.parquet"
    names.write_bytes(b"regions")
    found = manifest.fingerprint(names)
    assert found["files"] == 1 and found["bytes"] == 7
    assert found["sha256"] == hashlib.sha256(b"regions").hexdigest()


def test_an_input_that_comes_later_is_recorded_as_absent(regional):
    paths = regional()
    # the store of samples is there from the first step on; the one without land motion
    # comes for the second
    xr.Dataset({"x": ("a", [1.0])}).to_zarr(paths.input("slr_samples"), zarr_format=2)
    for name in ("population", "region_names"):
        paths.input(name).parent.mkdir(parents=True, exist_ok=True)
        paths.input(name).write_bytes(b"x")
    xr.Dataset({"x": ("a", [1.0])}).to_zarr(paths.binmap, zarr_format=2)
    found = manifest.ensure(paths.config, paths)
    assert found["inputs"]["slr_no_vlm"] == {"path": str(paths.input("slr_no_vlm")), "absent": True}
    assert found["inputs"]["slr_samples"]["files"] > 1
    xr.Dataset({"x": ("a", [1.0])}).to_zarr(paths.slr("local"), zarr_format=2)
    with pytest.raises(ConfigError, match="slr-ncc reads no_vlm, which does not exist"):
        stages.load(paths.config, paths, paths.step("slr-ncc"))
