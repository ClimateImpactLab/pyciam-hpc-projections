"""The record of a run: what it is configured with and reads, and what each execution of
a step did, with which code."""

import contextlib
import datetime
import hashlib
import importlib.metadata
import itertools
import json
import os
import platform
import resource
import socket
import subprocess
import sys
import time
from pathlib import Path

from pyciam_hpc import THREADS, __version__, deflator
from pyciam_hpc.config import ConfigError

REPO = Path(__file__).resolve().parents[2]
# written into the image by container/build.sh
BUILD_INFO = Path("/opt/pyciam-hpc/build-info.json")
METADATA = {".zarray", ".zattrs", ".zgroup", ".zmetadata", "zarr.json"}
SLURM = ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_JOB_PARTITION")


def now():
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def code():
    """The repository's version, commit and whether it has uncommitted changes."""

    def git(*args):
        # without optional locks, a status does not rewrite the index of a shared clone
        env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
        done = subprocess.run(
            ["git", "-C", str(REPO), *args], check=False, capture_output=True, text=True, env=env
        )
        return done.stdout.strip() if done.returncode == 0 else None

    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain")
    dirty = None if status is None else bool(status)
    if dirty and "dev" not in __version__:
        raise ConfigError(f"version {__version__} runs from a clean clone; {REPO} has changes")
    return {"version": __version__, "commit": commit, "dirty": dirty}


def engine():
    """pyCIAM's version and the commit it was installed from."""
    try:
        dist = importlib.metadata.distribution("python-ciam")
    except importlib.metadata.PackageNotFoundError:
        return None
    direct = json.loads(dist.read_text("direct_url.json") or "{}")
    return {
        "version": dist.version,
        "url": direct.get("url"),
        "commit": direct.get("vcs_info", {}).get("commit_id"),
    }


def image():
    """The build record of the image this runs in, if it runs in one."""
    return json.loads(BUILD_INFO.read_text()) if BUILD_INFO.is_file() else None


def machine():
    """The CPU, the instruction sets NumPy uses on it, and the threads its libraries are
    given. NumPy's pow, exp and log kernels differ between instruction sets in the last
    digit, which reaches NPV."""
    cpu = platform.processor() or platform.machine()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        models = [line for line in cpuinfo.read_text().splitlines() if line[:10] == "model name"]
        cpu = models[0].partition(":")[2].strip() if models else cpu
    try:
        from numpy._core._multiarray_umath import __cpu_features__ as features
    except ImportError:
        simd = None
    else:
        simd = sorted(name for name, used in features.items() if used)
    return {
        "cpu": cpu,
        "numpy_simd": simd,
        "threads": {name: os.environ.get(name) for name in THREADS},
    }


def peak_rss():
    """The most resident memory this process has held, in MB."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # the kernel counts in kilobytes on Linux and in bytes on macOS
    return round(peak / (2**20 if sys.platform == "darwin" else 2**10))


def fingerprint(store):
    """A store's size and the sha256 of its metadata files: enough to tell a different or
    truncated store, without reading its chunks."""
    store = Path(store)
    if not store.exists():
        raise ConfigError(f"{store} does not exist")
    if store.is_file():
        # an input that is one file, read whole
        content = hashlib.sha256(store.read_bytes()).hexdigest()
        return {"path": str(store), "files": 1, "bytes": store.stat().st_size, "sha256": content}
    digest, files, size = hashlib.sha256(), 0, 0
    for directory, subdirs, names in os.walk(store):
        subdirs.sort()
        for name in sorted(names):
            path = Path(directory, name)
            files += 1
            size += path.stat().st_size
            if name in METADATA:
                digest.update(path.relative_to(store).as_posix().encode() + b"\0")
                digest.update(hashlib.sha256(path.read_bytes()).digest())
    return {
        "path": str(store),
        "files": files,
        "bytes": size,
        "metadata_sha256": digest.hexdigest(),
    }


def describe(config, paths):
    """What a run is: its config, the dollar conversion, and the stores it is given."""
    dollars = config.dollars
    header = [line[2:] for line in deflator.GDPDEF.read_text().splitlines() if line[:1] == "#"]
    steps = paths.plan()
    read = {path for step in steps for path in step.reads.values()}
    return {
        "created": now(),
        "run": str(paths.run),
        "outputs": str(paths.outputs),
        "config_hash": config.hash,
        "config": config.to_dict(),
        "code": code(),
        # the config's engine, and the pyCIAM that is installed where the run starts
        "engine": {"name": config.engine, **(engine() or {})},
        "dollars": {
            "store_year": dollars.store_year,
            "output_year": dollars.output_year,
            # US GDP implicit price deflator (BEA, FRED GDPDEF): store year to output year
            "factor": deflator.factor(dollars.store_year, dollars.output_year),
            "deflator": header,
        },
        # An input may come after the run has started, for the step that reads it,
        # which is refused until then.
        "inputs": {
            name: fingerprint(paths.input(name))
            if paths.input(name).exists()
            else {"path": str(paths.input(name)), "absent": True}
            for name in config.inputs
            if paths.input(name) in read
        },
        "existing": {
            step.name: {name: fingerprint(path) for name, path in step.writes.items()}
            for step in steps
            if step.existing
        },
    }


def ensure(config, paths):
    """Write the run's manifest, or check that the one there is this config's and was
    written with this pyCIAM."""
    path = paths.manifest
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{socket.gethostname()}.{os.getpid()}")
        tmp.write_text(json.dumps(describe(config, paths), indent=2) + "\n")
        # the first of several processes starting at once wins; the rest check against it
        with contextlib.suppress(FileExistsError):
            os.link(tmp, path)
        tmp.unlink()
    found = json.loads(path.read_text())
    if found["config_hash"] != config.hash:
        raise ConfigError(
            f"{paths.run} holds a run with config hash {found['config_hash'][:12]}, "
            f"not {config.hash[:12]}; give another --run-id"
        )
    # a manifest written before it recorded pyCIAM, or where none is installed, has none
    theirs, mine = found.get("engine", {}).get("commit"), (engine() or {}).get("commit")
    if theirs and mine and theirs != mine:
        raise ConfigError(
            f"{paths.run} holds a run of pyCIAM at {theirs[:7]}, and the one installed here "
            f"is at {mine[:7]}: this image or environment is another engine's"
        )
    return found


@contextlib.contextmanager
def record(paths, step, command):
    """Write one file for this execution of a step: when, where, with which code, and how
    it ended. The caller sets outcome in the dict it is given, and what its tasks took."""
    entry = {
        "step": step.name,
        "command": list(command),
        "started": now(),
        "host": socket.gethostname(),
        "machine": machine(),
        "slurm": {name: os.environ[name] for name in SLURM if name in os.environ},
        "code": code(),
        "engine": engine(),
        "image": image(),
        "outcome": "failed",
    }
    t0 = time.time()
    try:
        yield entry
    finally:
        entry["finished"], entry["seconds"] = now(), round(time.time() - t0, 1)
        # of the process that used most, when the tasks ran in several
        entry["peak_rss_mb"] = max(entry.get("peak_rss_mb", 0), peak_rss())
        folder = paths.records / step.kind / (step.key or "_")
        folder.mkdir(parents=True, exist_ok=True)
        stamp = entry["started"].replace(":", "").replace("-", "")
        name = f"{stamp}-{entry['host']}-{os.getpid()}"
        for n in itertools.count():
            with contextlib.suppress(FileExistsError):
                with open(folder / f"{name}-{n}.json", "x") as f:
                    f.write(json.dumps(entry, indent=2) + "\n")
                break
