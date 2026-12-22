"""The steps of a run.

A store step writes a whole store at once. A task step fills template stores in tasks of
whole chunks, so a chunk that exists is a finished one and the unfinished tasks can be
read from the chunk files.
"""

import concurrent.futures
import multiprocessing
import statistics
import sys
import time
import traceback
import warnings
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd
import xarray as xr

from pyciam_hpc import manifest, probe, zarrio
from pyciam_hpc.config import ConfigError


class StepError(RuntimeError):
    pass


@dataclass(frozen=True)
class Target:
    """An array a task step fills: each task writes the chunks of its region within select."""

    store: Path
    name: str
    select: MappingProxyType = MappingProxyType({})


class StoreStep:
    """A step that writes one store, which exists only when it is whole."""

    def __init__(self, config, paths, step):
        self.config, self.paths, self.step = config, paths, step
        (self.store,) = step.writes.values()

    def dataset(self):
        raise NotImplementedError

    def done(self):
        return self.store.exists()

    def run(self, overwrite=False):
        zarrio.write_store(self.dataset(), self.store, overwrite)


class TaskStep:
    """A step that fills stores task by task.

    Subclasses give templates(), the stores to create as {path: dataset}; grid(), the
    tasks; targets(), the arrays a task writes; and run(task).
    """

    def __init__(self, config, paths, step):
        self.config, self.paths, self.step = config, paths, step

    def templates(self):
        return {}

    def prepare(self, overwrite=False):
        """Write the template stores that do not exist yet."""
        for path, ds in self.templates().items():
            if overwrite or not Path(path).exists():
                zarrio.write_template(ds, path, overwrite)

    def unfinished(self, tasks=None):
        """The tasks with a chunk missing: of all tasks from a listing of the stores, or
        of the given ones by asking for each of their chunk files."""
        grid, targets = self.grid(), self.targets()
        if tasks is None:
            return grid.unfinished(*(probe.probe(t.store, t.name, t.select) for t in targets))
        arrays = [(probe.read_array(t.store, t.name), t.select) for t in targets]
        return [
            task
            for task in tasks
            if any(probe.absent(array, {**select, **task.region}) for array, select in arrays)
        ]

    def weight(self, task):
        """How long a task takes, in tasks of the length the site's task_seconds gives."""
        return 1

    def size(self, task):
        """What a task holds in memory on top of the site's mem, in units of its task_mem."""
        return 0

    def shard(self, k, n):
        """The unfinished tasks of shard k of n."""
        return self.unfinished(self.grid().shard(k, n))


def run_tasks(step, tasks, log=print, workers=1, make=None, report=None):
    """Run tasks, reporting each: one after another in this process, or `workers` at a
    time, each in a process of its own with the runner make() gives it. A failed task
    does not stop the rest; the failures are raised together at the end. report, a dict,
    receives what the tasks took.
    """
    if workers > 1 and make is None:
        raise ValueError("tasks in processes of their own need make, which builds a runner")
    workers = max(1, min(workers, len(tasks)))
    results = _pool(make, tasks, workers) if workers > 1 else _serial(step, tasks)
    failed, seconds, peaks, finished = [], [], [manifest.peak_rss()], []
    started = time.time()
    for done, (task, outcome, took, peak, trace) in enumerate(results, 1):
        seconds.append(took)
        peaks.append(peak)
        if outcome == "done":
            finished.append(list(task.index))
        else:
            failed.append(list(task.index))
            if len(failed) <= 2 and trace:
                print(trace, file=sys.stderr)
        elapsed = time.time() - started
        left = elapsed / done * (len(tasks) - done)
        log(
            f"{done}/{len(tasks)} task {task.index} {outcome} in {took:.0f} s, {peak} MB"
            f" | {elapsed / 60:.1f} min, about {left / 60:.0f} min left"
        )
    if report is not None:
        report["workers"] = workers
        report["tasks"] = {"done": finished, "failed": failed}
        if seconds:
            report["task_seconds"] = {
                "median": round(statistics.median(seconds), 1),
                "max": round(max(seconds), 1),
            }
        report["peak_rss_mb"] = max(peaks)
    if failed:
        raise StepError(f"{step.step.name}: {len(failed)} of {len(tasks)} tasks failed")


def _attempt(step, task):
    """One task: its outcome, its seconds, the process's peak memory so far in MB and,
    when it failed, the traceback."""
    t0 = time.time()
    try:
        step.run(task)
        outcome, trace = "done", None
    except Exception as e:
        outcome = f"failed: {type(e).__name__}: {str(e)[:300]}"
        trace = traceback.format_exc()
    return outcome, time.time() - t0, manifest.peak_rss(), trace


def _serial(step, tasks):
    with zarrio.write_empty_chunks(), warnings.catch_warnings():
        # the pinned pyCIAM raises them on every task
        warnings.filterwarnings("ignore", category=FutureWarning, module="pyCIAM")
        for task in tasks:
            yield task, *_attempt(step, task)


_RUNNER = None


def _start(make):
    """In a pool process: its own runner, and what _serial sets while tasks run."""
    global _RUNNER
    zarrio.write_empty_chunks()
    warnings.filterwarnings("ignore", category=FutureWarning, module="pyCIAM")
    _RUNNER = make()


def _run(index):
    return _attempt(_RUNNER, _RUNNER.grid().task(index))


def _pool(make, tasks, workers):
    """Tasks as processes finish them, each process running one at a time."""
    # spawned, not forked: a fork would copy zarr's event loop without the thread that runs it
    context = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(workers, context, _start, (make,)) as pool:
        futures = {pool.submit(_run, task.index): task for task in tasks}
        for future in concurrent.futures.as_completed(futures):
            try:
                yield futures[future], *future.result()
            # a process that dies, out of memory for one, takes the pool's other tasks with it
            except BrokenProcessPool as e:
                yield futures[future], f"failed: {type(e).__name__}: {str(e)[:300]}", 0.0, 0, None


def in_turn(values, axis):
    """The sum along an axis, each value added to the sum of those before it. A float32 sum
    depends on the order of its terms, and this order is the same with any library or CPU."""
    return np.take(np.add.accumulate(values, axis=axis), -1, axis=axis)


def whole(store, *names):
    """Refuse a store with a chunk of these arrays missing: read, it would pass for the
    fill value."""
    for name in names:
        if not (Path(store) / name).exists():
            raise StepError(f"{store} has no {name}")
        missing = probe.probe(store, name).missing
        if missing:
            raise StepError(f"{store}: {len(missing)} chunks of {name} are not written")


def params(config):
    """pyCIAM's parameters as the series its functions take."""
    return pd.Series(dict(config.params))


def samples(config, slr):
    """The SLR samples of the run: the store's, or the subset's first ones."""
    values = xr.open_zarr(str(slr), chunks=None)[config.grid.mc_dim].values
    return values[: config.subset.samples] if config.subset.samples else values


def scenarios(config, slr):
    """The scenarios pyCIAM computes: no climate change, then the SLR store's."""
    store = xr.open_zarr(str(slr), chunks=None)
    return [f"ncc_{config.slr.name}", *zarrio.strings(store.scenario.values)]


def pairs(scenarios, samples, mc_dim):
    """Each scenario with each sample: the trajectories pyCIAM loads, as its filter
    takes them."""
    return pd.MultiIndex.from_product(
        [list(scenarios), sorted(samples)], names=["scenario", mc_dim]
    )


def by_sample(sea, mc_dim):
    """pyCIAM's sea level, which holds one trajectory for each pair of scenario and
    sample, by scenario and by sample."""
    paired = sea.reset_index("scen_mc", drop=True).set_index(scen_mc=["scenario", mc_dim])
    wide = paired.unstack("scen_mc")
    # the samples come as objects when no scenario with climate change is loaded
    return wide.assign_coords({mc_dim: np.asarray(wide[mc_dim].values.tolist())})


def load(config, paths, step):
    """The runner of a step of the plan."""
    from pyciam_hpc.stages import (
        adapt,
        aggregate,
        calc,
        inputs,
        optimize,
        percapita,
        refa,
        refa_median,
        regions,
        slr,
        socioeconomics,
    )

    kinds = {
        "slr": (slr.SiteSeaLevel,),
        "slr-ncc": (slr.NoClimateChange,),
        "socioeconomics": (socioeconomics.PanelStore,),
        "sliiders": (inputs.IRStore,),
        "sliiders-seg": (inputs.SegStore,),
        "refa": (refa.Refa, refa_median.MedianRefa),
        "calc": (calc.Calc,),
        "optimize": (optimize.Optimize,),
        "adapt": (adapt.Adapt,),
        "aggregate": (aggregate.Aggregate, regions.Regions),
        "percapita": (percapita.PerCapita,),
        "combine": (percapita.Combined,),
        "gmsl": (percapita.BinLevels,),
    }
    if step.existing:
        raise ConfigError(f"{step.name} is an existing result and does not run")
    # each stage module names the projects whose stages it holds
    runners = [
        runner
        for runner in kinds.get(step.kind, ())
        if config.stages in sys.modules[runner.__module__].PROJECTS
    ]
    runner = runners[0] if runners else None
    if runner is None:
        raise ConfigError(
            f"{step.name}: the stages of {config.stages} do not produce it; "
            "give it under [existing]"
        )
    for name, path in step.reads.items():
        if path is None:
            raise ConfigError(f"{step.name} reads inputs.{name}, which is not set")
        if not Path(path).exists():
            raise ConfigError(f"{step.name} reads {name}, which does not exist: {path}")
    return runner(config, paths, step)
