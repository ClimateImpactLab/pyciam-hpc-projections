"""SLURM jobs for the steps of a run, in waves that a gate job chains.

A wave holds the steps whose inputs are finished: a job for a store step, an array for a
task step, each element running its shard's tasks a few at a time in processes of their
own. Its gate runs when the wave's jobs end, writes the next wave and submits it, until
every step is finished or one is still unfinished after its rounds. sbatch runs outside
the image, so the package writes the scripts and a shell script submits them.

A job runs in one partition, with that partition's QOS. When a run names several, the
first takes the single jobs and the elements of the wave's arrays are shared among them.
"""

import collections
import dataclasses
import datetime
import math
import shlex
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType

from pyciam_hpc import manifest, runs, stages
from pyciam_hpc.config import ConfigError
from pyciam_hpc.paths import RUN_ID, Step, wanted

# a job asks for MARGIN times its tasks' time, plus OVERHEAD seconds to start
MARGIN, OVERHEAD = 2, 600


class Stopped(RuntimeError):
    """Steps are unfinished and none of them can be submitted."""


@dataclass(frozen=True)
class Work:
    """What is left of a step: its unfinished tasks, the elements of its array of n shards
    that own them, and the most tasks one element has. A store step is one task. Where
    tasks differ in length, load is the most the tasks of one element weigh together and
    heaviest the most one task does; where they differ in size, largest is the most one
    holds."""

    step: Step
    left: int
    total: int
    elements: tuple[int, ...] = ()
    n: int = 1
    tasks: int = 1
    stores: bool = False
    load: float = 1
    heaviest: float = 1
    largest: float = 0

    def length(self, cpus):
        """The time of an element whose tasks run `cpus` at once, in tasks of weight one:
        no less than its heaviest task takes alone."""
        return max(math.ceil(self.heaviest), math.ceil(self.load / cpus))

    @property
    def file(self):
        return self.step.name.replace(":", "_")


def survey(config, paths):
    """The unfinished steps that can run now, and the names of those waiting for them."""
    jobs = _settings(config).jobs
    plan = paths.plan()
    made = wanted(plan)
    writer, finished, ready, waiting = {}, set(), [], []
    for step in plan:
        needs = {writer[path] for path in step.reads.values() if path in writer}
        # after its needs: stage 5 reads the store it writes, which stage 4 wrote before
        writer.update(dict.fromkeys(step.writes.values(), step.name))
        if step.existing or step.name not in made:
            finished.add(step.name)
        elif not needs <= finished:
            waiting.append(step.name)
        else:
            if step.kind not in jobs:
                raise ConfigError(f"site.slurm.jobs has no {step.kind}")
            work = _work(stages.load(config, paths, step), jobs[step.kind].shards)
            if work:
                ready.append(work)
            else:
                finished.add(step.name)
    return ready, waiting


def _work(runner, shards):
    step = runner.step
    if isinstance(runner, stages.StoreStep):
        return None if runner.done() else Work(step, 1, 1)
    grid = runner.grid()
    # what the step lays out before its tasks: its stores, or its part of another step's
    stores = not all(Path(path).exists() for path in (*step.writes.values(), *runner.templates()))
    left = grid.tasks() if stores else runner.unfinished()
    if not left:
        return None
    n = min(shards, grid.columns)
    owners, load, heaviest, largest = collections.Counter(), collections.Counter(), 0, 0
    for task in left:
        owner, weight = grid.owner(task, n), runner.weight(task)
        owners[owner] += 1
        load[owner] += weight
        heaviest = max(heaviest, weight)
        largest = max(largest, runner.size(task))
    return Work(
        step,
        len(left),
        len(grid),
        tuple(sorted(owners)),
        n,
        max(owners.values()),
        stores,
        max(load.values()),
        heaviest,
        largest,
    )


def write_wave(config, paths, layers, partition=None, chain=None, log=print):
    """Write the next wave of a chain, a new one if none is given, and return the script
    that submits it; None when every step is finished. partition names one, or several
    as a,b."""
    slurm = _settings(config)
    names = list(dict.fromkeys((partition or next(iter(slurm.partitions))).split(",")))
    for name in names:
        if name not in slurm.partitions:
            raise ConfigError(f"partition {name!r} is not one of {', '.join(slurm.partitions)}")
    chain = chain or datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")
    if not RUN_ID.fullmatch(chain):
        raise ConfigError(f"chain {chain!r}: letters, digits, '.', '_' and '-' only")
    folder = paths.slurm / chain
    waves = sorted(folder.glob("wave-*"))

    ready, waiting = survey(config, paths)
    if not ready and not waiting:
        log("every step is finished")
        return None
    plan = paths.plan()
    spared = [s.name for s in plan if not s.existing and s.name not in wanted(plan)]
    spent = [w for w in ready if sum(_submitted(d, w, slurm) for d in waves) >= slurm.rounds]
    if spent:
        lines = [f"{w.step.name}: {w.left} of {w.total} tasks unfinished" for w in spent]
        raise Stopped(
            f"unfinished after {slurm.rounds} rounds, see {paths.logs / chain}:\n  "
            + "\n  ".join(lines)
        )

    # every script before any is written: a wave that cannot be placed leaves nothing
    render = _Render(config, paths, slurm, names, chain, layers)
    room = _Room(slurm, names)
    wave = folder / f"wave-{len(waves) + 1:02d}"
    gate = render.gate(folder, len(waves) + 1, room.single("gate", slurm.jobs["gate"]))
    scripts, lines = {}, [f"chain {chain}, wave {len(waves) + 1}, partition {','.join(names)}:"]
    submit = ["#!/bin/bash", "set -euo pipefail", f"cd {shlex.quote(str(wave))}", "ids=()"]
    for work in ready:
        job = fitted(slurm.jobs[work.step.kind], work)
        name, after = shlex.quote(work.step.name), ""
        if work.stores:
            part = room.single(f"{work.step.name} stores", slurm.jobs["stores"])
            scripts[f"{work.file}.stores.sbatch"] = render.step(work, part, stores=True)
            submit += [_sbatch(f"{work.file}.stores.sbatch", f"{name} stores") + "; stores=$id"]
            after = "--dependency=afterok:$stores --kill-on-invalid-dep=yes "
        cpus = render.cpus(work)
        if work.elements:
            parts = room.share(work.step.name, work.elements, job, cpus, work.length(cpus))
        else:
            parts = [(room.single(work.step.name, job), ())]
        for part, elements in parts:
            # a step's one script keeps its name; the scripts of a split array say where
            script = f"{work.file}.sbatch" if len(parts) == 1 else f"{work.file}.{part}.sbatch"
            scripts[script] = render.step(work, part, elements, room.at_once(part, cpus, job.mem))
            submit += [_sbatch(f"{after}{script}", name if len(parts) == 1 else f"{name} {part}")]
        size = f"{len(work.elements)} of {work.n} shards" if work.elements else "1 job"
        size += f" of {cpus} cores" if cpus > 1 else ""
        if len(names) > 1 and work.elements:
            size += ": " + ", ".join(f"{len(elements)} on {part}" for part, elements in parts)
        lines.append(f"  {work.step.name}: {work.left} of {work.total} tasks, {size}")
    submit += [_sbatch('--dependency=afterany:$(IFS=:; echo "${ids[*]}") gate.sbatch', "gate")]

    wave.mkdir(parents=True)
    (paths.logs / chain).mkdir(parents=True, exist_ok=True)
    for script, text in {**scripts, "gate.sbatch": gate}.items():
        (wave / script).write_text(text)
    (wave / "submit.sh").write_text("\n".join(submit) + "\n")
    if waiting:
        lines.append(f"waiting: {', '.join(waiting)}")
    lines += _crowded(plan, waiting, slurm, names)
    if spared:
        lines.append(f"not made, only existing results read them: {', '.join(spared)}")
    for line in [*lines, f"submit with:\n  bash {wave / 'submit.sh'}"]:
        log(line)
    return wave / "submit.sh"


def _crowded(plan, waiting, slurm, names):
    """Lines for a wave's listing: the waiting steps whose array, with its stores job and
    the gate, may be more jobs than a user may have in the partitions. How many of a
    step's shards have tasks is known when it is ready, and it is refused then."""
    limits = [slurm.partitions[name].jobs for name in names]
    if not all(limits):
        return []
    kinds = {step.name: step.kind for step in plan}
    return [
        f"note: {name} may be an array of {slurm.jobs[kinds[name]].shards} elements, each a "
        f"job, and a user may have {sum(limits)} submitted at a time in {', '.join(names)}"
        for name in waiting
        if kinds[name] in slurm.jobs and slurm.jobs[kinds[name]].shards + 2 > sum(limits)
    ]


def _settings(config):
    """The site's SLURM settings, its jobs as the config's project takes them."""
    slurm = config.site.slurm
    if slurm is None:
        raise ConfigError(f"sites/{config.site.name}.toml has no [slurm]")
    jobs = {**slurm.jobs, **slurm.projects.get(config.project, {})}
    return dataclasses.replace(slurm, jobs=MappingProxyType(jobs))


def _submitted(wave, work, slurm):
    """Whether a wave holds a script of a step's jobs, in one array or one per partition."""
    names = [f"{work.file}.sbatch", *(f"{work.file}.{part}.sbatch" for part in slurm.partitions)]
    return any((wave / name).exists() for name in names)


def _sbatch(arguments, label):
    """Submit, keep the id for the gate, and list it in the wave's jobs.txt."""
    return (
        f"id=$(sbatch --parsable {arguments}); id=${{id%%;*}}; "
        f'ids+=("$id"); echo "$id" {label} | tee -a jobs.txt'
    )


def memory(mem, cpus):
    """The memory of a job whose processes, one per core, each take mem."""
    return f"{int(mem[:-1]) * cpus}{mem[-1]}"


def megabytes(mem):
    return int(mem[:-1]) * (1024 if mem[-1] == "G" else 1)


def fitted(job, work):
    """A step's job with the memory of the largest task it has left: mem, and task_mem
    for each unit of that task's size. An array asks for one memory, so every element
    takes that of the largest."""
    if not (job.task_mem and work.largest):
        return job
    more = math.ceil(megabytes(job.task_mem) * work.largest)
    return dataclasses.replace(job, mem=f"{megabytes(job.mem) + more}M", task_mem=None)


def seconds(job, length=1):
    """The time a job asks for, its processes each running `length` tasks of weight one,
    one after another."""
    return OVERHEAD + MARGIN * length * job.task_seconds


def limit(seconds):
    """A time limit as SLURM reads it, in whole minutes."""
    minutes = -(-seconds // 60)
    days, minutes = divmod(minutes, 24 * 60)
    return f"{days}-{minutes // 60:02d}:{minutes % 60:02d}:00"


def ranges(elements):
    """Array elements as SLURM lists them: 0-3,7,9-10."""
    out, start, last = [], None, None
    for i in [*sorted(elements), None]:
        if start is not None and i != last + 1:
            out.append(str(start) if start == last else f"{start}-{last}")
            start = None
        if start is None:
            start = i
        last = i
    return ",".join(out)


class _Room:
    """What the partitions of a wave take: jobs that fit their nodes and time limit, as
    many as a user may have submitted, and array elements by the rounds they would wait."""

    def __init__(self, slurm, names):
        self.partitions = {name: slurm.partitions[name] for name in names}
        self.jobs = {name: part.jobs or math.inf for name, part in self.partitions.items()}
        # how many times over the elements placed so far fill each partition's nodes
        self.rounds = dict.fromkeys(names, Fraction(0))

    def at_once(self, name, cpus, mem):
        """The jobs of `cpus` processes of mem each that a partition's nodes run at once."""
        part = self.partitions[name]
        per_node = megabytes(part.node_mem) // (cpus * megabytes(mem))
        return part.nodes * min(part.node_cores // cpus, per_node)

    def _fit(self, name, job, cpus, length):
        """at_once, or 0 for a partition whose nodes or hours do not take the job."""
        within = seconds(job, length) <= self.partitions[name].hours * 3600
        return self.at_once(name, cpus, job.mem) if within else 0

    def _open(self, name, job, cpus, length):
        """_fit, or 0 for a partition that takes no more jobs."""
        return self._fit(name, job, cpus, length) if self.jobs[name] >= 1 else 0

    def _refuse(self, label, job, cpus, length, elements=0):
        """Why no partition takes a job, or an array of so many elements."""
        fit = [name for name in self.partitions if self._fit(name, job, cpus, length)]
        if not fit:
            return ConfigError(
                f"{label}: a job of {cpus} cores, {memory(job.mem, cpus)} and "
                f"{limit(seconds(job, length))} fits no node or time limit of "
                f"{', '.join(self.partitions)}"
            )
        # the nodes and hours take it: what is short is the jobs a user may have there
        most = sum(self.partitions[name].jobs for name in fit)
        room = int(sum(self.jobs[name] for name in fit))
        where = f"{', '.join(fit)}, where a user may have {most} submitted at a time"
        if not elements:
            return ConfigError(f"{label}: no more jobs fit in {where}")
        fits = f"{room} more fit" if room else "no more fit"
        advice = f"Give the step {room} shards or fewer, or name" if room else "Name"
        return ConfigError(
            f"{label}: an array of {elements} elements, each a job, and {fits} in {where}. "
            f"{advice} another partition as well"
        )

    def single(self, label, job):
        """The partition of a job of one process: the first that takes it."""
        for name in self.partitions:
            if self._open(name, job, 1, 1):
                self.jobs[name] -= 1
                return name
        raise self._refuse(label, job, 1, 1)

    def share(self, label, elements, job, cpus, length):
        """An array's elements by partition, as [(partition, elements)]. Each goes where it
        waits for the fewest rounds of elements, the earlier partition on a tie, so the
        first partitions fill before the others."""
        fit = [name for name in self.partitions if self._fit(name, job, cpus, length)]
        # the whole array or none of it: the elements left out would wait for another wave
        if sum(self.jobs[name] for name in fit) < len(elements):
            raise self._refuse(label, job, cpus, length, len(elements))
        shared = collections.defaultdict(list)
        for element in elements:
            best = None
            for name in fit:
                at_once = self._open(name, job, cpus, length)
                if at_once:
                    rounds = self.rounds[name] + Fraction(1, at_once)
                    if best is None or math.ceil(rounds) < math.ceil(best[1]):
                        best = (name, rounds)
            name, self.rounds[name] = best
            self.jobs[name] -= 1
            shared[name].append(element)
        return [(name, tuple(shared[name])) for name in self.partitions if name in shared]


class _Render:
    """The text of a wave's job scripts."""

    def __init__(self, config, paths, slurm, names, chain, layers):
        self.paths, self.slurm, self.names, self.chain = paths, slurm, names, chain
        self.layers = shlex.join(layers)
        for name in ("gate", "stores"):
            if name not in slurm.jobs:
                raise ConfigError(f"site.slurm.jobs has no {name}")
        self.command = runs.command(config, paths)

    def _script(self, name, job, partition, log, lines, length=1, cpus=1, array=None):
        header = [
            f"--job-name={self.paths.run.name}.{name}",
            f"--account={self.slurm.account}",
            f"--partition={partition}",
            f"--qos={self.slurm.partitions[partition].qos}",
            # not the environment of the shell that submits, which a gate's is in turn
            "--export=NONE",
            "--ntasks=1",
            f"--cpus-per-task={cpus}",
            f"--mem={memory(job.mem, cpus)}",
            f"--time={limit(seconds(job, length))}",
            f"--output={self.paths.logs / self.chain / log}",
        ]
        if array:
            header.append(f"--array={array}")
        return (
            "\n".join(
                [
                    "#!/bin/bash",
                    *(f"#SBATCH {option}" for option in header),
                    "",
                    # before set -u, which module commands do not survive
                    self.slurm.setup,
                    "set -euo pipefail",
                    # the image binds the outputs root, which has to exist
                    f"mkdir -p {shlex.quote(str(self.paths.outputs))}",
                    f"cd {shlex.quote(str(manifest.REPO))}",
                    *lines,
                ]
            )
            + "\n"
        )

    def step(self, work, partition, elements=(), at_once=0, stores=False):
        """The script of a step's job in a partition: the one that writes its stores, the
        job of a store step, or the array of the given elements, at_once at a time."""
        job = fitted(self.slurm.jobs[work.step.kind], work)
        run = f"{self.command} run {self.layers} {shlex.quote(work.step.name)}"
        if stores:
            log, job = f"{work.file}.stores-%j.out", self.slurm.jobs["stores"]
            return self._script("stores", job, partition, log, [f"{run} --template"])
        if not elements:
            return self._script(work.step.kind, job, partition, f"{work.file}-%j.out", [run])
        cpus, array = self.cpus(work), ranges(elements)
        if at_once < len(elements):
            array += f"%{at_once}"
        run += f" --shard ${{SLURM_ARRAY_TASK_ID}}/{work.n}"
        return self._script(
            work.step.kind,
            job,
            partition,
            f"{work.file}-%A_%a.out",
            [f"{run} --workers {cpus}" if cpus > 1 else run],
            work.length(cpus),
            cpus,
            array,
        )

    def cpus(self, work):
        """The cores of each element of a step's array: no more than it has tasks."""
        return min(self.slurm.jobs[work.step.kind].cpus, work.tasks)

    def gate(self, folder, number, partition):
        following = shlex.quote(str(folder / f"wave-{number + 1:02d}" / "submit.sh"))
        again = f"{self.command} jobs {self.layers} --partition {','.join(self.names)}"
        lines = [
            f"{again} --chain {self.chain}",
            f"if [ -f {following} ]; then bash {following}; fi",
        ]
        log = f"gate-{number:02d}-%j.out"
        return self._script("gate", self.slurm.jobs["gate"], partition, log, lines)
