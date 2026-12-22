"""pyciam-hpc: resolve a run's configuration, show where it reads and writes, and run its
steps, one by one, a stage at a time or as SLURM jobs."""

import argparse
import functools
import json
import sys

from pyciam_hpc import config as cfg
from pyciam_hpc.paths import STAGES, RunPaths, wanted


def _layers(parser):
    parser.add_argument("--site", required=True, help="config/sites/<site>.toml")
    parser.add_argument("--project", required=True, help="config/projects/<name>.toml")
    parser.add_argument("--subset", help="config/subsets/<name>.toml")
    parser.add_argument("--scenarios", nargs="+", metavar="NAME", help="names or ids")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        dest="overrides",
        help="override one key the config files set, e.g. chunks.sample=50",
    )
    parser.add_argument(
        "--existing",
        action="append",
        default=[],
        metavar="STEP=PATH",
        help="use the store at PATH as the result of STEP instead of running it",
    )
    parser.add_argument("--run-id", help="default: the first 12 characters of the config hash")


def _shard(text):
    k, sep, n = text.partition("/")
    if not sep or not k.isdigit() or not n.isdigit() or not int(k) < int(n):
        raise argparse.ArgumentTypeError(f"{text!r} is not K/N with K below N")
    return int(k), int(n)


def _workers(text):
    if not text.isdigit() or int(text) < 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not a positive number")
    return int(text)


def _runner(layers, run_id, name, config_dir):
    """The runner of a step, from what resolves its run: each process of a pool builds
    its own."""
    from pyciam_hpc import stages

    config = cfg.resolve(*layers, config_dir=config_dir)
    paths = RunPaths(config, run_id)
    return stages.load(config, paths, paths.step(name))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pyciam-hpc", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    _layers(commands.add_parser("resolve", help="print the resolved config and its hash"))
    _layers(commands.add_parser("plan", help="print what each stage reads and writes"))
    run = commands.add_parser("run", help="run one step, or one shard of its tasks")
    probe = commands.add_parser("probe", help="count a step's unfinished tasks; exit 1 if any")
    for command in (run, probe):
        _layers(command)
        command.add_argument("step", help="a step name, as plan prints it")
    run.add_argument("--template", action="store_true", help="write the empty store and stop")
    run.add_argument("--shard", type=_shard, default=(0, 1), metavar="K/N", help="default: 0/1")
    run.add_argument("--overwrite", action="store_true", help="start the step's stores again")
    stage = commands.add_parser("stage", help="run the unfinished steps of one stage, in order")
    _layers(stage)
    stage.add_argument("stage", type=int, choices=sorted(STAGES), help="its number, as plan prints")
    for command in (run, stage):
        command.add_argument(
            "--workers", type=_workers, default=1, metavar="N", help="tasks at once, a process each"
        )
    jobs = commands.add_parser("jobs", help="write the SLURM jobs of the steps that can run now")
    _layers(jobs)
    jobs.add_argument(
        "--partition", metavar="NAMES", help="one or several, a,b; default: the site's first"
    )
    jobs.add_argument("--chain", metavar="ID", help="continue a chain; its gate jobs pass this")
    args = parser.parse_args(argv)

    layers = (args.site, args.project, args.subset, args.overrides, args.scenarios, args.existing)
    try:
        config = cfg.resolve(*layers)
        paths = RunPaths(config, args.run_id or config.hash[:12])
        steps = paths.plan()
        if args.command == "jobs":
            from pyciam_hpc import manifest, slurm

            manifest.ensure(config, paths)
            try:
                slurm.write_wave(
                    config, paths, _layer_argv(args, config, paths), args.partition, args.chain
                )
            except slurm.Stopped as e:
                print(f"pyciam-hpc: {e}", file=sys.stderr)
                return 1
            return 0
        if args.command == "probe":
            from pyciam_hpc import stages

            return _step(args, stages, stages.load(config, paths, paths.step(args.step)))
        if args.command == "run":
            return _run(args, config, paths, layers, args.step, argv)
        if args.command == "stage":
            # each step as `run` runs it whole; the first that does not finish stops the stage
            made = wanted(steps)
            whole = argparse.Namespace(
                command="run", template=False, shard=(0, 1), overwrite=False, workers=args.workers
            )
            for step in steps:
                if step.stage == args.stage and step.name in made:
                    code = _run(whole, config, paths, layers, step.name, argv)
                    if code:
                        return code
            return 0
    except cfg.ConfigError as e:
        print(f"pyciam-hpc: {e}", file=sys.stderr)
        return 2

    if args.command == "resolve":
        print(
            json.dumps({"hash": config.hash, "run": str(paths.run), **config.to_dict()}, indent=2)
        )
        return 0
    print(f"run {paths.run}\noutputs {paths.outputs}")
    for step in steps:
        print(f"\nstage {step.stage} {STAGES[step.stage]}: {step.name}")
        for name, path in step.reads.items():
            print(f"  reads  {name}: {path or f'inputs.{name} is not set'}")
        for name, path in step.writes.items():
            print(f"  {'exists' if step.existing else 'writes'} {name}: {path}")
    return 0


def _run(args, config, paths, layers, name, argv):
    """Run a step, or its part, and leave the record of it."""
    from pyciam_hpc import manifest, stages

    step = stages.load(config, paths, paths.step(name))
    manifest.ensure(config, paths)
    make = functools.partial(_runner, layers, paths.run.name, name, cfg.CONFIG_DIR)
    with manifest.record(paths, step.step, argv or sys.argv[1:]) as entry:
        code = _step(args, stages, step, make, entry)
        entry["outcome"] = {0: "done", 1: "tasks failed"}.get(code, "refused")
    return code


def _layer_argv(args, config, paths):
    """The arguments that resolve this run again, in a job."""
    argv = ["--site", args.site, "--project", args.project]
    if args.subset:
        argv += ["--subset", args.subset]
    argv += ["--scenarios", *(scenario.id for scenario in config.scenarios)]
    for flag, values in (("--set", args.overrides), ("--existing", args.existing)):
        for value in values:
            argv += [flag, value]
    return [*argv, "--run-id", paths.run.name]


def _step(args, stages, step, make=None, entry=None):
    name = step.step.name
    if isinstance(step, stages.StoreStep):
        if args.command == "probe":
            print(f"{name}: {'written' if step.done() else 'not written'}")
            return 0 if step.done() else 1
        if step.done() and not args.overwrite:
            print(f"{name}: {step.store} exists")
            return 0
        step.run(args.overwrite)
        print(f"{name}: wrote {step.store}")
        return 0

    if args.command == "probe":
        unfinished, total = step.unfinished(), len(step.grid())
        print(f"{name}: {len(unfinished)} of {total} tasks unfinished")
        return 1 if unfinished else 0
    k, n = args.shard
    missing = [str(path) for path in step.templates() if not path.exists()]
    # the elements of an array would each write the stores, and each start them again
    if not args.template and (args.overwrite or (missing and n > 1)):
        print(f"pyciam-hpc: {name}: write its stores first, with --template", file=sys.stderr)
        return 2
    step.prepare(args.overwrite)
    if args.template:
        print(f"{name}: stores ready")
        return 0
    tasks = step.shard(k, n)
    print(f"{name}: shard {k}/{n}, {len(tasks)} unfinished tasks")
    try:
        stages.run_tasks(step, tasks, workers=args.workers, make=make, report=entry)
    except stages.StepError as e:
        print(f"pyciam-hpc: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
