import json
import re
import shlex
import subprocess

import pytest
from conftest import OVERRIDES

from pyciam_hpc import cli, manifest, slurm, stages
from pyciam_hpc import config as cfg
from pyciam_hpc.config import ConfigError

CALC = "calc:income-local.climate-local"
SET_AMD_JOBS = ("--set", "site.slurm.partitions.amd.jobs=1")
AGGREGATE = "aggregate:income-local.climate-local"
ARRAY = re.compile(r"^#SBATCH --array=([\d,-]+)(%\d+)?$", re.MULTILINE)


def jobs(*extra, scenarios=("fulladapt",)):
    argv = ["jobs", "--site", "test", "--project", "inequality", "--scenarios", *scenarios]
    for override in OVERRIDES:
        argv += ["--set", override]
    return cli.main([*argv, "--run-id", "r1", *extra])


def elements(script):
    """The array elements a job script asks for; one None for a job that is no array."""
    match = ARRAY.search(script.read_text())
    if not match:
        return [None]
    out = []
    for part in match.group(1).split(","):
        first, _, last = part.partition("-")
        out += range(int(first), int(last or first) + 1)
    return out


def run_job(script):
    """Run a job script's command in this process, once per array element."""
    (line,) = [x for x in script.read_text().splitlines() if x.startswith("pyciam-hpc ")]
    return [
        cli.main(shlex.split(line.replace("${SLURM_ARRAY_TASK_ID}", str(element)))[1:])
        for element in elements(script)
    ]


def run_wave(submit, skip=()):
    """What sbatch and SLURM do with a wave: its jobs in order, then its gate. Returns the
    gate's exit code and the script of the wave it wrote, if any."""
    wave = submit.parent
    *names, gate = re.findall(r"(\S+\.sbatch)\)", submit.read_text())
    assert gate == "gate.sbatch"
    for name in names:
        if name not in skip:
            assert set(run_job(wave / name)) == {0}, name
    (code,) = run_job(wave / gate)
    following = wave.parent / f"wave-{int(wave.name[-2:]) + 1:02d}" / "submit.sh"
    assert f"if [ -f {following} ]; then bash {following}; fi" in (wave / gate).read_text()
    return code, following if following.exists() else None


def first_wave(paths):
    (submit,) = paths.slurm.glob("*/wave-01/submit.sh")
    return submit


def test_time_limits_and_array_elements():
    # 197 tasks of 54 s, twice over, plus ten minutes
    assert slurm.limit(600 + 2 * 197 * 54) == "0-06:05:00"
    assert slurm.limit(660) == "0-00:11:00"
    assert slurm.limit(3 * 86400 + 61) == "3-00:02:00"
    assert slurm.ranges([9, 0, 1, 2, 3, 7, 10]) == "0-3,7,9-10"
    assert slurm.ranges([5]) == "5"
    assert slurm.memory("3G", 16) == "48G" and slurm.memory("500M", 1) == "500M"


def test_a_wave_holds_the_steps_whose_inputs_are_finished(run, model):
    paths = run(["fulladapt", "glocal"])
    ready, waiting = slurm.survey(paths.config, paths)
    assert [w.step.name for w in ready] == [
        "sliiders:income-global.weights-coastal_pop_2014",
        "sliiders:income-local",
    ]
    assert waiting[:2] == ["sliiders-seg:income-local", "refa:income-local"]
    assert len(waiting) == 8
    assert all((w.left, w.total, w.elements) == (1, 1, ()) for w in ready)


def test_a_step_only_existing_results_read_is_not_made(run, model, capsys, tmp_path):
    # with refA given, the segment store it is computed from is for nothing
    refa = tmp_path / "refa.zarr"
    refa.mkdir()
    paths = run(existing=[f"refa:income-local={refa}"])
    names = [step.name for step in paths.plan()]
    assert "sliiders-seg:income-local" in names
    made = slurm.wanted(paths.plan())
    assert "sliiders-seg:income-local" not in made and "sliiders:income-local" in made
    # a later stage reads the store its own step writes into, which the earlier one made
    assert {f"{kind}:income-local.climate-local" for kind in ("calc", "optimize")} <= made
    ready, waiting = slurm.survey(paths.config, paths)
    assert [w.step.name for w in ready] == ["sliiders:income-local"]
    assert "sliiders-seg:income-local" not in waiting and len(waiting) == 3
    assert slurm.write_wave(paths.config, paths, []) is not None
    assert (
        "not made, only existing results read them: sliiders-seg:income-local\n"
        in capsys.readouterr().out
    )
    # with the costs of stage 5 given, stage 6 needs only the store it reads beside them
    costs = tmp_path / "costs.zarr"
    costs.mkdir()
    later = run(existing=[f"optimize:income-local.climate-local={costs}"])
    assert slurm.wanted(later.plan()) == {
        "sliiders:income-local",
        "aggregate:income-local.climate-local",
    }


def test_a_chain_runs_every_step(run, model, capsys):
    paths = run()
    assert jobs() == 0
    out = capsys.readouterr().out
    assert "wave 1, partition cil:\n  sliiders:income-local: 1 of 1 tasks, 1 job\n" in out
    assert "waiting: sliiders-seg:income-local, refa:income-local, calc:" in out
    submit = first_wave(paths)
    assert out.endswith(f"submit with:\n  bash {submit}\n")
    assert paths.manifest.is_file()

    waves = []
    while submit:
        waves.append({p.name.removesuffix(".sbatch") for p in submit.parent.glob("*.sbatch")})
        code, submit = run_wave(submit)
        assert code == 0
    scenario = "income-local.climate-local"
    assert waves == [
        {"gate", "sliiders_income-local"},
        {"gate", "sliiders-seg_income-local"},
        {"gate", "refa_income-local", "refa_income-local.stores"},
        {"gate", f"calc_{scenario}", f"calc_{scenario}.stores"},
        {"gate", f"optimize_{scenario}"},
        {"gate", f"aggregate_{scenario}", f"aggregate_{scenario}.stores"},
    ]
    assert capsys.readouterr().out.endswith("every step is finished\n")
    assert slurm.survey(paths.config, paths) == ([], [])
    # the last step's element ran its two tasks at once, in two processes
    records = (paths.records / "aggregate" / scenario).glob("*.json")
    stores, entry = sorted((json.loads(p.read_text()) for p in records), key=len)
    assert stores["command"][-1] == "--template" and "workers" not in stores
    assert entry["workers"] == 2 and sorted(entry["tasks"]["done"]) == [[0], [1]]
    # nothing is left to write
    assert jobs() == 0
    assert len(list(paths.slurm.iterdir())) == 1


def test_scripts_ask_for_what_the_site_sets(run, model):
    paths = run()
    for kind in ("sliiders", "sliiders-seg"):
        assert cli.main(["run", *layers(), f"{kind}:income-local"]) == 0
    assert jobs("--partition", "amd", "--chain", "c1") == 0
    wave = paths.slurm / "c1" / "wave-01"
    text = (wave / "refa_income-local.sbatch").read_text()
    assert text.splitlines()[:12] == [
        "#!/bin/bash",
        "#SBATCH --job-name=r1.refa",
        "#SBATCH --account=cil",
        "#SBATCH --partition=amd",
        "#SBATCH --qos=amd-qos",
        "#SBATCH --export=NONE",
        "#SBATCH --ntasks=1",
        "#SBATCH --cpus-per-task=1",
        "#SBATCH --mem=4G",
        # four segments in chunks of two: a column of two tasks for each of the two shards
        f"#SBATCH --time={slurm.limit(600 + 2 * 2 * 120)}",
        f"#SBATCH --output={paths.logs}/c1/refa_income-local-%A_%a.out",
        "#SBATCH --array=0-1",
    ]
    assert text.endswith(" refa:income-local --shard ${SLURM_ARRAY_TASK_ID}/2\n")
    assert f"mkdir -p {paths.outputs}\n" in text
    stores = (wave / "refa_income-local.stores.sbatch").read_text()
    assert "--array" not in stores and stores.endswith(" refa:income-local --template\n")
    assert "#SBATCH --job-name=r1.stores\n#" in stores and "#SBATCH --mem=8G\n" in stores
    assert "#SBATCH --time=0-00:20:00\n" in stores
    gate = (wave / "gate.sbatch").read_text()
    assert "--partition amd --chain c1\n" in gate and "#SBATCH --job-name=r1.gate\n" in gate
    for script in wave.glob("*.sbatch"):
        # one partition and its QOS, and not the environment of the shell, or the gate,
        # that submits the job
        header = "#SBATCH --partition=amd\n#SBATCH --qos=amd-qos\n#SBATCH --export=NONE\n"
        assert header in script.read_text()
    assert (paths.logs / "c1").is_dir()
    for script in wave.iterdir():
        subprocess.run(["bash", "-n", str(script)], check=True)


def test_a_job_asks_for_the_time_of_its_heaviest_element(run, model, monkeypatch):
    work = slurm.Work(None, 5, 5, (0, 1), 2, 3, load=7.5, heaviest=4.2)
    # its tasks one after another; then several at once, but no less than the heaviest
    assert (work.length(1), work.length(2), work.length(4)) == (8, 5, 5)
    paths = run()
    for kind in ("sliiders", "sliiders-seg"):
        assert cli.main(["run", *layers(), f"{kind}:income-local"]) == 0
    # refA has two tasks for each of its two shards; one of them is five tasks long
    heavy = stages.load(paths.config, paths, paths.step("refa:income-local")).grid().tasks()[0]
    monkeypatch.setattr(
        stages.TaskStep, "weight", lambda self, task: 5 if task.index == heavy.index else 1
    )
    assert jobs("--chain", "c1") == 0
    text = (paths.slurm / "c1" / "wave-01" / "refa_income-local.sbatch").read_text()
    assert f"#SBATCH --time={slurm.limit(600 + 2 * 6 * 120)}\n" in text
    both = 'site.slurm.jobs.refa={task_seconds=120, mem="4G", shards=2, cpus=2}'
    assert jobs("--chain", "c2", "--set", both) == 0
    text = (paths.slurm / "c2" / "wave-01" / "refa_income-local.sbatch").read_text()
    assert "#SBATCH --cpus-per-task=2\n" in text
    assert f"#SBATCH --time={slurm.limit(600 + 2 * 5 * 120)}\n" in text


def test_a_job_asks_for_the_memory_of_its_largest_task(run, model, monkeypatch, capsys):
    job = cfg.Job(72, "2G", task_mem="300M")
    assert slurm.fitted(job, slurm.Work(None, 3, 3, largest=10)).mem == "5048M"
    # a step whose tasks hold nothing more, and a site that gives no task_mem
    assert slurm.fitted(job, slurm.Work(None, 3, 3)) == job
    assert slurm.fitted(cfg.Job(72, "2G"), slurm.Work(None, 3, 3, largest=10)).mem == "2G"
    paths = run()
    for kind in ("sliiders", "sliiders-seg"):
        assert cli.main(["run", *layers(), f"{kind}:income-local"]) == 0
    # refA has two tasks for each of its two shards; one of them holds three times more
    large = stages.load(paths.config, paths, paths.step("refa:income-local")).grid().tasks()[0]
    monkeypatch.setattr(
        stages.TaskStep, "size", lambda self, task: 3 if task.index == large.index else 1
    )
    assert jobs("--chain", "c1") == 0
    script = "refa_income-local.sbatch"
    assert "#SBATCH --mem=4G\n" in (paths.slurm / "c1" / "wave-01" / script).read_text()
    # every element asks for it, each of its processes
    more = 'site.slurm.jobs.refa={task_seconds=120, mem="2G", task_mem="300M", shards=2, cpus=2}'
    assert jobs("--chain", "c2", "--set", more) == 0
    text = (paths.slurm / "c2" / "wave-01" / script).read_text()
    assert f"#SBATCH --cpus-per-task=2\n#SBATCH --mem={2 * (2048 + 3 * 300)}M\n" in text
    # and the node runs at once the elements whose memory it holds
    one = 'site.slurm.jobs.refa={task_seconds=120, mem="2G", task_mem="12G", shards=2}'
    assert jobs("--chain", "c3", "--set", one) == 0
    text = (paths.slurm / "c3" / "wave-01" / script).read_text()
    # 38G of the node's 64G
    assert f"#SBATCH --mem={2048 + 3 * 12288}M\n" in text and "#SBATCH --array=0-1%1\n" in text
    capsys.readouterr()
    none = 'site.slurm.jobs.refa={task_seconds=120, mem="2G", task_mem="30G", shards=2}'
    assert jobs("--chain", "c4", "--set", none) == 2
    assert f"a job of 1 cores, {2048 + 3 * 30720}M and" in capsys.readouterr().err


def layers(scenarios=("fulladapt",)):
    argv = ["--site", "test", "--project", "inequality", "--scenarios", *scenarios]
    for override in OVERRIDES:
        argv += ["--set", override]
    return [*argv, "--run-id", "r1"]


def test_submitting_a_wave_chains_its_jobs(run, model, tmp_path, monkeypatch):
    paths = run()
    for kind in ("sliiders", "sliiders-seg"):
        assert cli.main(["run", *layers(), f"{kind}:income-local"]) == 0
    assert jobs("--chain", "c1") == 0
    # an sbatch that numbers the jobs from 101 and keeps what it was asked
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "sbatch").write_text(
        f'#!/bin/bash\necho "$@" >> {tmp_path}/asked\n'
        f'echo "$((100 + $(wc -l < {tmp_path}/asked)));cluster"\n'
    )
    (bin_dir / "sbatch").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{subprocess.os.environ['PATH']}")
    wave = paths.slurm / "c1" / "wave-01"
    subprocess.run(["bash", str(wave / "submit.sh")], check=True, capture_output=True)
    assert (tmp_path / "asked").read_text().splitlines() == [
        "--parsable refa_income-local.stores.sbatch",
        "--parsable --dependency=afterok:101 --kill-on-invalid-dep=yes refa_income-local.sbatch",
        "--parsable --dependency=afterany:101:102 gate.sbatch",
    ]
    assert (wave / "jobs.txt").read_text().splitlines() == [
        "101 refa:income-local stores",
        "102 refa:income-local",
        "103 gate",
    ]


def test_a_gate_submits_the_wave_it_wrote(run, model, tmp_path):
    fake = tmp_path / "fake"
    # a command that passes on what the job has of SLURM's variables, as the rcc site's does
    passed = " ".join(f"${{{name}:+--env {name}=${name}}}" for name in manifest.SLURM[:2])
    paths = run(overrides=[f'site.slurm.command="{fake} {passed}"'])
    following = paths.slurm / "c1" / "wave-02"
    # in place of the package: the next wave, whose submission leaves a mark
    fake.write_text(
        f"#!/bin/bash\nmkdir -p {following}\necho 'echo \"$0\" > {tmp_path}/submitted' "
        f'> {following}/submit.sh\necho "$@" > {tmp_path}/asked\n'
    )
    fake.chmod(0o755)
    slurm.write_wave(paths.config, paths, ["--run-id", "r1"], chain="c1", log=lambda _: None)
    gate = paths.slurm / "c1" / "wave-01" / "gate.sbatch"
    env = {k: v for k, v in subprocess.os.environ.items() if not k.startswith("SLURM_")}
    subprocess.run(["bash", str(gate)], check=True, env={**env, "SLURM_JOB_ID": "77"})
    asked = "--env SLURM_JOB_ID=77 jobs --run-id r1 --partition cil --chain c1\n"
    assert (tmp_path / "asked").read_text() == asked
    assert (tmp_path / "submitted").read_text() == f"{following}/submit.sh\n"
    # a gate that finds nothing more to submit ends well; one that stops fails
    fake.write_text("#!/bin/bash\nexit 0\n")
    (following / "submit.sh").unlink()
    subprocess.run(["bash", str(gate)], check=True)
    fake.write_text("#!/bin/bash\nexit 1\n")
    assert subprocess.run(["bash", str(gate)], check=False).returncode == 1


def test_a_step_is_submitted_again_for_its_unfinished_shards_until_its_rounds(run, model, capsys):
    paths = run()
    assert jobs("--chain", "c1") == 0
    submit = first_wave(paths)
    for _ in range(3):
        code, submit = run_wave(submit)
    # stage 4 has run; one of its chunks is lost
    refa = "refa_income-local.sbatch"
    assert code == 0 and f"{CALC.replace(':', '_')}.sbatch" in submit.read_text()
    (paths.refa(paths.config.scenarios[0]) / "refA" / "0.1").unlink()
    capsys.readouterr()
    assert jobs("--chain", "c2") == 0
    out = capsys.readouterr().out
    # the shard that owns the chunk, and nothing that reads refA
    assert "  refa:income-local: 1 of 4 tasks, 1 of 2 shards\n" in out
    assert f"waiting: {CALC}, optimize:" in out
    wave = paths.slurm / "c2" / "wave-01"
    assert sorted(p.name for p in wave.glob("*.sbatch")) == ["gate.sbatch", refa]
    assert "#SBATCH --array=1\n" in (wave / refa).read_text()
    # its jobs fail twice: the first gate submits it again, the second stops the chain
    code, submit = run_wave(wave / "submit.sh", skip=[refa])
    assert code == 0 and submit == paths.slurm / "c2" / "wave-02" / "submit.sh"
    capsys.readouterr()
    code, submit = run_wave(submit, skip=[refa])
    assert (code, submit) == (1, None)
    err = capsys.readouterr().err
    assert "unfinished after 2 rounds" in err and f"see {paths.logs}/c2" in err
    assert "refa:income-local: 1 of 4 tasks unfinished" in err


def calc_wave(paths, scenarios=("fulladapt",)):
    """Run what comes before stage 4, whose arrays have three shards of two tasks each."""
    for kind in ("sliiders", "sliiders-seg", "refa"):
        for step in [s.name for s in paths.plan() if s.kind == kind and not s.existing]:
            assert cli.main(["run", *layers(scenarios), step]) == 0


def test_an_array_runs_at_once_what_fits_the_nodes_of_its_partition(run, model, capsys):
    paths = run()
    calc_wave(paths)
    script = f"{CALC.replace(':', '_')}.sbatch"
    assert jobs("--chain", "c1") == 0
    # three shards of a core each, on the one node of two cores of cil
    assert "#SBATCH --array=0-2%2\n" in (paths.slurm / "c1" / "wave-01" / script).read_text()
    # elements of two cores: one at a time
    capsys.readouterr()
    assert jobs("--chain", "c2", "--set", "site.slurm.jobs.calc.cpus=2") == 0
    assert f"{CALC}: 6 of 6 tasks, 3 of 3 shards of 2 cores\n" in capsys.readouterr().out
    assert "#SBATCH --array=0-2%1\n" in (paths.slurm / "c2" / "wave-01" / script).read_text()
    # and one at a time when the node's memory holds one
    sets = ('site.slurm.partitions.cil.node_mem="8G"', 'site.slurm.jobs.calc.mem="5G"')
    assert jobs("--chain", "c3", "--set", sets[0], "--set", sets[1]) == 0
    assert "#SBATCH --array=0-2%1\n" in (paths.slurm / "c3" / "wave-01" / script).read_text()


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        # the wave's gate, stores job and three elements
        (
            ["site.slurm.partitions.cil.jobs=4"],
            "an array of 3 elements, each a job, and 2 more fit in cil, where a user may have 4 sub",
        ),
        (["site.slurm.partitions.cil.jobs=4"], "Give the step 2 shards or fewer, or name another"),
        (["site.slurm.partitions.cil.jobs=1"], " stores: no more jobs fit in cil, where a user"),
        (['site.slurm.jobs.calc.mem="100G"'], "a job of 1 cores, 100G and 0-00:14:00 fits no"),
        (
            ["site.slurm.partitions.cil.hours=1", "site.slurm.jobs.calc.task_seconds=3000"],
            "a job of 1 cores, 4G and 0-03:30:00 fits no node or time limit of cil",
        ),
    ],
)
def test_a_wave_stays_within_what_its_partition_takes(run, model, capsys, overrides, message):
    paths = run()
    calc_wave(paths)
    sets = [x for override in overrides for x in ("--set", override)]
    assert jobs("--chain", "c1", *sets) == 2
    err = capsys.readouterr().err
    assert f"pyciam-hpc: {CALC}" in err and message in err
    assert not paths.slurm.exists()


def test_a_wave_names_the_arrays_that_may_not_fit_later(run, model, capsys):
    run()
    # optimize has 500 shards; how many have tasks is known once stage 4 has run
    assert jobs("--chain", "c1", "--partition", "amd") == 0
    out = capsys.readouterr().out
    step = CALC.replace("calc", "optimize")
    assert (
        f"note: {step} may be an array of 500 elements, each a job, and a user may have 6 "
        "submitted at a time in amd\n"
    ) in out
    assert out.count("note: ") == 1
    # cil takes any number
    assert jobs("--chain", "c2") == 0
    assert "note: " not in capsys.readouterr().out


def test_several_partitions_share_the_arrays_of_a_wave(run, model, capsys):
    paths = run(["fulladapt", "glocal"])
    both = ("fulladapt", "glocal")
    calc_wave(paths, both)
    capsys.readouterr()
    assert jobs("--chain", "c1", "--partition", "cil,amd", scenarios=both) == 0
    out = capsys.readouterr().out
    first, second = (f"calc_{s.id}" for s in paths.config.scenarios)
    # cil runs two elements at once and amd four: the first array fills cil and goes on
    # to amd, which also has room for the whole second one
    assert "6 of 6 tasks, 3 of 3 shards: 2 on cil, 1 on amd\n" in out
    assert "6 of 6 tasks, 3 of 3 shards: 3 on amd\n" in out
    wave = paths.slurm / "c1" / "wave-01"
    assert {p.name for p in wave.glob("calc_*.sbatch")} == {
        f"{first}.stores.sbatch",
        f"{first}.cil.sbatch",
        f"{first}.amd.sbatch",
        f"{second}.stores.sbatch",
        f"{second}.sbatch",
    }
    headers = {
        f"{first}.cil.sbatch": ("cil", "cil", "0-1"),
        f"{first}.amd.sbatch": ("amd", "amd-qos", "2"),
        f"{second}.sbatch": ("amd", "amd-qos", "0-2"),
    }
    for name, (partition, qos, array) in headers.items():
        text = (wave / name).read_text()
        assert f"#SBATCH --partition={partition}\n#SBATCH --qos={qos}\n" in text
        assert f"#SBATCH --array={array}\n" in text
    # single jobs go to the first partition, and the gate asks for both again
    for name in ("gate.sbatch", f"{first}.stores.sbatch", f"{second}.stores.sbatch"):
        assert "#SBATCH --partition=cil\n#SBATCH --qos=cil\n" in (wave / name).read_text()
    assert "--partition cil,amd --chain c1\n" in (wave / "gate.sbatch").read_text()
    assert not any("--partition=cil,amd" in p.read_text() for p in wave.glob("*.sbatch"))

    # amd takes one more job: the rest stay on cil
    shared = ("--partition", "cil,amd")
    assert jobs("--chain", "c2", *shared, *SET_AMD_JOBS, scenarios=both) == 0
    assert "3 of 3 shards: 2 on cil, 1 on amd\n" in capsys.readouterr().out
    text = (paths.slurm / "c2" / "wave-01" / f"{second}.sbatch").read_text()
    assert "#SBATCH --partition=cil\n" in text and "#SBATCH --array=0-2%2\n" in text
    # what cil does not take goes to amd, single jobs apart
    sets = ["--set", "site.slurm.partitions.cil.hours=1", "--set"]
    sets += ["site.slurm.jobs.calc.task_seconds=3000"]
    assert jobs("--chain", "c3", *shared, *sets, scenarios=both) == 0
    assert capsys.readouterr().out.count("3 of 3 shards: 3 on amd\n") == 2
    # amd alone does not take the wave: its gate, two stores jobs and six elements
    assert jobs("--chain", "c4", "--partition", "amd", scenarios=both) == 2
    err = capsys.readouterr().err
    assert "an array of 3 elements, each a job, and no more fit in amd, where a user may" in err
    assert "have 6 submitted at a time. Name another partition as well" in err
    assert not (paths.slurm / "c4").exists()


def test_a_split_array_waits_for_its_stores_and_counts_its_rounds(
    run, model, tmp_path, monkeypatch, capsys
):
    paths = run()
    for kind in ("sliiders", "sliiders-seg"):
        assert cli.main(["run", *layers(), f"{kind}:income-local"]) == 0
    # cil runs one element at once, so the second of refA's two goes to amd
    argv = ["--chain", "c1", "--partition", "cil,amd"]
    argv += ["--set", "site.slurm.partitions.cil.node_cores=1"]
    assert jobs(*argv) == 0
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "sbatch").write_text(
        f'#!/bin/bash\necho "$@" >> {tmp_path}/asked\n'
        f'echo "$((100 + $(wc -l < {tmp_path}/asked)));cluster"\n'
    )
    (bin_dir / "sbatch").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{subprocess.os.environ['PATH']}")
    wave = paths.slurm / "c1" / "wave-01"
    subprocess.run(["bash", str(wave / "submit.sh")], check=True, capture_output=True)
    after = "--parsable --dependency=afterok:101 --kill-on-invalid-dep=yes refa_income-local"
    assert (tmp_path / "asked").read_text().splitlines() == [
        "--parsable refa_income-local.stores.sbatch",
        f"{after}.cil.sbatch",
        f"{after}.amd.sbatch",
        "--parsable --dependency=afterany:101:102:103 gate.sbatch",
    ]
    assert (wave / "jobs.txt").read_text().splitlines() == [
        "101 refa:income-local stores",
        "102 refa:income-local cil",
        "103 refa:income-local amd",
        "104 gate",
    ]
    # its jobs do not run: the next wave is its second round, and there is no third
    assert jobs(*argv) == 0
    capsys.readouterr()
    assert jobs(*argv) == 1
    assert "unfinished after 2 rounds" in capsys.readouterr().err


def test_a_chain_on_several_partitions_runs_every_step(run, model, capsys):
    paths = run()
    argv = ["--partition", "cil,amd", "--set", "site.slurm.partitions.cil.node_cores=1"]
    assert jobs(*argv) == 0
    submit, split = first_wave(paths), set()
    while submit:
        split |= {p.name.removesuffix(".amd.sbatch") for p in submit.parent.glob("*.amd.sbatch")}
        code, submit = run_wave(submit)
        assert code == 0
    assert capsys.readouterr().out.endswith("every step is finished\n")
    assert split == {
        "refa_income-local",
        CALC.replace(":", "_"),
        CALC.replace("calc:", "optimize_"),
    }


def test_an_element_runs_as_many_tasks_at_once_as_it_has_cores(run, model):
    paths = run()
    for kind in ("sliiders", "sliiders-seg", "refa", "calc", "optimize"):
        for step in [s.name for s in paths.plan() if s.kind == kind]:
            assert cli.main(["run", *layers(), step]) == 0
    assert jobs("--chain", "c1") == 0
    wave = paths.slurm / "c1" / "wave-01"
    text = (wave / f"{AGGREGATE.replace(':', '_')}.sbatch").read_text()
    # one shard of two tasks, both at once: one round of tasks, with memory for each
    assert "#SBATCH --cpus-per-task=2\n#SBATCH --mem=64G\n" in text
    assert f"#SBATCH --time={slurm.limit(600 + 2 * 1 * 900)}\n" in text
    assert text.endswith(f" {AGGREGATE} --shard ${{SLURM_ARRAY_TASK_ID}}/1 --workers 2\n")
    # no more cores than an element has tasks
    (paths.costs_by_case(paths.config.scenarios[0]) / "npv" / "0.0.0.0.0.0").unlink()
    assert jobs("--chain", "c2", "--set", "site.slurm.jobs.calc.cpus=8") == 0
    text = (paths.slurm / "c2" / "wave-01" / f"{CALC.replace(':', '_')}.sbatch").read_text()
    assert "#SBATCH --cpus-per-task=1\n#SBATCH --mem=4G\n" in text and "--workers" not in text


def test_jobs_refuses_what_the_site_does_not_have(run, capsys):
    run()
    assert jobs("--partition", "gpu") == 2
    assert "partition 'gpu' is not one of cil, amd" in capsys.readouterr().err
    assert jobs("--partition", "cil,gpu") == 2
    assert "partition 'gpu' is not one of cil, amd" in capsys.readouterr().err
    assert jobs("--chain", "a/b") == 2
    assert "chain 'a/b'" in capsys.readouterr().err
    paths = run(overrides=['site.slurm.images={other="/x.sif"}'])
    with pytest.raises(ConfigError, match=r"site\.slurm\.images has no pyciam-dike-km2"):
        slurm.write_wave(paths.config, paths, [])
    assert not paths.slurm.exists()
    config = cfg.resolve("local", "inequality")
    assert config.site.slurm is None
    with pytest.raises(ConfigError, match=r"sites/local.toml has no \[slurm\]"):
        slurm.survey(config, None)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ('site.slurm.jobs.calc.mem="4GB"', "mem = '4GB' is not like 4G or 500M"),
        (
            'site.slurm.projects.regional-scc.adapt.task_mem="0M"',
            "adapt.task_mem = '0M' is not like 4G or 500M",
        ),
        ("site.slurm.jobs.calc.shards=0", "task_seconds, shards and cpus must be positive"),
        ("site.slurm.jobs.calc.cpus=0", "task_seconds, shards and cpus must be positive"),
        ("site.slurm.rounds=0", "rounds must be positive"),
        ("site.slurm.partitions.amd.nodes=0", "nodes, node_cores and hours must be positive"),
        ('site.slurm.partitions.amd.qos=""', r"partitions\.amd: qos must not be empty"),
        ('site.slurm.partitions.amd.node_mem="1T"', "node_mem = '1T' is not like 250G"),
        ("site.slurm.partitions={}", "account and partitions must not be empty"),
    ],
)
def test_slurm_settings_are_checked(override, message):
    with pytest.raises(ConfigError, match=message):
        cfg.resolve("rcc", "inequality", overrides=[override])


def test_a_project_takes_its_own_job_sizes():
    regional = cfg.resolve("rcc", "regional-scc")
    sizes = slurm._settings(regional).jobs
    assert (sizes["adapt"].shards, sizes["adapt"].cpus) == (190, 1)
    # an array with its stores job and the gate is within the jobs amd takes from a user
    most = regional.site.slurm.partitions["amd"].jobs
    assert all(job.shards + 2 <= most for job in sizes.values())
    # its memory follows the regions of the largest segment
    assert sizes["adapt"].task_mem and not regional.site.slurm.jobs["calc"].task_mem
    assert sizes["aggregate"].mem == "4G" and {"percapita", "combine", "gmsl"} <= set(sizes)
    # the steps both projects run the same way keep one size
    assert sizes["sliiders"] == regional.site.slurm.jobs["sliiders"]
    other = slurm._settings(cfg.resolve("rcc", "inequality")).jobs
    assert other["aggregate"].mem == "32G" and "adapt" not in other
    assert (sizes["refa"].mem, other["refa"].mem) == ("4G", "2G")
    assert regional.site.slurm.images["regional-scc"].endswith("-regional-scc.sif")
    wrong = "site.slurm.projects.regional-scc.adapt.shards=0"
    with pytest.raises(ConfigError, match=r"projects\.regional-scc\.adapt: task_seconds, shards"):
        cfg.resolve("rcc", "regional-scc", overrides=[wrong])


def test_the_rcc_site_bills_cil_and_has_every_kind_of_job():
    site = cfg.resolve("rcc", "inequality").site.slurm
    assert site.account == "cil"
    # each partition with its own QOS, and no other
    assert {name: part.qos for name, part in site.partitions.items()} == {
        "cil": "cil",
        "amd": "amd",
    }
    assert (site.partitions["amd"].nodes, site.partitions["amd"].jobs) == (20, 200)
    # no more memory than a node has: RealMemory is 257660 MB on cil and 250000 MB on amd
    megabytes = {name: slurm.megabytes(part.node_mem) for name, part in site.partitions.items()}
    assert megabytes["cil"] <= 257660 and megabytes["amd"] <= 250000
    assert sorted(site.jobs) == sorted(
        [
            "gate",
            "stores",
            "socioeconomics",
            "sliiders",
            "sliiders-seg",
            "refa",
            "calc",
            "optimize",
            "aggregate",
        ]
    )
    assert site.command.startswith("apptainer exec --cleanenv --bind {cil}:{cil}:ro,")
    # the image sees the roots a run writes under, wherever a config puts them
    assert ",{work},{outputs} " in site.command
    assert "module load apptainer" in site.setup
    assert "\n" not in site.command and site.command.endswith(" {image} python -u -m pyciam_hpc")
    # --cleanenv would leave the records without them
    for name in manifest.SLURM:
        assert f" ${{{name}:+--env {name}=${name}}} " in site.command
    assert site.images["inequality"].endswith("-inequality.sif")
