# Running steps

```bash
uv run pyciam-hpc plan --site rcc --project inequality --scenarios fulladapt
uv run pyciam-hpc run --site rcc --project inequality sliiders:income-local
uv run pyciam-hpc run --site rcc --project inequality refa:income-local --shard 0/16 --workers 16
uv run pyciam-hpc probe --site rcc --project inequality refa:income-local
uv run pyciam-hpc jobs --site rcc --project inequality --partition cil
```

`plan` lists a run's steps in order. `run` and `probe` take a step name and the same layers as `plan`. `stage` takes a stage's number and runs its unfinished steps in order.

## Steps

| stage | step | project | writes |
|---|---|---|---|
| 1 | `slr` | regional-scc | sea level at the site nearest to each segment, in whole millimetres |
| 1 | `slr-ncc` | regional-scc | the sea level without climate change, in the same store |
| 2 | `socioeconomics` | both | the input store with the income and population of a panel, where `socioeconomics.source` is `"panel"` |
| 2 | `sliiders:<income>` | both | the input store or the built one, with one rho for global income |
| 2 | `sliiders-seg:<refa>` | both | that store collapsed to segments |
| 3 | `refa:<refa>` | both | refA by segment and sample (inequality), or by segment under the median sea level without climate change (regional-scc) |
| 4 | `calc:<scenario id>` | inequality | costs and NPV of the ten cases, for the output years |
| 5 | `optimize:<scenario id>` | inequality | the least-cost case of each segment, in the same store |
| 4, 5 | `adapt:<scenario id>` | regional-scc | the costs without adaptation and of the least-cost case, and the case |
| 6 | `aggregate:<scenario id>` | both | those costs by impact region |
| 7 | `percapita:<scenario id>` | regional-scc | damages per person by GMSL bin |
| 7 | `combine`, `gmsl` | regional-scc | the run's scenarios in one store, and the GMSL of each bin |

The inequality project takes its SLR stores (`slr`, `slr:climate-global`) as existing results, and regional-scc its bin map (`binmap`).

- `slr` keeps the pairs of workflow and scenario that are not interpolated from another scenario. It reads only the chunk files of the run's sites from `inputs.slr_samples`, so a copy of that store needs no others.
- `slr-ncc` is the scenario `slr.no_vlm_scenario` less `inputs.slr_no_vlm`, the same scenario without land motion.
- `socioeconomics` takes from the panel `ypcc`, each country's income with its regions weighed by population; `pop_scale`, its population over that of 2014; `ypc`, each region's income; and `vsl`, a multiple of it. From those: `rho` is ypcc / (ypcc + that of the USA in 2000); land and wetland values grow each year by -0.006 + 0.313 dlog pop + 0.565 dlog ypcc + 0.402 of the growth of the year before, from those of 2000, which `socioeconomics.land_2000` sets; `K_scale` after 2010 is the capital projection of SLIIDERS (Dellink et al. 2017) on that GDP. The numbers by country are in `data/sliiders-countries.csv`. The years before the panel's first, and capital through 2010, are the input store's.
- `refa` of inequality is, for each segment and sample, the first height of the case with the lowest NPV under the sea level without climate change, no adaptation a dollar ahead. It values deaths with pyCIAM's own vsl, so that segment store holds none. `calc` gives pyCIAM one elevation slice at a time, and `optimize` chooses on the NPV of a segment's regions added up, no adaptation a dollar ahead.
- `adapt` runs the trajectories the bin map names: each pair of scenario and sample once, and the sea level without climate change of each of those samples. A task is a whole segment and `trajectories.chunk` trajectories: the case is chosen for the segment, on the float32 NPV of its regions added up, with no adaptation taking a tie. With `trajectories.keep = "bins"` the stores hold of each trajectory the years a bin of the map reads it in, which is what stage 7 reads, and null elsewhere; `trajectories.whole` lists impact regions kept in every year. `output.physical` names what the costs of the chosen case price, stored in `physical.zarr` beside them in the same years: `storm_deaths` and `people_displaced` a year, `storm_capital` and `capital_abandoned` in dollars a year, `land_lost` and `wetland_lost` in km2, and `height`, in metres, of the dike or the retreat. Stage 6 adds them to impact regions in `<scenario id>_physical.zarr` beside the final: the people displaced apart by planned and reactive, the height as `protected_coast` and `retreated_coast` in km and the mean `dike_height`, with the region's `coast_length` and `capital_exposed`. Stage 7 gives each by bin in `<scenario id>_physical_bins.zarr`, as `<name>_histclim` and `<name>_delta`, with the storm deaths also for each 100,000 people.
- The same task writes the scenarios with `method = rescale`: the storm costs times (1 - mean rho 2000-2014) / (1 - rho), and the case chosen again. For the segments in `debug.segments` it also writes every case and cost type, to `runs/<scenario id>/every-case.zarr`.
- `aggregate` adds the seg_ir of a region in float32 in a fixed order, so a subset gives a region it covers in full the sum a full run gives. inequality also writes the gadmid views; regional-scc writes only the regions a run covers in full.
- `percapita`: for each region, year, bin and batch the bin map names a trajectory. `histclim` is the least-cost case's cost under the same sample without climate change, and `delta` the cost under the trajectory less that, both over the region's population: the panel's, or that of `inputs.population` where the source is the store. A region without population is left out; a cell without people or with an empty bin is null.

## Tasks

Stage 2 steps, `combine` and `gmsl` write a whole store, which appears only when complete. The other steps fill their stores in tasks of whole chunks:

| option | effect |
|---|---|
| `--template` | writes the empty stores and stops |
| `--shard K/N` | runs the unfinished tasks of shard K of N; shards share no chunk, so they run at the same time |
| `--workers N` | runs N tasks at once, each in a process with one thread |

With neither `--template` nor `--shard`, a step writes its stores and runs every task.

## Completeness

A task is finished when the chunk files it writes exist. `probe` counts the unfinished tasks and exits 1 if there are any; running a step again runs only those.

A step refuses incomplete inputs:

- stage 1: nulls in the samples it keeps, or a chunk file of its sites that is absent;
- stages 3 and 4 with regional-scc: an SLR store that lacks a chunk of either sea level;
- stage 4: a refA that is not written;
- stage 5: a segment stage 4 has not finished;
- stage 6: null costs.

## Manifest and records

The first `run` or `jobs` writes `manifest.json` in the run folder: the config and its hash, the code version and commit, the engine with pyCIAM's version and commit, the dollar years with the deflator factor, and the size and metadata checksum of each input and existing result. An input that is not there yet is recorded as absent. A run folder keeps one config and one pyCIAM: `run` refuses another hash, and an image or environment whose pyCIAM is at another commit.

Each `run` adds a file under `records/<step>/`: command, times, outcome, SLURM ids, code and pyCIAM commits, image and CPU. For a shard it lists the tasks finished and failed, the median and longest task in seconds (`task_seconds`) and the peak memory of a process (`peak_rss_mb`).

## SLURM

```bash
python -m pyciam_hpc jobs --site rcc --project inequality --scenarios fulladapt
bash <run>/slurm/<chain>/wave-01/submit.sh
python -m pyciam_hpc jobs --site rcc --project inequality --partition cil,amd
```

`jobs` writes job scripts under `<run>/slurm/<chain>/` and prints the command that submits them; the image it runs in has no `sbatch`.

- A wave holds the unfinished steps whose inputs are finished. A step with tasks gets an array with one element per shard, and a job that writes its empty stores if they are missing.
- The wave's last job, the gate, runs when the others end. It writes the next wave and submits it.
- The chain ends when every step is finished, and stops when a step is still unfinished after `rounds` submissions.
- A step that only existing results read is not made.
- One chain at a time per run folder. Each wave folder keeps its scripts and job ids (`jobs.txt`); logs go to `<run>/logs/<chain>/`.
- A job does not take the environment of the shell that submits it (`--export=NONE`), and the package runs in the image with `--cleanenv`.

`--partition` takes one partition or several, as in `cil,amd`; the site's first is the default. A job runs in one partition, with its QOS. With several, the first takes the single jobs, and the elements of an array go to the first partition that runs them at once, so cil fills before amd. `jobs` refuses a wave the partitions do not take; an array element counts as one of the `jobs` a user may have submitted.

The site file sets:

| table | keys |
|---|---|
| `[slurm]` | `account`, `rounds`, `setup` and `command` (how a job runs the package), and the image of each engine |
| `[slurm.partitions]` | per partition, `qos` and what a user's jobs may hold there: `nodes`, `node_cores`, `node_mem`, `hours`, and `jobs` submitted at a time |
| `[slurm.jobs]` | per kind of step: `task_seconds`, `mem`, `shards`, `cpus`, `task_mem` |
| `[slurm.projects.<project>]` | the same, for the steps of one project |

An array element runs `cpus` tasks at once, each in a process with a core and `mem` of its own. A job asks for twice the time of its tasks plus ten minutes. For `adapt`, `task_seconds` is for one region with a thousand trajectories, and `task_mem` is added for each region of the largest segment. The records give the numbers to set these from.

## Snakemake

```bash
uvx --python 3.12 --from snakemake==9.27.2 --with snakemake-executor-plugin-slurm==2.8.0 \
    --with "okasa[data]==1.0.0" snakemake \
    --snakefile workflow/Snakefile --workflow-profile workflow/profiles/rcc \
    --directory /scratch/midway2/$USER/pyciam-hpc/snakemake --dry-run
python -m pyciam_hpc stage --site rcc --project inequality 2 --workers 4
```

`workflow/Snakefile` makes the runs of `config/runs.toml`, with a rule for each stage and a job for each stage of each run. The job runs `pyciam-hpc stage`: the stage's unfinished steps in order, `--workers` tasks at once, each step with its record. It then writes `<run>/snakemake/<stage>.done`, which the next stage waits for.

```toml
site = "rcc"

[defaults.regional-scc]
scenarios = ["optimal", "fixedadapt", "globaladapt"]
partition = "amd"
set = { "trajectories.keep" = "bins" }

[defaults.regional-scc.jobs]
calc = { cpus = 40, mem = "5G", minutes = 180 }

[[run]]
name = "small-dike-km2-income-population"
project = "regional-scc"
subset = "small"
engine = "pyciam-dike-km2"
land_2000 = "income-population"
```

- A run is a run folder of that name under the work root, which `set` may give as `site.roots.work`. It gives `project` and may give `subset`, `scenarios`, `existing` (step and path), `engine`, `land_2000`, any other key of the config under `set`, `partition` and `jobs`. What it does not give comes from `[defaults.<project>]`.
- `jobs` gives the job of each stage its cores, the memory of each core and its minutes. The partition is one of the site's, and the job takes its QOS and the site's account.
- `--config only=NAME,NAME` makes some of the runs, and `--config runs=PATH` reads another file.
- With the profile `workflow/profiles/rcc` the jobs go through Snakemake's SLURM executor plugin. Snakemake runs on a login node until the jobs end and keeps its own files under `--directory`.
- A job writes its log to `<run>/logs/snakemake/` and its seconds and memory to `<run>/snakemake/<stage>.benchmark.tsv`.
- When a run's last stage is finished, `workflow/record.py` writes `<run>/okasa/`, where Snakemake runs:
  - `plan.json` and `plan.txt`: the [okasa](https://github.com/C1587S/okasa) plan of the project's spec (`workflow/specs/`), with the sizes of the stores the run wrote.
  - `check.txt`: those stores against the spec.
  - `runs.json`: the records as an okasa run set.
  - `record.txt`: the run and, stage by stage, what its job took, each step with its seconds, tasks, memory, job and partition, and the stores with their files and size.

`pyciam-hpc jobs` and its waves are apart from this.

## In the image

The package runs from the clone:

```bash
module load apptainer
apptainer exec --cleanenv --bind /project/cil,/scratch/midway3 \
    --env PYTHONPATH=$PWD/src --env PYTHONDONTWRITEBYTECODE=1 $IMG \
    python -m pyciam_hpc run --site rcc --project inequality sliiders:income-local
```

## Last digits

Where results may differ in their last digits:

- NumPy's `pow`, `exp` and `log` differ in the last digit between CPUs with and without AVX-512, so NPV computed on amd differs from cil's in its last digits. Costs are the same unless that decides between two cases of equal NPV.
- SciPy 1.18.0 interpolates sea level between the years of the SLR store as a weighted mean of the two years. Under `y_lo + slope * (x - x_lo)` refA differs by one unit in the last place in a few cells.
- A float32 sum depends on the order of its terms, so the stages add one term after another: `adapt` the NPV of a segment's regions, by which it chooses the case, stage 6 the seg_ir of a region, and stage 2 the regions and then the countries of the national population weights of the global rho.

The CHANGELOG lists what each version reproduces.
