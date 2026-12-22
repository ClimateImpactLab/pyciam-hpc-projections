# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- pyCIAM engine `pyciam-dike-km2`: pyCIAM 1.5.0 with the land under a dike in km2 (ClimateImpactLab/pyCIAM at 9205bec).
- pyciam-dike-km2 image `pyciam-hpc-0.3.0.dev0+g6976f5b-pyciam-dike-km2.sif` in `/project/cil/coastal/pyciam/containers/`, sha256 `e4f807a829e8320f98eda9f74859bf4770fdd4493847b540be5ddbd7fae641aa`.
- `socioeconomics.land_2000`: the land and wetland values of 2000 in the store built from the panel. `"store"`, the default, keeps the input store's. `"income-population"` scales them by the panel's income and population of 2000 over the store's, in every country, and `"income-without-pwt"` by the income alone, in the countries the Penn World Table 11.0 lacks.
- A run the workflow makes keeps its okasa plan and its record in `<run>/okasa/`: the plan of the project's spec with the sizes of its stores, the records as an okasa run set, and, as text, each stage's job and steps with their seconds, memory, job and partition.
- `workflow/Snakefile` makes the runs of `config/runs.toml` with Snakemake, a job for each stage of each run, on the RCC through the profile `workflow/profiles/rcc`. A run names its project, subset, engine and land values of 2000. The command `stage` runs the unfinished steps of a stage in order.
- `subset.batches`: the batches of the bin map a run takes, with the results of stage 7 for those. The subset `small`: 125 segments of `stratified` that cover 37 impact regions, with two batches.
- A run's manifest records its engine with pyCIAM's version and commit, and a run folder refuses a pyCIAM at another commit.
- `notebooks/`: each project on its smoke subset, stage by stage, with what each stage reads and writes, and `run.py`, which runs a notebook in an engine's environment.
- `trajectories.keep = "bins"`: the cost stores and the finals hold of each trajectory only the years a bin of the map reads it in, null elsewhere, and `trajectories.whole` names impact regions kept in every year. Stage 7 gives the same from them. Those stores are compressed with zstd.
- `output.physical`: the adapt task stores, beside the costs, what the costs of the chosen case price, computed from pyCIAM's inputs with its formulas: storm deaths, capital destroyed by storms, people displaced, capital abandoned, land and wetland lost, and the height of the dike or the retreat. Stage 6 adds them to impact regions, in `<scenario id>_physical.zarr` beside each final, and stage 7 gives them by GMSL bin, the storm deaths also for each 100,000 people.

### Changed

- The stages of inequality call pyCIAM 1.5 (`load_ciam_inputs`, `calc_costs`): refA by segment and sample with pyCIAM's own vsl, the costs with one elevation slice at a time, and the least-cost case on the NPV of a segment's regions added up. No project's stages call the engine `inequality`.
- inequality and regional-scc run with the engine `pyciam-dike-km2`, and with pyCIAM 1.5.0 under `--set engine=regional-scc`. `just sync` installs `pyciam-dike-km2`.
- The project decides which stages run: its own, or those of the project its file names under `stages`. An engine's file names under `projects` the projects whose stages call its pyCIAM.
- regional-scc takes its income and population from the panel of ClimateImpactLab/socioeconomics, version 1.0.0 (`socioeconomics.source = "panel"`): `socioeconomics` builds the IR store from it, and the weights of the global rho and stage 7 read its population. `source = "store"` reads the input store as it is, with the population of `inputs.national_population` and `inputs.population`. The table is part of the config hash.

## [0.2.0] - 2026-12-13

On amd, with the subset `stratified` and every trajectory of the bin map, the regional-scc project gives the reference results of optimal, fixedadapt and globaladapt bit for bit: refA of the 304 segments; the per-capita damages of the 136 impact regions the subset covers in full, with the GMSL of each bin; and the costs by impact region of the 12 to 14 regions compared. Two cells of those costs differ, each by one unit in the last place of float32:

- one of fixedadapt, in IR_202941;
- one of globaladapt, in IR_171570, and with it one cell of that scenario's per-capita `delta`.

### Added

- pyCIAM engine `regional-scc`: GitHub pyCIAM 1.5.0, at 057a3d4.
- Project `regional-scc`, with stage 1: local sea level at the site nearest to each segment, from the store of SSP samples.
- Stage 2 with either engine, and `just test-engine` to run the tests with the other one.
- Global rho weighted by national population: weights `national_pop_ssp2_iiasa_2010`, added in float32 one region, then one country, after another.
- Stage 3 with the regional-scc engine: one refA per segment, under the median sea level without climate change. A scenario may have its own refA.
- Projects whose trajectories a GMSL bin map selects, with stages 4 and 5 in one step, `adapt`, in tasks of whole segments. The least-cost case is that of the segment's NPV, its regions added one after another in float32. Config tables added from here on leave the hash of a config that does not set them as it was.
- Scenarios with `income = own_2000_2014` and `method = rescale`, written by the task that computes the costs they start from.
- `debug.segments`: segments whose costs of every case and cost type `adapt` also writes.
- Stage 6 with the regional-scc engine: the regions a run covers in full, their seg_ir added one after another.
- Stage 7: per-capita damages by GMSL bin, and `combine`, the scenarios of a run along `adapt_type`.
- `slr-ncc`: the sea level without climate change, added to the SLR store stage 1 builds.
- Subset `smoke-scc`: two segments that cover an impact region, with the trajectories of two years.
- The manifest records an input that is not there yet as absent, so a run can start before a later step's input arrives.
- `gmsl`: the global mean sea level of each bin, beside the per-capita results.
- `jobs` leaves out a step that only existing results read.
- A job's time follows the weight of its tasks where they differ in length, as those of `adapt` do.
- A job's memory follows the size of its largest task: `task_mem` in the site file, for `adapt` by the regions of a segment.
- Job sizes by project in the site file, with those of regional-scc on the RCC and its image.
- `socioeconomics`: the IR store with its income, population, capital and land values rebuilt from a panel, by the rules the input store follows, for a project with a `[socioeconomics]` table.

### Changed

- The subset of 304 segments is `stratified`. A subset's name is part of the config hash, so a run folder made under another name takes further steps only from the commit that made it.
- Shorter docs. What a version reproduces is listed here, under the version.

### Fixed

- `jobs` says when an array has more elements than its partitions take from a user at a time, and names the steps that may when a chain starts. On the RCC `adapt` has 190 shards, which amd takes.

## [0.1.0] - 2026-12-01

On cil, with its subset of 304 segments, the inequality project gives the reference results bit for bit: the two input stores of stage 2, fulladapt's costs and optimal case, and glocal's final and views on the 136 impact regions the subset covers in full. Three results differ in their last digit:

- refA, in 71 of 304,000 cells, by one unit in the last place.
- fulladapt's NPV, at 4 pairs of seg_ir and sample, each on one of those refA cells, by 3e-16 of its value.
- global's final, in 6 of 117,504,000 cells, by one unit in the last place of float32.

On amd NPV differs in more cells.

### Added

- uv project with every package pinned exactly, and pyCIAM engines as dependency groups (`inequality`: GitLab fork at 93e7435).
- Apptainer image per engine, with build script and image check.
- `just validate`, which fails on any uv warning.
- Layered run configuration, scenarios by axes, and the paths of stages 1 to 6.
- `pyciam-hpc resolve` and `pyciam-hpc plan`.
- Zarr templates and region writes that write every chunk they cover, a probe of unwritten chunks in zarr v2 and v3 stores, and a task grid sharded by chunk column.
- Stages 2 to 6 as steps of a run, from stage 3 on in tasks of whole chunks: `pyciam-hpc run` and `pyciam-hpc probe`.
- Existing results in place of any step; the inequality project takes its SLR stores this way.
- Config options for the dollar year of the store and of the finals, converted with the US GDP implicit price deflator in `data/gdpdef.csv`, and for the VSL.
- A manifest per run folder, and a record of each execution of a step, with the CPU and the instruction sets NumPy uses on it, its tasks, their time and the peak memory.
- `pyciam-hpc jobs`: the steps that can run as SLURM jobs, in waves chained by a gate job.
- `pyciam-hpc run --workers N`: the tasks of a shard N at a time, each in a process with one thread.
- SLURM array elements of several cores, sized by the nodes of their partition.
- A wave's arrays shared among several partitions.
- A subset of 304 whole segments around impact regions of every stratum, with every sample.
- Inequality image `pyciam-hpc-0.1.0.dev0+ge92c6ea-inequality.sif` in `/project/cil/coastal/pyciam/containers/`, sha256 `24fbd254425309df5ec2a7da3d555e897e484316f59844a2681f123e925d7f74`.

### Fixed

- Jobs pass their SLURM ids and partition into the image; with `--cleanenv` alone the execution records had none.
- Jobs no longer take the environment of the shell that submits them.
- A job asks for one partition and its QOS; the RCC refuses a job that names two.
- refA tasks of one segment or one sample, which pyCIAM's `get_refA` does not run alone.
- Stage 6 adds the seg_ir of a region in the order the reference finals were added in; in another order their last digits differed.
- `wall_width2height` is the number earlier runs read from params.json, 1.7000000000000002; with 1.7 the NPV of the protect cases differed in its last digits.
