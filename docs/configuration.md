# Configuration

```bash
uv run pyciam-hpc plan --site local --project inequality --subset smoke --scenarios fulladapt
uv run pyciam-hpc resolve --site rcc --project inequality --set dollars.output_year=2025
uv run pyciam-hpc plan --site rcc --project inequality --existing refa:income-local=/path/refa.zarr
uv run pyciam-hpc plan --site rcc --project regional-scc --subset smoke-scc --scenarios optimal fixedadapt
```

## Layers

Later layers win:

1. `config/sites/<site>.toml`: roots, read-only paths and, under `[slurm]`, how steps run as jobs.
2. `config/projects/<name>.toml`: engine, scenarios, chunks, dollars, VSL, outputs, inputs, existing results and pyCIAM parameters. A project runs its own stages, or those of the project it names under `stages`.
3. `config/subsets/<name>.toml`, optional: a smaller run.
4. `--scenarios`, `--existing STEP=PATH`, and `--set KEY=VALUE` with VALUE read as TOML.

Unknown keys fail, and `--set` only changes keys the files set.

The hash covers everything but the site and the scenarios, so a run hashes the same on the laptop and the RCC and can gain scenarios. Its first 12 characters are the default run id.

A subset is whole segments, with the first samples or, for a project with trajectories, those of some years and batches of its bin map. Its name is part of the hash. `smoke` and `smoke-scc` run a whole chain in minutes. `stratified` is 304 segments that cover 136 impact regions. `small` is 125 of them, which cover 37, with two batches.

## Scenarios

A scenario is one value per axis, written as an id with defaults left out: `income-global.climate-local.weights-coastal_pop_2014`.

| axis | values |
|---|---|
| income | local, own_2000_2014 (each country's 2000-2014 mean rho), global (one 2000-2014 mean) |
| climate | local, global (global-mean SLR plus local land motion) |
| weights | coastal_pop_2014, national_pop_ssp2_iiasa_2010; only with global income |
| refa | shared (default, from local income), own |
| method | full (default), rescale (storm costs rescaled afterwards; only with own_2000_2014) |

`config/scenarios.toml` names scenarios, per project. `method = rescale` needs a project with trajectories. The national weights are the 2010 population of SSP2 by IIASA, summed to countries: the panel's, or that of `inputs.national_population` where the source is the store.

## Dollars and VSL

`[dollars]` gives the dollar year of the input store and that of the finals. Stage 6 multiplies the costs by the ratio of the two years in `data/gdpdef.csv`, the US GDP implicit price deflator (BEA, FRED series [GDPDEF](https://fred.stlouisfed.org/series/GDPDEF), annual averages). The finals record the year and the factor in their attributes.

`[vsl]` describes the value of a statistical life: `base` in dollars of `base_year`, `scaling` (epa_scaled, iso, popavg, row or fixed) and `elasticity` to income. Only `source = "store"` runs: the stage 2 stores keep the `vsl` of the store they read, which those keys describe.

## Socioeconomics

```toml
[socioeconomics]
source = "panel"
income = ["gdppc_raw", "gdppc"]
dollar_year = 2005
fill = "national"
vsl_over_income = 170.93002372673675
land_2000 = "store"

[inputs]
panel = "{cil}/gcp/outputs_newsocioeconomics/socioeconomics/1.0.0/ir_combined.zarr"
```

```bash
uv run pyciam-hpc plan --site rcc --project regional-scc --set 'socioeconomics.source="store"'
```

`source` says where income and population come from:

- `"panel"`: from `inputs.panel`, a store by SSP, region, model and year with `pop`. The step `socioeconomics` builds the store stage 2 reads from it and `inputs.sliiders_ir`, and the weights of the global rho and stage 7 read its population. A region's income is the first of the `income` variables with a positive value, in dollars of `dollar_year`. A region with none takes its country's (`fill = "national"`), or stays without income and keeps the input store's vsl (`"none"`). The built store lists those regions in its `socioeconomics` attribute.
- `"store"`: stage 2 reads `inputs.sliiders_ir` as it is, and the population is that of `inputs.national_population` and `inputs.population`. A project without the table runs this way.

`land_2000` sets the land and wetland values of 2000 in the store built from the panel, which a rule grows from then on:

| value | land and wetland values of 2000 |
|---|---|
| `"store"` | those of the input store |
| `"income-population"` | those times (the panel's income of 2000 / the store's) ^ 0.945 times (the panel's population of 2000 / the store's) ^ 0.523, in every country |
| `"income-without-pwt"` | those times (the panel's income of 2000 / the store's) ^ 0.945, in the countries the Penn World Table 11.0 lacks (`pwt` in `data/sliiders-countries.csv`) |

The powers are what the rule gives a lasting change in the end: 0.565 / (1 - 0.402) and 0.313 / (1 - 0.402).

## Existing results

```toml
[existing]
"slr" = "{project}/references/inequality/legacy-2026-10/slr/ar6-tlim-1000samples.zarr"
```

A step with an entry does not run: later steps read the store given, and nothing writes to it. Keys are step names as `plan` prints them. `aggregate` takes a table with `final`, `gadmid` and `gadmid_coastal`. Stages 4 and 5 write one store, so an `optimize` entry stands for both.

## Paths

Stage stores go in `<work>/<project>/<run id>/stores`, named by what decides their contents, so scenarios share what they can:

```
slr/climate-<climate>.zarr              stage 1
socioeconomics/sliiders-ir.zarr         stage 2
sliiders/<income>.zarr                  stage 2
sliiders-seg/<refa>.zarr                stage 2
refa/<refa>.zarr                        stage 3
runs/<scenario id>/costs-by-case.zarr   stages 4 and 5
runs/<scenario id>/costs.zarr           stages 4 and 5 as adapt
```

Finals go to `<outputs>/<project>/<run id>/<scenario id>.zarr`, with `_gadmid` and `_gadmid_coastal` views or, for a project with trajectories, `<scenario id>_percapita.zarr`, `percapita.zarr` for all its scenarios and `gmsl.zarr`. Writes outside the work and outputs roots, or under a read-only path, are refused.
