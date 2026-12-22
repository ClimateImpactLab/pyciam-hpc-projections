"""Write a run's okasa plan and its record into the run folder.

    python workflow/record.py RUN_FOLDER SPEC

RUN_FOLDER holds manifest.json, records/ and, when the workflow made the run, the
benchmark of each stage's job under snakemake/. SPEC is the okasa spec of the run's
project, in workflow/specs. It writes RUN_FOLDER/okasa/:

  flow.json    the spec with the sizes of the stores the run wrote
  plan.json    the okasa plan of that spec, and plan.txt, the same as text
  check.txt    okasa's check of each store against the spec
  runs.json    the run's records as an okasa run set
  record.txt   the run, then stage by stage: its job, its steps and its stores

It needs okasa, xarray, zarr and yaml, and reads only metadata.
"""

import csv
import json
import sys
from pathlib import Path

import okasa
import xarray as xr
import yaml
from okasa.provenance import spec_plan


def read(path):
    return json.loads(Path(path).read_text())


def records_of(folder):
    """Every execution of a step, in the order they started."""
    found = [read(path) for path in sorted(folder.glob("records/*/*/*.json"))]
    return sorted(found, key=lambda record: record["started"])


def node_of(step):
    """The spec's name for a step of the CLI: its kind."""
    return step.split(":")[0].replace("-", "_")


def job_of(record):
    slurm = record.get("slurm") or {}
    return slurm.get("SLURM_ARRAY_JOB_ID") or slurm.get("SLURM_JOB_ID")


def stores_of(node, folder, outputs, scenarios, incomes):
    """The stores of a data node of the spec that the run holds."""
    path = node["storage"]["path"]
    keys = incomes if "<income>" in path else scenarios
    paths = [path.replace("<income>", key).replace("<scenario id>", key) for key in keys]
    found = []
    for one in dict.fromkeys(paths):
        full = outputs / one[len("outputs/") :] if one.startswith("outputs/") else folder / one
        if full.exists():
            found.append(full)
    return found


def run_set(manifest, records):
    """The records as an okasa run set."""
    project, name = manifest["config"]["project"], Path(manifest["run"]).name
    rows = []
    for number, record in enumerate(records, 1):
        rows.append(
            {
                "node": node_of(record["step"]),
                "job_id": job_of(record) or f"local-{number}",
                "state": "COMPLETED" if record["outcome"] == "done" else "FAILED",
                "start": record["started"][:19],
                "end": record["finished"][:19],
                "scope": "step",
                "cpus": record.get("workers") or 1,
                "max_rss": int(record["peak_rss_mb"] * 2**20),
            }
        )
    return {
        "schema_version": "0.1",
        "kind": "runs",
        "id": f"{project}-{name}",
        "title": f"{project}, run {name}",
        "flow": project,
        "synthetic": False,
        "source": "the records of the run",
        "records": rows,
    }


def header(manifest, records):
    config, dollars = manifest["config"], manifest["dollars"]
    engine = manifest.get("engine") or {}
    code = {
        f"{r['code']['version']} at {str(r['code']['commit'])[:7]}, "
        + {True: "with changes", False: "clean clone"}.get(r["code"]["dirty"], "no clone")
        for r in records
    }
    pyciam = {f"pyCIAM {r['engine']['version']} at {r['engine']['commit'][:7]}" for r in records}
    images = {r["image"]["image"] if r.get("image") else "none" for r in records}
    lines = [
        f"run        {manifest['run']}",
        f"outputs    {manifest['outputs']}",
        f"created    {manifest['created']}",
        f"site       {config['site']['name']}",
        f"project    {config['project']}",
        f"subset     {config['subset']['name']}",
        f"scenarios  {', '.join(config['scenarios'])}",
        f"config     {manifest['config_hash'][:12]}",
        f"dollars    {dollars['store_year']} in the stores, {dollars['output_year']} in the outputs",
        f"code       {', '.join(sorted(code))}",
        f"engine     {engine.get('name', config['engine'])}: {', '.join(sorted(pyciam))}",
        f"image      {', '.join(sorted(images))}",
        f"cpu        {', '.join(sorted({r['machine']['cpu'] for r in records}))}",
        "",
        "inputs",
    ]
    for name, entry in manifest["inputs"].items():
        lines.append(f"  {name:22}{entry['path']}")
    for step, entries in manifest["existing"].items():
        for entry in entries.values():
            lines.append(f"  {step + ', existing':22}{entry['path']}")
    return lines


def job_lines(folder, group):
    """What the stage's job took, from the benchmark the workflow keeps of it."""
    found = sorted(folder.glob(f"snakemake/{int(float(group))}-*.benchmark.tsv"))
    if not found:
        return []
    with found[0].open() as file:
        (row,) = list(csv.DictReader(file, delimiter="\t"))

    def number(name, width, digits=0):
        # NA where the system does not measure it
        text = row[name]
        return f"{text:>{width}}" if text == "NA" else f"{float(text):>{width},.{digits}f}"

    took = "  ".join(
        [number("s", 11), number("max_rss", 10), number("cpu_time", 11), number("mean_load", 9, 1)]
    )
    return ["job seconds  max rss MB  cpu seconds  mean load", took]


def step_lines(records):
    lines = ["started   seconds  tasks  task s  peak MB  job        partition  outcome       step"]
    for r in records:
        tasks = r.get("tasks")
        done = f"{len(tasks['done'])}" if tasks else "-"
        median = f"{r['task_seconds']['median']:.0f}" if tasks and "task_seconds" in r else "-"
        partition = (r.get("slurm") or {}).get("SLURM_JOB_PARTITION", "none")
        lines.append(
            f"{r['started'][11:19]}  {r['seconds']:>7.0f}  {done:>5}  {median:>6}  "
            f"{r['peak_rss_mb']:>7,.0f}  {job_of(r) or 'none':<9}  {partition:<9}  "
            f"{r['outcome']:<12}  {r['step']}"
        )
    return lines


def store_lines(stores, folder, outputs):
    lines = []
    for path in dict.fromkeys(stores):
        files = [file for file in path.rglob("*") if file.is_file()]
        size = sum(file.stat().st_size for file in files) / 1e6
        below = ("{outputs}", outputs) if path.is_relative_to(outputs) else ("{run}", folder)
        lines.append(f"{len(files):>7,}  {size:>8.1f}  {below[0]}/{path.relative_to(below[1])}")
    return ["  files        MB  store", *lines] if lines else []


def main(folder, spec_path):
    folder = Path(folder)
    manifest, spec = read(folder / "manifest.json"), yaml.safe_load(Path(spec_path).read_text())
    outputs, records = Path(manifest["outputs"]), records_of(folder)
    scenarios = list(manifest["config"]["scenarios"])
    incomes = sorted({r["step"].split(":")[1] for r in records if node_of(r["step"]) == "sliiders"})
    out = folder / "okasa"
    out.mkdir(exist_ok=True)

    # the spec with the sizes of the stores this run wrote
    nodes = {node["id"]: node for node in spec["nodes"]}
    written = {edge["target"] for edge in spec["edges"]}
    held = {name: stores_of(nodes[name], folder, outputs, scenarios, incomes) for name in written}
    for name, stores in held.items():
        if stores:
            sizes = xr.open_zarr(str(stores[0]), chunks=None).sizes
            dims = nodes[name]["dims"]
            nodes[name]["sizes"] = {dim: int(sizes[dim]) for dim in dims if dim in sizes}
    spec["subtitle"] = f"Run {folder.name}. Sizes of the stores it wrote."
    (out / "flow.json").write_text(json.dumps(spec, indent=1) + "\n")

    plan = spec_plan(out / "flow.json")
    (out / "plan.json").write_text(plan.to_json() + "\n")
    (out / "plan.txt").write_text(plan.text("brief") + "\n")
    flow = okasa.load(str(out / "flow.json"))
    for name, stores in held.items():
        if stores:
            flow.bind(name, str(stores[0]))
    (out / "check.txt").write_text(flow.report() + "\n")
    (out / "runs.json").write_text(json.dumps(run_set(manifest, records), indent=1) + "\n")

    # the record: the run, then each stage with a step that ran
    parts = [header(manifest, records)]
    titles = {n["group"]: n["group_title"] for n in spec["nodes"] if "group_title" in n}
    for group, title in sorted(titles.items()):
        steps = {n["id"] for n in spec["nodes"] if n.get("kind") == "op" and n["group"] == group}
        mine = [r for r in records if node_of(r["step"]) in steps]
        if not mine:
            continue
        stores = [
            path
            for edge in spec["edges"]
            if edge["source"] in steps
            for path in held.get(edge["target"], [])
        ]
        parts.append(
            [
                f"stage {int(float(group))} {title}",
                *job_lines(folder, group),
                *step_lines(mine),
                *store_lines(stores, folder, outputs),
            ]
        )
    total = sum(r["seconds"] for r in records)
    parts.append([f"all steps  {total:,.0f} seconds in {len(records)} executions"])
    (out / "record.txt").write_text("\n\n".join("\n".join(part) for part in parts) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
