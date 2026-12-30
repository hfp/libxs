"""
Runs LIBXS PREDICT (tabarena_libxs.py) through TabArena at its default
configuration and compares it with TabArena's cached results.

    python3 tabarena_run.py OUTDIR [lite|quick|sample|NAME,NAME,...]
    python3 tabarena_run.py OUTDIR PART/PARTS
    python3 tabarena_run.py OUTDIR eval
    python3 tabarena_run.py list

quick: the first split of three small datasets (TabArena's quickstart).
sample: the first split of fifteen datasets, five per problem type, small to
mid size, for an impression within the hour on a laptop.
lite: the first split of every dataset. Results land in OUTDIR/experiments,
the leaderboard and figures in OUTDIR/eval.
NAME,...: the first split of the datasets named (case ignored), run afresh
even where OUTDIR holds a result, so a changed library is what is measured.
PART/PARTS: one of several shares of lite, e.g., 2/6, dealt by the run times
in tabarena_lite.csv so that the shares take about equally long. Nothing is
compared: collect every OUTDIR/experiments in one place and use eval there.
eval: runs nothing and compares the lite results found with the reference
(tabarena_lite.csv) and TabArena's. OUTDIR/eval receives summary.md, and
tabarena_lite.csv as the reference this run would make. Fails if a dataset is
missing, but not for a worse result.
list: the datasets with their problem type, size and metric.
data: downloads the datasets which OpenML's cache lacks, and nothing else.
.github/workflows/tabarena.yml runs lite in shares every week, and states the
versions of TabArena and bencheval to install.

Every run but a share ends with a table of its datasets: LIBXS against the
default configurations of the usual baselines on the same split, and its place
among all default configurations. The leaderboard and its figures (OUTDIR/eval)
follow for five or more datasets, an Elo over fewer saying little.
"""

import glob
import os
import re
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from tabarena.contexts import TabArenaContext
from tabarena.legacy.benchmark.experiment import TabArenaV0pt1ExperimentBundle

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
from tabarena_libxs import LibxsModel  # noqa: E402

QUICK = ["blood-transfusion-service-center", "QSAR_fish_toxicity", "anneal"]
SAMPLE = QUICK + [
    # binary
    "diabetes",
    "credit-g",
    "qsar-biodeg",
    "churn",
    # multiclass
    "maternal_health_risk",
    "website_phishing",
    "splice",
    "students_dropout_and_academic_success",
    # regression
    "concrete_compressive_strength",
    "airfoil_self_noise",
    "wine_quality",
    "miami_housing",
]

BASELINES = ["RF", "XT", "XGB", "GBM", "CAT", "KNN", "LR"]
REFERENCE = os.path.join(HERE, "tabarena_lite.csv")
PREFIX = "[New] "


def datasets(context):
    meta = context.task_metadata
    return meta.sort_values(["problem_type", "num_instances"])


def resolve(context, names):
    known = {d.lower(): d for d in context.task_metadata["dataset"]}
    unknown = [name for name in names if name.lower() not in known]
    if unknown:
        sys.exit(
            f"Unknown dataset(s): {', '.join(unknown)}; "
            "see: tabarena_run.py list"
        )
    return [known[name.lower()] for name in names]


def reference():
    """The stored lite results by dataset, and the line on their origin."""
    with open(REFERENCE) as f:
        origin = f.readline().lstrip("# ").strip()
    return pd.read_csv(REFERENCE, comment="#").set_index("dataset"), origin


def fetch(context, passes=40, pause=60):
    """Downloads what the cache lacks, over and over while OpenML fails.

    TabArena gives up at the first page of an outage, and a run that needs
    fifty datasets meets one easily. What was received stays in the cache.
    """
    import openml

    openml.config.set_retry_policy("human", n_retries=1)  # the passes retry
    todo = sorted({int(t) for t in context.task_metadata["tid"]})
    for i in range(passes):
        failed = []
        for tid in todo:
            try:
                openml.tasks.get_task(
                    tid,
                    download_splits=True,
                    download_data=True,
                    download_qualities=False,
                    download_features_meta_data=True,
                )
            except Exception as error:  # server, connection, or a cut file
                failed.append(tid)
                reason = str(error).splitlines()[0] if str(error) else error
                print(f"{tid}: {type(error).__name__}: {reason}", flush=True)
        done = len(todo) - len(failed)
        print(f"Pass {i + 1}: {done} of {len(todo)} datasets", flush=True)
        todo = failed
        if not todo:
            return
        if i + 1 < passes:
            time.sleep(pause)
    sys.exit(f"OpenML did not deliver task(s) {', '.join(map(str, todo))}")


def share(names, part, parts):
    """Longest first, each to the share with the least to do so far."""
    seconds = reference()[0]["seconds"]
    # a dataset the reference lacks counts as a typical one
    cost = {n: seconds.get(n, seconds.median()) for n in names}
    load, mine = [0.0] * parts, []
    for name in sorted(names, key=lambda n: (-cost[n], n)):
        least = load.index(min(load))
        load[least] += cost[name]
        if part - 1 == least:
            mine.append(name)
    return mine


def table(res, names):
    res = res[(res["fold"] == 0) & res["method"].str.endswith("(default)")]
    rows = []
    for name in names:
        d = res[res["dataset"] == name]
        new = d[d["method"].str.startswith(PREFIX)]
        if new.empty:
            continue
        err = float(new["metric_error"].iloc[0])
        row = {"dataset": name, "metric": d["metric"].iloc[0], "LIBXS": err}
        for b in BASELINES:
            v = d[d["method"] == f"{b} (default)"]["metric_error"]
            row[b] = float(v.iloc[0]) if not v.empty else float("nan")
        row["place"] = f"{int((d['metric_error'] < err).sum()) + 1}/{len(d)}"
        row["train_s"] = float(new["time_train_s"].iloc[0])
        rows.append(row)
    return pd.DataFrame(rows)


def revision():
    root = os.environ.get("LIBXSROOT") or os.path.dirname(HERE)
    git = ["git", "-C", root, "describe", "--always", "--abbrev=9"]
    git += ["--dirty", "--exclude=*"]  # the commit alone, also with tags
    try:
        out = subprocess.run(git, check=True, capture_output=True, text=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def summarize(leaderboard, res, names, outdir):
    """Writes summary.md and the reference this run would make."""
    new = res[res["method"].str.startswith(PREFIX) & (res["fold"] == 0)]
    new = new.set_index("dataset")
    now = pd.DataFrame(
        {
            "metric": new["metric"],
            "error": new["metric_error"],
            "seconds": (new["time_train_s"] + new["time_infer_s"]).round(1),
        }
    ).sort_index()
    ref, origin = reference()
    missing = sorted(set(names) - set(now.index))
    board = leaderboard.sort_values("elo", ascending=False, ignore_index=True)
    place = board.index[board["method"].str.startswith(PREFIX)][0]
    elo = board["elo"][place]
    head = f"libxs {revision()}, Elo {elo:.0f} over {len(now)} datasets"
    out = [f"### TabArena Lite: {head}", ""]
    if missing:
        out += [
            f"**Missing: {', '.join(missing)}.** The Elo is over fewer "
            "datasets than the reference's, hence not comparable.",
            "",
        ]
    both = now.join(ref["error"].rename("reference"), how="inner")
    # a perfect score has no ratio
    both = both[(0 < both["error"]) & (0 < both["reference"])]
    both["change"] = both["error"] / both["reference"] - 1
    mean = round(np.expm1(np.log1p(both["change"]).mean()), 4) + 0.0
    out += [
        f"- Place {place + 1} of {len(board)}; two seeds of the same code "
        "have differed by about 14 Elo.",
        f"- Reference: {origin}.",
        f"- Error against the reference: {mean:+.1%} on average, "
        f"better on {int((both['change'] < -1e-3).sum())} and "
        f"worse on {int((1e-3 < both['change']).sum())} "
        f"of {len(both)} datasets.",
        f"- Training and prediction: {now['seconds'].sum():.0f} s in total.",
        "",
    ]
    usual = board["method"].isin([f"{b} (default)" for b in BASELINES])
    usual[place] = True
    rows = board[usual]
    elos = pd.DataFrame(
        {
            "Default settings": rows["method"]
            .str.replace(PREFIX, "", regex=False)
            .str.replace(" (default)", "", regex=False),
            "Elo": rows["elo"].round().astype(int),
            "Interval": [
                f"+{u:.0f}/-{d:.0f}"
                for u, d in zip(rows["elo+"], rows["elo-"])
            ],
        }
    )
    out += [elos.to_markdown(index=False), ""]
    best = res[(res["method"] == "CAT (default)") & (res["fold"] == 0)]
    both["CAT"] = best.set_index("dataset")["metric_error"]
    order = both["change"].abs().sort_values(ascending=False).index
    most = both.loc[order[:12]].sort_values("change")
    most = most[1e-3 < most["change"].abs()].reset_index()
    if not most.empty:
        most["change"] = most["change"].map("{:+.1%}".format)
        cols = ["dataset", "metric", "reference", "error", "change", "CAT"]
        out += [
            "Datasets that changed most (error, lower is better):",
            "",
            most[cols].to_markdown(index=False, floatfmt=".4g"),
            "",
        ]
    with open(os.path.join(outdir, "summary.md"), "w") as f:
        f.write("\n".join(out))
    with open(os.path.join(outdir, os.path.basename(REFERENCE)), "w") as f:
        f.write(f"# {head}\n")
        now.to_csv(f, float_format="%.6g")
    print("\n".join(out))
    return missing


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__.strip())
    context = TabArenaContext()
    if "list" == sys.argv[1]:
        cols = ["dataset", "problem_type", "num_instances", "n_features"]
        meta = datasets(context)[cols + ["eval_metric"]]
        print(meta.to_string(index=False))
        return
    if "data" == sys.argv[1]:
        fetch(context)
        return
    outdir = os.path.abspath(sys.argv[1])
    scope = sys.argv[2] if len(sys.argv) > 2 else "quick"
    names = list(context.task_metadata["dataset"])
    part = re.fullmatch(r"([1-9][0-9]*)/([1-9][0-9]*)", scope)
    run_kwargs = {}
    if part:
        part, parts = int(part[1]), int(part[2])
        if parts < part:
            sys.exit(f"Share {part} of only {parts}")
        names = share(names, part, parts)
        print(f"Share {part}/{parts}: {', '.join(names) or 'empty'}")
        if not names:
            return
    elif "quick" == scope:
        names = QUICK
    elif "sample" == scope:
        names = SAMPLE
    elif scope not in ("lite", "eval"):
        names = resolve(context, scope.split(","))
        run_kwargs["cache_mode"] = "ignore"
    if "eval" == scope:
        # registered as they are: running the jobs, even from results alone,
        # would download every dataset
        path = os.path.join(outdir, "experiments", "**", "results.pkl")
        files = sorted(glob.glob(path, recursive=True))
        if not files:
            sys.exit(f"No results in {outdir}")
        results = [pd.read_pickle(f, compression="gzip") for f in files]
        context.register(results, new_result_prefix=PREFIX)
    else:
        experiments = TabArenaV0pt1ExperimentBundle(
            models=[(LibxsModel.config_generator(), 0)],
        ).build_experiments()
        context.build_and_run_jobs(
            experiments,
            expname=os.path.join(outdir, "experiments"),
            subset="lite",
            build_kwargs={"dataset_names": names},
            new_result_prefix=PREFIX,
            register=not part,
            debug_mode=True,
            **run_kwargs,
        )
    if part:
        return
    evaldir = os.path.join(outdir, "eval")
    if "eval" == scope:  # any output needs the packages for figures
        leaderboard, res = context.compare(
            output_dir=None, return_results=True, plot=False
        )
        os.makedirs(evaldir, exist_ok=True)
        leaderboard.to_csv(os.path.join(evaldir, "leaderboard.csv"))
        res.to_csv(os.path.join(evaldir, "results.csv"), index=False)
    elif 5 <= len(names):
        leaderboard, res = context.compare(
            output_dir=evaldir, return_results=True
        )
    else:  # scored on the datasets run alone: an Elo over few says little
        leaderboard, res = context.compare(
            output_dir=None,
            return_results=True,
            datasets=names,
            folds=[0],
            plot=False,
        )
    rows = table(res, names)
    print(rows.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    if 5 <= len(names):
        website = context.leaderboard_to_website_format(
            leaderboard=leaderboard
        )
        print(website.to_markdown(index=False))
    if "eval" == scope:
        missing = summarize(leaderboard, res, names, evaldir)
        if missing:
            sys.exit(f"Missing: {', '.join(missing)}")


if __name__ == "__main__":
    main()
