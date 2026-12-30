"""
Runs LIBXS PREDICT (tabarena_libxs.py) through TabArena at its default
configuration and compares it with TabArena's cached results.

    python3 tabarena_run.py OUTDIR [SCOPE] [SPLITS]
    python3 tabarena_run.py OUTDIR PART/PARTS [SCOPE] [SPLITS]
    python3 tabarena_run.py OUTDIR eval [SCOPE] [SPLITS]
    python3 tabarena_run.py list
    python3 tabarena_run.py data

SCOPE is one of lite, quick, sample, or NAME,NAME,... (by default quick, and
lite for shares and eval):

quick: three small datasets (TabArena's quickstart).
sample: fifteen datasets, five per problem type, small to mid size, for an
impression within the hour on a laptop.
lite: every dataset. Results land in OUTDIR/experiments, the leaderboard and
figures in OUTDIR/eval.
NAME,...: the datasets named (case ignored), run afresh even where OUTDIR
holds a result, so a changed library is what is measured.

SPLITS: how many of a dataset's splits to run, the first one by default. A
dataset has 9 or 30 (three folds, repeated), and a larger number means all of
them. A single split of a small dataset says little: several give the gap to
other methods with its standard error.
PART/PARTS: one of several shares of the scope, e.g., 2/6, dealt by the run
times in tabarena_lite.csv so that the shares take about equally long. Nothing
is compared: collect every OUTDIR/experiments in one place and use eval there.
eval: runs nothing and compares the results found with TabArena's. State the
scope and splits of the shares. OUTDIR/eval receives summary.md. The first
split of every dataset is also compared with the reference (tabarena_lite.csv),
and OUTDIR/eval receives the reference this run would make. Fails if a result
is missing, but not for a worse one.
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
import math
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
RIVALS = ["CAT", "XGB"]
REFERENCE = os.path.join(HERE, "tabarena_lite.csv")
PREFIX = "[New] "


def datasets(context):
    meta = context.task_metadata
    return meta.sort_values(["problem_type", "num_instances"])


def resolve(context, names):
    known = {d.lower(): d for d in context.task_metadata["dataset"]}
    names = [name.strip() for name in names if name.strip()]
    unknown = [name for name in names if name.lower() not in known]
    if unknown:
        sys.exit(
            f"Unknown dataset(s): {', '.join(unknown)}; "
            "see: tabarena_run.py list"
        )
    return list(dict.fromkeys(known[name.lower()] for name in names))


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


def tasks(context, names, splits):
    """The first splits of the datasets as (dataset, split, repeat, fold)."""
    grid = context.task_metadata_collection.task_grid()
    grid = grid[grid["dataset"].isin(names) & (grid["split"] < splits)]
    cols = [grid[c] for c in ("dataset", "split", "repeat", "fold")]
    return [(d, int(s), int(r), int(f)) for d, s, r, f in zip(*cols)]


def share(todo, part, parts):
    """Longest first, each to the share with the least to do so far."""
    seconds = reference()[0]["seconds"]
    # a dataset the reference lacks counts as a typical one
    cost = {t: seconds.get(t[0], seconds.median()) for t in todo}
    load, mine = [0.0] * parts, []
    for task in sorted(todo, key=lambda t: (-cost[t], t)):
        least = load.index(min(load))
        load[least] += cost[task]
        if part - 1 == least:
            mine.append(task)
    return mine


def errors(res, name):
    """Errors at default settings: a row per split LIBXS ran, by method."""
    d = res[(res["dataset"] == name) & res["method"].str.endswith("(default)")]
    d = d.pivot_table(index="fold", columns="method", values="metric_error")
    new = [m for m in d.columns if m.startswith(PREFIX)]
    if not new:
        return None
    d = d.rename(columns={new[0]: "LIBXS"}).dropna(subset=["LIBXS"])
    return d.dropna(axis=1).rename(columns=lambda m: m.split(" (")[0])


def table(res, names):
    """LIBXS and the baselines by dataset, averaged over the splits run."""
    rows = []
    for name in names:
        d = errors(res, name)
        if d is None:
            continue
        mean = d.mean()
        own = res[res["dataset"] == name]
        own = own[own["method"].str.startswith(PREFIX)]
        row = {"dataset": name, "metric": own["metric"].iloc[0]}
        row["splits"] = len(d)
        for method in ["LIBXS"] + BASELINES:
            row[method] = mean.get(method, float("nan"))
        row["place"] = f"{int((mean < mean['LIBXS']).sum()) + 1}/{len(mean)}"
        row["train_s"] = float(own["time_train_s"].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def gaps(context, res, names):
    """How far LIBXS is behind the RIVALS (negative: ahead) by dataset.

    The splits share training rows, so their results are not independent, and
    the usual standard error is too small. It is corrected by the ratio of test
    to training rows (Nadeau and Bengio, 2003).
    """
    grid = context.task_metadata_collection.task_grid()
    folds = grid.groupby("dataset")["fold"].nunique()
    rows = []
    for name in names:
        d = errors(res, name)
        if d is None:
            continue
        n, row = len(d), {"dataset": name, "splits": len(d)}
        row["LIBXS"] = f"{d['LIBXS'].mean():.4g}"
        for rival in RIVALS:
            if rival not in d:
                continue
            mean, diff = d[rival].mean(), d["LIBXS"] - d[rival]
            row[rival] = f"{mean:.4g}"
            gap = f"{diff.mean() / mean:+.1%}" if 0 < mean else "n/a"
            if 0 < mean and 1 < n:
                var = diff.var() * (1 / n + 1 / (folds[name] - 1))
                gap += f" +- {math.sqrt(var) / mean:.1%}"
            row[f"to {rival}"] = gap
            row[f"ahead of {rival}"] = f"{int((diff < 0).sum())}/{n}"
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


def summarize_splits(context, res, todo, outdir):
    """Writes summary.md for chosen datasets or several splits."""
    new = res[res["method"].str.startswith(PREFIX)]
    found = set(zip(new["dataset"], new["fold"]))
    missing = [
        f"{d} (split {s})" for d, s, _, _ in todo if (d, s) not in found
    ]
    names = list(dict.fromkeys(t[0] for t in todo))
    out = [f"### TabArena: libxs {revision()}, {len(names)} datasets", ""]
    if missing:
        out += [f"**Missing: {', '.join(missing)}.**", ""]
    out += [
        "Error at default settings, averaged over the splits (lower is "
        "better), and how far LIBXS is behind (negative: ahead) with its "
        "standard error. Less than two of those is no clear difference.",
        "",
        gaps(context, res, names).to_markdown(index=False),
        "",
    ]
    with open(os.path.join(outdir, "summary.md"), "w") as f:
        f.write("\n".join(out))
    print("\n".join(out))
    return missing


def arguments(args):
    """The share, scope, and number of splits from the command line."""
    part, evaluate = None, False
    if args and "eval" == args[0]:
        evaluate, args = True, args[1:]
    elif args and re.fullmatch(r"[1-9][0-9]*/[1-9][0-9]*", args[0]):
        part, args = tuple(map(int, args[0].split("/"))), args[1:]
        if part[1] < part[0]:
            sys.exit(f"Share {part[0]} of only {part[1]}")
    scope = args[0] if args else ("lite" if part or evaluate else "quick")
    splits = args[1] if len(args) > 1 else "1"
    if len(args) > 2 or not re.fullmatch(r"[1-9][0-9]*", splits):
        sys.exit(__doc__.strip())
    return part, evaluate, scope, int(splits)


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
    part, evaluate, scope, splits = arguments(sys.argv[2:])
    names, run_kwargs = {"quick": QUICK, "sample": SAMPLE}.get(scope), {}
    if "lite" == scope:
        names = list(context.task_metadata["dataset"])
    elif names is None:
        names = resolve(context, scope.split(","))
        run_kwargs["cache_mode"] = "ignore"
    todo = tasks(context, names, splits)
    if part:
        todo = share(todo, *part)
        listed = ", ".join(f"{d}:{s}" for d, s, _, _ in todo)
        print(f"Share {part[0]}/{part[1]}: {listed or 'empty'}")
        if not todo:
            return
    if evaluate:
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
        jobs = context.build_jobs(
            experiments,
            dataset_names=sorted({t[0] for t in todo}),
            split_indices=sorted({f"r{r}f{f}" for _, _, r, f in todo}),
        )
        wanted = {(d, r, f) for d, _, r, f in todo}
        context.run_jobs(
            [
                job
                for job in jobs
                if (job.task.dataset, job.task.repeat, job.task.fold) in wanted
            ],
            expname=os.path.join(outdir, "experiments"),
            new_result_prefix=PREFIX,
            register=not part,
            debug_mode=True,
            **run_kwargs,
        )
    if part:
        return
    evaldir = os.path.join(outdir, "eval")
    few = len(names) < 5  # an Elo over few datasets says little
    if evaluate or few or 1 < splits:
        scored = {}
        if few or 1 < splits:  # on what was asked for alone
            scored["tasks"] = [(d, s) for d, s, _, _ in todo]
        # any output needs the packages for figures
        leaderboard, res = context.compare(
            output_dir=None, return_results=True, plot=False, **scored
        )
    else:
        leaderboard, res = context.compare(
            output_dir=evaldir, return_results=True
        )
    if evaluate:
        os.makedirs(evaldir, exist_ok=True)
        leaderboard.to_csv(os.path.join(evaldir, "leaderboard.csv"))
        res.to_csv(os.path.join(evaldir, "results.csv"), index=False)
    rows = table(res, names)
    print(rows.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    if not few:
        website = context.leaderboard_to_website_format(
            leaderboard=leaderboard
        )
        print(website.to_markdown(index=False))
    if evaluate:
        if "lite" == scope and 1 == splits:
            missing = summarize(leaderboard, res, names, evaldir)
        else:
            missing = summarize_splits(context, res, todo, evaldir)
        if missing:
            sys.exit(f"Missing: {', '.join(missing)}")
    elif 1 < splits:
        print(gaps(context, res, names).to_string(index=False))


if __name__ == "__main__":
    main()
