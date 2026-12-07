"""Run the accuracy suite directly in the current GPU environment."""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from shutil import which
from pathlib import Path
import subprocess
import sys

from methods import LENGTHS, MODELS, ORDER, PAPER_BASELINES, ROOT, options
import table2

TASKS = (
    "niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1",
    "niah_multikey_2", "niah_multikey_3", "niah_multivalue", "niah_multiquery",
    "vt", "cwe", "fwe", "qa_1", "qa_2",
)
BENCHMARKS = ("ruler", "longbenchv2", "ppl", "videomme", "table2")
VIDEO_DURATIONS = ("short", "long")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=BENCHMARKS)
    parser.add_argument("--model", choices=(*MODELS, "qwen35"))
    parser.add_argument("--method", choices=(*ORDER, "sparse", "hybrid"))
    parser.add_argument("--checkpoint", help="Override the Hugging Face model ID with a local directory or model ID.")
    parser.add_argument("--output", type=Path, help="New directory for this run.")
    parser.add_argument("--ruler-length", type=int, choices=LENGTHS, action="append")
    parser.add_argument("--ruler-task", choices=TASKS, action="append")
    parser.add_argument("--limit", type=int, help="Cap rows per subtask for a smoke run.")
    parser.add_argument("--duration", choices=VIDEO_DURATIONS, action="append", help="Select a Video-MME duration.")
    parser.add_argument("--videomme-dir", type=Path, help="Use a local Video-MME directory and its media cache.")
    parser.add_argument("--longbench-arrow", type=Path, help="Use an existing LongBench v2 Arrow file.")
    parser.add_argument("--vs-score-mode", choices=("scheme_b", "fixed_init"), default="scheme_b")
    parser.add_argument("--dry-run", action="store_true", help="Print the run order and sample counts.")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.task == "table2":
        if args.model is not None and args.model not in table2.MODEL_IDS:
            parser.error("Table II supports --model llama, glm or qwen35")
        if args.method is not None and args.method not in table2.MODES:
            parser.error("Table II supports --method dense, sparse or hybrid")
        if args.vs_score_mode != "scheme_b":
            parser.error("Table II uses the archived scheme_b scoring mode")
    elif args.model == "qwen35" or args.method in {"sparse", "hybrid"}:
        parser.error("--model qwen35 and --method sparse or hybrid require table2")
    if args.checkpoint and not args.model and args.task != "videomme":
        parser.error("--checkpoint requires --model")
    if args.task != "ruler" and (args.ruler_length or args.ruler_task):
        parser.error("--ruler-length and --ruler-task require the ruler benchmark")
    if args.task != "longbenchv2" and args.longbench_arrow:
        parser.error("--longbench-arrow requires the longbenchv2 benchmark")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.task != "videomme" and (args.duration or args.videomme_dir):
        parser.error("--duration and --videomme-dir require the videomme benchmark")
    if args.task == "videomme" and args.model not in {None, "qwen"}:
        parser.error("Video-MME uses the Qwen3-VL checkpoint")
    if args.task == "videomme" and args.vs_score_mode != "scheme_b":
        parser.error("Video-MME uses the archived Qwen3-VL scoring configuration")
    if args.task in {"ruler", "longbenchv2"} and args.model == "qwen":
        parser.error("Use the ppl or videomme benchmark for Qwen3-VL")
    if args.vs_score_mode == "fixed_init" and args.task == "ppl" and args.model in {None, "qwen"}:
        parser.error("--vs-score-mode fixed_init for PPL requires --model llama or glm")
    return args


def plans(args):
    if args.task == "table2":
        models = (args.model,) if args.model else tuple(table2.MODEL_IDS)
        modes = (args.method,) if args.method else table2.MODES
        for model in models:
            for mode in modes:
                yield {
                    "task": "table2", "model": model, "method": mode,
                    "checkpoint": args.checkpoint or table2.MODEL_IDS[model],
                    "limit": min(args.limit or table2.SAMPLES, table2.SAMPLES),
                    "length": table2.LENGTH, "ruler_task": table2.TASK,
                    "max_new_tokens": table2.MAX_NEW_TOKENS,
                }
        return
    if args.task == "videomme":
        models = ("qwen",)
    elif args.model:
        models = (args.model,)
    else:
        models = tuple(MODELS) if args.task == "ppl" else ("llama", "glm")
    methods = (args.method,) if args.method else ORDER
    for model in models:
        for method in methods:
            if args.task == "ruler":
                count = 100
            elif args.task == "videomme":
                count = 300
            else:
                count = 20 if args.task == "ppl" else 503
            job = {
                "task": args.task,
                "model": model,
                "method": method,
                "checkpoint": args.checkpoint or MODELS[model],
                "limit": min(count, args.limit) if args.limit is not None else count,
                "lengths": list(dict.fromkeys(args.ruler_length or LENGTHS)) if args.task == "ruler" else [],
                "tasks": list(dict.fromkeys(args.ruler_task or TASKS)) if args.task == "ruler" else [],
                "arrow": str(args.longbench_arrow.resolve()) if args.longbench_arrow else None,
                "vs_score_mode": args.vs_score_mode,
            }
            if method in PAPER_BASELINES:
                job["source"] = "paper_reference"
                job.pop("checkpoint")
                job.pop("limit")
            if args.task == "videomme":
                job.update(
                    durations=list(dict.fromkeys(args.duration or VIDEO_DURATIONS)),
                    video_dir=str(args.videomme_dir.resolve()) if args.videomme_dir else None,
                )
            yield job


def run_ruler(job, out):
    import torch
    from methods import load
    from ruler_eval import evaluate_setup, generate_task

    model = tokenizer = previous = None
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    rows = []
    for length in job["lengths"]:
        config = options("ruler", job["model"], job["method"], length, job["vs_score_mode"])
        if config != previous:
            if model is not None:
                del model, tokenizer
                torch.cuda.empty_cache()
            model, tokenizer = load(job["model"], job["checkpoint"], job["method"], config, "ruler")
            previous = config
        source = ROOT / "data" / "ruler" / job["model"] / str(length)
        dest = out / str(length)
        dest.mkdir()
        for subtask in job["tasks"]:
            max_new_tokens = 128 if subtask == "niah_multivalue" else 4096
            generate_task(
                model, tokenizer, source / f"{subtask}.jsonl.gz", dest / f"{subtask}.jsonl",
                count=job["limit"], max_new_tokens=max_new_tokens,
                description=f"RULER {length}/{subtask}",
            )
        accuracy = evaluate_setup(dest, job["tasks"])
        rows.append((length, job["limit"], accuracy))
        print(f"RULER {length} accuracy {accuracy:.2f} ({job['limit']} samples per subtask)", flush=True)
    with (out / "summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("length", "samples_per_subtask", "accuracy"))
        writer.writerows(rows)


def run_ppl(job, out):
    from ppl_eval import evaluate

    evaluate(job, out)


def worker(spec):
    job = json.loads(spec.read_text())
    out = spec.parent
    if job["method"] in PAPER_BASELINES:
        raise ValueError("Published reference rows do not run a model")
    if job["task"] == "longbenchv2":
        from longbench import evaluate

        evaluate(job, out)
    elif job["task"] == "ppl":
        run_ppl(job, out)
    elif job["task"] == "videomme":
        from videomme import evaluate

        evaluate(job, out)
    elif job["task"] == "table2":
        table2.evaluate(job, out)
    else:
        run_ruler(job, out)
    (out / "COMPLETE").touch()


def add_summary(rows, out, job, status):
    model, method = job["model"], job["method"]
    if job["task"] == "videomme":
        file = out / "summary.json"
        stats = json.loads(file.read_text()) if file.is_file() else {}
        for duration in job["durations"]:
            if duration not in stats:
                rows.append((model, method, duration, "", "", f"failed ({status})"))
                continue
            split = stats[duration]
            state = "complete" if split["successful"] == split["planned"] else "incomplete"
            rows.append((model, method, duration, split["successful"], f"{split['accuracy']:.2f}", state))
    elif status:
        rows.append((model, method, "", "", "", f"failed ({status})"))
    elif job["task"] == "ruler":
        with (out / "summary.csv").open(newline="") as handle:
            for row in csv.DictReader(handle):
                rows.append((model, method, row["length"], row["samples_per_subtask"], row["accuracy"], "complete"))
    else:
        stats = json.loads((out / "summary.json").read_text())
        if job["task"] == "longbenchv2":
            rows.append((model, method, "", stats["num_samples"], stats["overall"], "complete"))
        elif job["task"] == "table2":
            rows.append((model, method, stats["length"], stats["samples"], stats["accuracy"], "complete"))
        else:
            rows.append((model, method, 131072, stats["samples"], stats["ppl"], "complete"))


def add_paper_reference(rows, out, job):
    references = json.loads((ROOT / "paper_results.json").read_text())
    saved = references[job["model"]][job["method"]][job["task"]]
    dims = tuple(map(str, job["lengths"])) if job["task"] == "ruler" else (
        job["durations"] if job["task"] == "videomme" else saved.keys()
    )
    selected = {key: saved[key] for key in dims}
    (out / "summary.json").write_text(json.dumps({
        "source": "paper_reference", "scope": "Table I benchmark aggregate", "values": selected,
    }, indent=2) + "\n")
    for dimension, score in selected.items():
        rows.append((job["model"], job["method"], dimension, "", score, "paper_reference"))
    print(f"Paper Table I / {job['task']} / {job['model']} / {job['method']}", flush=True)


def main():
    args = parse_args()
    if args.worker:
        worker(args.worker)
        return
    jobs = list(plans(args))
    if args.dry_run:
        for job in jobs:
            if job.get("source") == "paper_reference":
                print(f"{job['task']:12} {job['model']:6} {job['method']:15} paper reference (no GPU)")
                continue
            scope = f" per split ({', '.join(job['durations'])})" if job["task"] == "videomme" else ""
            if job["task"] == "ruler":
                scope = f" per subtask, first {job['limit']} rows of each input"
            elif job["task"] == "table2":
                scope = f", max_new_tokens={job['max_new_tokens']}"
            print(f"{job['task']:12} {job['model']:6} {job['method']:15} rows={job['limit']}{scope}")
        return
    if os.environ.get("SILENUS_ACCURACY_MISSING_GPU") and any(
        job["model"] != "qwen35" and job.get("source") != "paper_reference" for job in jobs
    ):
        raise SystemExit("GPU Python environment missing. Run bash setup.sh conda or set PYTHON_GPU.")
    qwen35_python = None
    if any(job["model"] == "qwen35" for job in jobs):
        default_env = ROOT.parent / "simulator" / ".env"
        env_dir = Path(os.environ.get("AE_ENV_DIR", str(default_env)))
        qwen35_python = which(os.environ.get("PYTHON_QWEN35", str(env_dir / "qwen35/bin/python")))
        if qwen35_python is None:
            raise SystemExit("Qwen3.5 Python environment missing. Run bash setup.sh conda or set PYTHON_QWEN35.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    root = (args.output or ROOT / "results" / f"{args.task}-{stamp}").resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / "plan.json").write_text(json.dumps(jobs, indent=2) + "\n")
    print(f"Results directory {root}", flush=True)
    env = os.environ.copy()
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("CUDA_MODULE_LOADING", "LAZY")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    failures = []
    rows = []
    for job in jobs:
        method = job["method"]
        model = job["model"]
        out = root / model / method
        out.mkdir(parents=True)
        spec = out / "run.json"
        spec.write_text(json.dumps(job, indent=2) + "\n")
        status = 0
        if job.get("source") == "paper_reference":
            add_paper_reference(rows, out, job)
        else:
            print(f"Running {job['task']} / {model} / {method}", flush=True)
            python = qwen35_python if model == "qwen35" else sys.executable
            status = subprocess.run(
                [python, "-u", __file__, job["task"], "--worker", str(spec)], env=env
            ).returncode
            add_summary(rows, out, job, status)
        metric = "perplexity" if args.task == "ppl" else "accuracy_pct"
        with (root / "summary.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            dimension = "duration" if args.task == "videomme" else "length"
            writer.writerow(("model", "method", dimension, "samples", metric, "status"))
            writer.writerows(rows)
        if status:
            failures.append((model, method, status))
    print(f"Summary {root / 'summary.csv'}", flush=True)
    if failures:
        print(f"Failed runs (model, method, exit code) {failures}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()

