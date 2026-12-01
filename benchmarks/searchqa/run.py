"""Run the fixed SearchQA benchmark or check its configured model clients."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess

from grasp import SkillCycleRunner
from grasp.usage import UsageLedger
from .task import SearchQATask


BENCHMARK_DIR = Path(__file__).resolve().parent
DEFAULT_SPLIT = Path("/mnt/sdd3/xuancheng/code/github/SkillOpt/data/searchqa_split")
PLANNED_EPOCHS = 5


def training_schedule(mode=None, p=None):
    """Select whole epochs. A budget always enables candidate screening."""
    if mode not in (None, "original", "mild"):
        raise ValueError("Unknown SearchQA mode")
    if p is None:
        return mode or "original", PLANNED_EPOCHS
    if mode == "original":
        raise ValueError("--mode original cannot be combined with --p")
    if not math.isfinite(p) or not 0 < p <= 1:
        raise ValueError("--p must be in (0, 1]")
    return f"mild_p{p:g}", math.ceil(PLANNED_EPOCHS * p)


def required_env(name):
    value = os.environ.get(name, "").strip()
    if not value:
        raise ValueError(f"Missing environment variable {name}")
    return value


def positive_env(name):
    value = int(required_env(name))
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return value


def save_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def evaluate_test(task, agent, workers, output_dir):
    samples = task.samples("test")
    output_dir.mkdir()

    def solve(sample):
        try:
            result = task.rollout(sample, agent)
            return {"sample_id": sample["id"], "status": result.status, **result.raw}
        except (OSError, TimeoutError) as exc:
            return {"sample_id": sample["id"], "status": "error", "error_type": type(exc).__name__,
                    "agent_ok": False, "em": 0.0, "f1": 0.0}

    em = f1 = 0.0
    failed = 0
    with (output_dir / "predictions.jsonl").open("x", encoding="utf-8") as stream:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for row in pool.map(solve, samples):
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                em += row["em"]
                f1 += row["f1"]
                failed += int(not row["agent_ok"])
    count = len(samples)
    scores = {"n_total": count, "n_correct": int(em), "n_failed": failed,
              "em": em / count, "f1": f1 / count}
    save_json(output_dir / "summary.json", scores)
    if failed == count:
        raise RuntimeError("All test requests failed")
    return scores


def run(args):
    p = getattr(args, "p", None)
    variant, epoch_budget = training_schedule(getattr(args, "mode", None), p)
    model = required_env("OPENAI_COMPATIBLE_MODEL")
    api_key = required_env("OPENAI_COMPATIBLE_API_KEY")
    base_url = required_env("OPENAI_COMPATIBLE_BASE_URL").rstrip("/")
    target_limit = positive_env("TARGET_OPENAI_COMPATIBLE_MAX_TOKENS")
    optimizer_limit = positive_env("OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS")
    workers = positive_env("SKILLOPT_WORKERS")
    split_dir = args.split_dir.resolve()
    task = SearchQATask(split_dir)
    splits = {}
    for key, folder in (("dev", "train"), ("val", "val"), ("test", "test")):
        path = split_dir / folder / "items.json"
        splits[folder] = {"count": len(task.samples(key)), "path": str(path),
                          "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    cycle = {
        "epochs": epoch_budget, "planned_epochs": PLANNED_EPOCHS, "p": p,
        "probe_early_stop": variant != "original", "probe_screen_batch_size": 4,
        "update_every": 48, "batch_concurrency": workers,
        "max_proposals": 1, "max_learned_skills": 10, "grpo_k": 4, "grpo_eval_n": 36,
        "run_baseline": True, "seed": 1, "optimizer_max_tokens": optimizer_limit,
        "record_probe_rows": True,
    }
    purpose = variant
    if args.check_api:
        purpose = "api-check" if variant == "original" else f"api-check_{variant}"
    parent = args.output_root or Path.home() / (
        "searchqa-verification-runs" if args.check_api else "searchqa-original-runs"
    )
    model_slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", model)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = parent.resolve() / f"grasp_{model_slug}_{stamp}_{purpose}"
    run_dir.mkdir(parents=True, exist_ok=False)
    print(f"Run directory: {run_dir}", flush=True)
    revision = subprocess.check_output(["git", "-C", str(BENCHMARK_DIR), "rev-parse", "HEAD"],
                                       text=True).strip()
    save_json(run_dir / "config.json", {
        "mode": purpose, "training_mode": variant, "git_commit": revision, "splits": splits, "cycle": cycle,
        "base_url": base_url, "model": model, "target_max_tokens": target_limit,
        "optimizer_max_tokens": optimizer_limit, "temperature": 0.0,
    })
    ledger = UsageLedger(run_dir / "api_usage.jsonl")
    runner = SkillCycleRunner({
        "cycle": cycle, "skills": {"base_dir": str(BENCHMARK_DIR / "skills" / "base")},
        "agent": {"module": "grasp.agents.openai_chat.OpenAIChatAgent", "parameters": {
            "model": model, "base_url": base_url, "api_key": api_key,
            "temperature": 0.0, "max_tokens": target_limit, "usage_ledger": ledger,
        }},
    }, run_dir, task)
    try:
        if args.check_api:
            ledger.set_phase("api_check")
            sample = task.samples("dev")[0]
            answer = task.rollout(sample, runner.skill_aware_agent)
            echo = runner.updater.agent.inference([{"role": "user", "content": "Reply only with OK."}])
            events = [json.loads(line) for line in ledger.path.read_text().splitlines()]
            limits = [(event["role"], event["max_tokens"]) for event in events]
            if limits != [("target", target_limit), ("optimizer", optimizer_limit)]:
                raise RuntimeError("API requests did not use the configured role limits")
            if not answer.answer or not echo.strip() or any(
                e["http_status"] != 200 or e["finish_reason"] != "stop" for e in events
            ) or ledger.summary()["api_check"]["missing_usage"]:
                raise RuntimeError("Incomplete model reply or missing usage; inspect api_usage.jsonl")
            report = {"training_sample": sample["id"], "predicted_answer": answer.answer,
                      "em": answer.raw["em"], "optimizer_reply": echo, "requests": limits}
        else:
            ledger.set_phase("test_before")
            before = evaluate_test(task, runner.skill_aware_agent, workers, run_dir / "test_before")
            ledger.set_phase("train_dev")
            runner.run()
            if runner._best_checkpoint_label is None or not (run_dir / "skills" / "best").is_dir():
                raise RuntimeError("Training did not produce a best epoch checkpoint")
            ledger.set_phase("test_after")
            after = evaluate_test(task, runner.skill_aware_agent, workers, run_dir / "test_after")
            report = {"best_epoch": runner._best_checkpoint_label, "best_dev_em": runner._best_val_score,
                      "test_before": before, "test_after": after}
        report.update(training_mode=variant, p=p, planned_epochs=PLANNED_EPOCHS,
                      epoch_budget=epoch_budget, completed_epochs=0 if args.check_api else epoch_budget)
        save_json(run_dir / "summary.json", report)
        print(json.dumps(report, ensure_ascii=False), flush=True)
    finally:
        save_json(run_dir / "phase_token_usage.json", ledger.summary())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("original", "mild"),
                        help="Default: original; mild screens candidate probes in groups of four.")
    parser.add_argument("--p", type=float,
                        help="Enable mild screening and run exactly ceil(p * 5) complete epochs.")
    parser.add_argument("--split-dir", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--check-api", action="store_true",
                        help="Use one training question and one optimizer request; skip training and test.")
    run(parser.parse_args())
