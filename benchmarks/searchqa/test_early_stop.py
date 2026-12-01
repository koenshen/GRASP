"""Regression checks for SearchQA probe pruning and whole-epoch budgets."""
import contextlib
import io
import json
import os
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from grasp.cycle import SkillCycleRunner
from grasp.probe_screen import ProbePruned, ProbeScreen
from grasp.task import Rollout
from . import run, task


class ProbeScreenTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.panel = [{"id": f"q{i}"} for i in range(12)]
        self.failed = {row["id"] for row in self.panel[:4]}
        self.correct_ids = set()
        self.statuses = {}
        self.requested = []

        def rollout(sample, agent):
            qid = sample["id"]
            self.requested.append(qid)
            return Rollout(status=self.statuses.get(qid, "completed")), qid in self.correct_ids

        cfg = {"agent": {"module": "object"}, "cycle": {"epochs": 1, "update_every": 12,
               "probe_early_stop": True, "probe_screen_batch_size": 4, "grpo_k": 2},
               "skills": {"base_dir": directory.name}}
        with patch("grasp.cycle.build_agent", return_value=object()), patch.object(task.SearchQATask, "samples", return_value=self.panel):
            self.runner = SkillCycleRunner(cfg, Path(directory.name), task.SearchQATask(directory.name))
        self.runner._rollout = rollout

    def evaluate(self, best=0, baseline_regressions=0, baseline_fixes=0, screened=True):
        observe = lambda qid, correct: None
        screen = ProbeScreen(order=self.panel, baseline_fixes=baseline_fixes,
                             baseline_regressions=baseline_regressions, best_adjusted=best,
                             batch_size=4, observe=observe)
        proposal = {"action": "ADD", "name": "try", "description": "", "content": "try"}
        return self.runner._eval_candidate(proposal, self.panel, self.failed,
                                           screen=screen if screened else None)

    def test_tie_cannot_overtake_existing_winner_or_zero(self):
        passing = {row["id"] for row in self.panel[4:]}
        for fixes in (0, 3):
            with self.subTest(fixes=fixes):
                self.correct_ids = passing | {row["id"] for row in self.panel[:fixes]}
                self.requested.clear()
                with self.assertRaises(ProbePruned) as rejection:
                    self.evaluate(best=fixes)
                self.assertEqual(rejection.exception.detail["upper_bound"], fixes)
                self.assertEqual(rejection.exception.detail["reason"], "score_bound")
                self.assertCountEqual(self.requested, [row["id"] for row in self.panel[:4]])
                self.assertEqual(self.evaluate(screened=False)[0], fixes)

    def test_regression_over_budget_stops_even_with_positive_score(self):
        self.correct_ids = {row["id"] for row in self.panel} - {"q4"}
        with self.assertRaises(ProbePruned) as rejection:
            self.evaluate()
        self.assertEqual(rejection.exception.detail["reason"], "regression_budget")
        self.assertCountEqual(self.requested, [row["id"] for row in self.panel[:8]])
        # At equality, this regression is allowed; collect the entire winner for revision.
        self.requested.clear()
        result = self.evaluate(baseline_regressions=1)
        self.assertCountEqual(self.requested, [row["id"] for row in self.panel])
        self.assertEqual(result[:4], (3, 4, 1, 0))
        self.assertEqual([row["sample_id"] for row in result[4]], ["q4"])

    def test_invalid_action_penalty_can_make_best_possible_score_a_tie(self):
        self.correct_ids = {row["id"] for row in self.panel} - {"q4"}
        self.statuses = {"q4": "agent invalid action"}
        with self.assertRaises(ProbePruned) as rejection:
            self.evaluate(best=3, baseline_regressions=1)
        self.assertEqual(rejection.exception.detail["upper_bound"], 3)
        self.assertCountEqual(self.requested, [row["id"] for row in self.panel[:8]])

    def check_revision(self, better):
        def add(name):
            return {"action": "ADD", "name": name, "content": name, "description": name}

        queried = {}

        def replay(sample, agent):
            snapshot = agent.skill_repo.snapshot()
            name = snapshot[0]["name"] if snapshot else "current"
            qid = sample["id"]
            queried.setdefault(name, []).append(qid)
            correct = qid != "q4" and (name != "current" or qid not in self.failed)
            if name == "repaired" and better:
                correct = True
            return Rollout(status="completed"), correct

        self.runner._rollout = replay
        entries = [{"sample_id": row["id"], "is_correct": row["id"] not in self.failed}
                   for row in self.panel]
        with contextlib.ExitStack() as stack:
            # Most easy items occur first in the native panel. The current library misses
            # q0–q4; after the first edit rescues q0–q3, the order must still stay frozen.
            panel = self.panel[5:] + self.panel[:5]
            stack.enter_context(patch.object(self.runner, "_build_probe_set",
                                             return_value=(panel, self.failed)))
            updater = self.runner.updater
            stack.enter_context(patch.object(updater, "classify_failures", return_value=({}, {})))
            stack.enter_context(patch.object(updater, "diagnose", return_value={}))
            stack.enter_context(patch.object(updater, "propose", side_effect=[[add("first")], [add("tie")]]))
            revise = stack.enter_context(patch.object(updater, "revise", return_value=[add("repaired")]))
            with contextlib.redirect_stdout(io.StringIO()):
                applied, _, _, _ = self.runner._grpo_skill_update(entries, entries, {}, 0, 0)
        self.assertEqual([row["name"] for row in applied], ["repaired" if better else "first"])
        self.assertEqual([row["sample_id"] for row in revise.call_args.args[1]], ["q4"])
        self.assertEqual(len(queried["current"]), 12)
        for label in ("first", "tie", "repaired"):
            self.assertCountEqual(queried[label][:4], self.failed)
        self.assertEqual(len(queried["first"]), 12)
        self.assertLess(len(queried["tie"]), 12)
        self.assertEqual(len(queried["repaired"]), 12 if better else len(queried["tie"]))

    def test_revision_higher_than_first_winner(self):
        self.check_revision(better=True)

    def test_revision_tied_with_first_winner(self):
        self.check_revision(better=False)


class EpochBudgetTests(unittest.TestCase):
    def test_native_validation_and_best_restoration_for_each_mode(self):
        # The second epoch should win even though the library is edited again afterwards.
        def write_skill(runner, *args, epoch, **kwargs):
            repo = runner.skill_repo
            edit = repo.modify if epoch else repo.add
            edit("stage", "fixture", f"marker-epoch-{epoch}")
            return [], [], [], {}

        def answer(client, history, tools=None):
            prompt = history[-1]["content"]
            return "<answer>ok</answer>" if "marker-epoch-1" in prompt else "<answer>miss</answer>"

        sizes = {"dev": ("train", 2), "val": ("val", 2), "test": ("test", 2)}
        env = {"OPENAI_COMPATIBLE_MODEL": "fixture", "OPENAI_COMPATIBLE_API_KEY": "fixture",
               "OPENAI_COMPATIBLE_BASE_URL": "http://invalid.invalid",
               "SKILLOPT_WORKERS": "2", "TARGET_OPENAI_COMPATIBLE_MAX_TOKENS": "111",
               "OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS": "222"}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder, size in sizes.values():
                parent = root / folder
                parent.mkdir()
                examples = [{"id": f"{folder}-{i}", "question": f"q{i}", "context": "data",
                             "answers": ["ok"]} for i in range(size)]
                (parent / "items.json").write_text(json.dumps(examples))
            for mode, p, budget in ((None, None, 5), ("mild", None, 5),
                                    (None, .5, 3), (None, .75, 4)):
                with self.subTest(mode=mode, p=p):
                    out = root / f"output-{mode}-{p}"
                    args = Namespace(split_dir=root, output_root=out, check_api=False, mode=mode, p=p)
                    with contextlib.ExitStack() as stack:
                        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                        stack.enter_context(patch.dict(os.environ, env))
                        stack.enter_context(patch.dict(task._SPLITS, sizes))
                        stack.enter_context(patch.object(SkillCycleRunner, "_grpo_skill_update", write_skill))
                        stack.enter_context(patch("grasp.agents.openai_chat.OpenAIChatAgent.inference", answer))
                        run.run(args)
                    saved, = out.iterdir()
                    report = json.loads((saved / "summary.json").read_text())
                    self.assertEqual(report["best_epoch"], 1)
                    self.assertEqual(report["test_before"]["em"], 0)
                    self.assertEqual(report["test_after"]["em"], 1)
                    for phase in ("test_before", "test_after"):
                        ids = [json.loads(line)["sample_id"] for line
                               in (saved / phase / "predictions.jsonl").read_text().splitlines()]
                        self.assertEqual(ids, ["test-0", "test-1"])
                    val = json.loads((saved / "val_scores.json").read_text())
                    self.assertEqual([row["epoch"] for row in val], ["baseline", *range(budget)])
                    self.assertEqual([row["n_total"] for row in val], [2] * (1 + budget))
                    self.assertEqual(len(list(saved.glob("epoch_*"))), budget)


if __name__ == "__main__":
    unittest.main()
