"""Single-turn SearchQA on the fixed 400/200/1400 split, scored by EM and F1."""

import json
import re
import string
from collections import Counter
from pathlib import Path

from grasp import Rollout, Task
from grasp.usage import usage_context

SYSTEM_PROMPT = """You are an expert question answering agent.

## Task Format
You will receive a CONTEXT containing document passages and a QUESTION.
Read the context carefully and answer the question based on the information provided.

## Answer Format
Think step by step, then provide your final answer inside <answer>...</answer> tags.
Keep your answer concise — typically a few words or a short phrase.
Do not repeat the question. Do not include unnecessary explanation in the answer tags.

Example:
<answer>Abraham Lincoln</answer>
"""

# GRASP calls the training pool "dev" and its checkpoint selection split "val".
_SPLITS = {"dev": ("train", 400), "val": ("val", 200), "test": ("test", 1400)}
_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
_PUNCTUATION = str.maketrans("", "", string.punctuation)


def truncate_context(context: str, max_chars: int = 6000) -> str:
    if len(context) <= max_chars:
        return context
    result = ""
    for passage in context.split("[DOC]"):
        candidate = result + "[DOC]" + passage if result else passage
        if len(candidate) > max_chars:
            break
        result = candidate
    return result or (context[:max_chars] + "\n...[truncated]")


def build_messages(question: str, context: str) -> list:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"## Context\n{truncate_context(context)}\n\n## Question\n{question}"},
    ]


def normalize_answer(answer: str) -> str:
    text = answer.lower().translate(_PUNCTUATION)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def extract_answer(response: str) -> str:
    matches = _ANSWER.findall(response)
    if matches:
        return matches[-1].strip()
    return next((line.strip() for line in reversed(response.splitlines()) if line.strip()), "")


def score_response(response: str, answers: list) -> dict:
    prediction = extract_answer(response)
    pred = normalize_answer(prediction)
    references = [normalize_answer(answer) for answer in answers]
    predicted_tokens = pred.split()
    counts = Counter(predicted_tokens)
    best_f1 = 0.0
    for ref in references:
        reference_tokens = ref.split()
        if not predicted_tokens and not reference_tokens:
            best_f1 = 1.0
            break
        overlap = sum((counts & Counter(reference_tokens)).values())
        if overlap:
            precision = overlap / len(predicted_tokens)
            recall = overlap / len(reference_tokens)
            best_f1 = max(best_f1, 2 * precision * recall / (precision + recall))
    return {
        "predicted_answer": prediction,
        "gold_answers": answers,
        "em": float(pred in references),
        "f1": best_f1,
        "sub_em": float(any(ref in pred or pred in ref for ref in references)),
    }


class SearchQATask(Task):
    name = "searchqa"
    updater_task_family = "single-turn short-answer question answering from supplied search snippets"
    updater_guidance = (
        "The agent gets one question and static document snippets, with one call to answer. "
        "Use the recorded question, response, and grading outcome to identify a reusable edit. "
        "The agent cannot issue tool calls or receive further observations."
    )
    updater_failure_examples = (
        "  wrong_entity_for_clue — selected an entity mentioned near the answer\n"
        "  wrong_answer_type — supplied a place when the question requested a person\n"
        "  extra_text_in_answer — included explanation inside the final answer tags"
    )

    def __init__(self, split_dir):
        self.split_dir = Path(split_dir)
        self._splits = {}
        self._ids = set()

    def samples(self, split: str) -> list:
        if split in self._splits:
            return self._splits[split]
        directory, expected_size = _SPLITS[split]
        path = self.split_dir / directory / "items.json"
        with path.open(encoding="utf-8") as handle:
            items = json.load(handle)
        if not isinstance(items, list) or len(items) != expected_size:
            raise ValueError(f"{path} must contain {expected_size} SearchQA items")
        samples = []
        split_ids = set()
        for index, item in enumerate(items):
            if not isinstance(item, dict) or not all(
                isinstance(item.get(field), str) for field in ("id", "question", "context")
            ):
                raise ValueError(f"Invalid id, question, or context in {path} at row {index}")
            sample_id = item["id"]
            if not sample_id or sample_id in self._ids or sample_id in split_ids:
                raise ValueError(f"Empty or duplicate SearchQA id {sample_id!r} at {path}:{index}")
            answers = item.get("answers")
            if not isinstance(answers, list) or not answers or not all(isinstance(a, str) for a in answers):
                raise ValueError(f"Invalid SearchQA references for {sample_id} in {path}")
            split_ids.add(sample_id)
            # GRASP's classifier reads description and answer from training log entries.
            samples.append(dict(item, description=item["question"], answer=answers, type="searchqa"))
        self._ids.update(split_ids)
        self._splits[split] = samples
        return samples

    def rollout(self, sample, agent) -> Rollout:
        history = build_messages(sample["question"], sample["context"])
        with usage_context(question_id=sample["id"]):
            response = agent.inference(history)
        scores = score_response(response, sample["answers"])
        answer = scores["predicted_answer"]
        history.append({"role": "agent", "content": response})
        return Rollout(
            history=history,
            agent_actions=[response],
            answer=answer,
            status="completed",
            raw={**scores, "response": response, "reported_answer": answer, "agent_ok": True},
        )

    def evaluate(self, sample, rollout: Rollout) -> bool:
        return bool(rollout.raw["em"])
