"""Repeat the Dream P2′ position-temperature selection on the paper's training questions."""

import argparse
import csv
from pathlib import Path

from remarl.data.prepare import load_prepared
from remarl.evaluation import evaluate
from remarl.io import save_json
from remarl.protocols.scoring import Scorer
from remarl.runtime import Generator, backbone_spec, check_prepared_backbone
from remarl.sampling import P2Scores

QUESTIONS = Path(__file__).resolve().parents[2] / "results/dream/calibration-questions.csv"
TEMPERATURES = (0, 0.05, 0.1, 0.25, 0.5, 1, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    rows, manifest = load_prepared(args.data)
    domain = manifest["domain"]
    spec = backbone_spec(args.model)
    check_prepared_backbone(manifest, spec)
    if spec["kind"] != "dream" or manifest["answer_length"] != 256:
        raise ValueError("Expected Dream data with 256 answer positions")
    with QUESTIONS.open() as stream:
        plan = [row for row in csv.DictReader(stream) if row["domain"] == domain]
    by_id = {row.get("source_id", row.get("task_id")): row for row in rows["train"]}
    ids = [r["question_id"] for r in plan]
    if len(ids) != 256 or len(set(ids)) != len(ids) or not all(i in by_id for i in ids):
        raise ValueError("The prepared training set does not contain the calibration questions")
    selected = [by_id[i] for i in ids]
    noise_indices = [int(row["noise_index"]) for row in plan]
    engine = Generator(args.model, P2Scores(), args.device, "torch", manifest["required_canvas"])
    scorer = Scorer(engine.tokenizer, domain)
    scores = {}
    try:
        for tau in TEMPERATURES:
            engine.policy = P2Scores(tau).to(args.device).eval()
            summary = evaluate(
                engine,
                scorer,
                selected,
                args.output / f"tau-{tau:g}",
                nfe=8,
                seeds=[701],
                identity=dict(
                    method="p2-prime",
                    position_temperature=tau,
                    retention_bonus=0.0,
                    split="train",
                    question_ids=ids,
                    data_sha256=manifest["rows_sha256"],
                    backbone=spec,
                    backend="torch",
                ),
                batch_size=8,
                noise_indices=noise_indices,
            )
            scores[tau] = summary["accuracy"]
    finally:
        scorer.close()
    best = max(TEMPERATURES, key=lambda tau: (scores[tau], -abs(tau - 1)))
    save_json(args.output / "selection.json", dict(temperature=best, training_accuracy=scores))
    print(f"{domain}: selected position temperature {best:g}")


if __name__ == "__main__":
    main()
