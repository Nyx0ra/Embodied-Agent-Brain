"""Aggregate frozen choices, without feeding grade thresholds back to selection."""
import argparse
from collections import Counter
import json
from pathlib import Path


def followups(feedback, predictions):
    # Development-only leave-one-base-image-out diagnostic. No transformed
    # variant of the current base may teach the policy for that base.
    rows = [r for r in feedback["paired"] if r["action"]]
    result = {}
    for base in sorted({r["frame"] for r in rows}):
        train = [r for r in rows if r["frame"] != base]
        test = [r for r in rows if r["frame"] == base]
        outcomes = Counter()
        decisions = {}
        for row in test:
            reason = predictions[row["source"]]["reason"]
            peers = [r for r in train if predictions[r["source"]]["reason"] == reason]
            actions = ("enlarge", "change_side")
            # Equal counts or an unseen reason retain the detail-only reference.
            votes = {a: sum(r["followups"][a]["hit"] for r in peers) for a in actions}
            choice = max(actions, key=votes.get)
            decisions[row["source"]] = dict(reason=reason, votes=votes, choice=choice)
            outcomes["examples"] += 1
            outcomes["state_rule"] += int(row["adaptive_hit"])
            outcomes["crossfit"] += int(row["followups"][choice]["hit"])
            outcomes["side_chosen"] += int(choice == "change_side")
            outcomes["oracle"] += int(any(row["followups"][a]["hit"] for a in actions))
            for a in actions:
                outcomes[a] += int(row["followups"][a]["hit"])
        result[base] = dict(counts=dict(outcomes), decisions=decisions)
    return result


def compare(folds, shots, method):
    totals = Counter()
    comparisons = Counter()
    for j in range(9):
        for width in range(3):
            for threshold in range(3):
                grades = [f["evaluations"][j]["grades"][shots] for f in folds]
                if any(g[method] is None for g in grades):
                    comparisons["unavailable"] += 1
                    continue
                def count(key):
                    return sum(g[key]["counts"][width][threshold] for g in grades)
                delta = count(method)-count("cap/guarded")
                comparisons["win" if delta > 0 else "loss" if delta < 0 else "tie"] += 1
                if j == 0 and width == threshold == 1:
                    totals["primary"] = count(method)
                    totals["visible"] = sum(g[method]["area"] for g in grades)
    return dict(default=dict(totals) or None, versus_guarded=dict(comparisons))


def main(folder, stress):
    data = json.loads((folder/"adaptive_checked.json").read_bytes())
    previous = json.loads((folder/"guarded_utility.json").read_bytes())
    feedback = json.loads((folder/"adaptive_feedback.json").read_bytes())
    predictions = {r["raw"]: r["result"] for r in json.loads(stress.read_bytes())["cases"]}
    summary = {}
    for kit, result in data["results"].items():
        for target, folds in result["tasks"].items():
            for i, fold in enumerate(folds):
                before = previous["results"][kit]["tasks"][target][i]
                if any(before[k] != fold[k] for k in ("known", "withheld", "selection_frames", "evaluation_frames")):
                    raise ValueError("changed split")
                for shots, plans in before["plans"].items():
                    for key, plan in plans.items():
                        if plan != fold["plans"][shots][key] or any(
                            old["grades"][shots][key] != new["grades"][shots][key]
                            for old, new in zip(before["evaluations"], fold["evaluations"], strict=True)
                        ):
                            raise ValueError("baseline drift")
            summary[kit+"/"+target] = {
                n: {k: compare(folds, n, k) for k in choices if k.startswith("adaptive/")}
                for n, choices in folds[0]["plans"].items()}
    output = dict(budgets=summary, by_base=followups(feedback, predictions))
    with (folder/"adaptive_summary.json").open("x", encoding="utf8") as out:
        json.dump(output, out, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--stress", type=Path, default=Path(
        "artifacts/2026-12-13_619_target_visibility/cpu/pixels.json"))
    args = parser.parse_args()
    main(args.folder, args.stress)
