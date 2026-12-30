"""Audit Full SVS training and checkpoint logs using the Python standard library."""

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
SCHEDULE = [1, *range(5, 51, 5)]
POLICIES = ("original", "aligned", "last")


def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def group(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["head"], int(row["seed"])].append(row)
    return grouped


def same(a, b):
    assert math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-7), (a, b)


def best(rows, key):
    # max returns the first maximum in chronological order.
    return max(rows, key=lambda r: float(r[key]))


def main():
    curves = group(read("epochs.csv"))
    runs = group(read("runs.csv"))
    validation = group(read("validation_replay.csv"))
    tests = group(read("selection_sensitivity.csv"))
    assert len(curves) == 69 and curves.keys() == runs.keys()
    assert len(validation) == 21 and validation.keys() == tests.keys()
    assert set(tests).issubset(curves)

    print("Head        Seed   Epoch   Val peak   Val last   Report val   Report test")
    for key, rows in curves.items():
        run, = runs[key]
        assert int(run["epochs"]) == 50 and int(run["updates"]) == 800
        assert [int(r["epoch"]) for r in rows] == list(range(1, 51))
        assert all(int(r["skipped_updates_cumulative"]) == 0 for r in rows)
        assert all(math.isfinite(float(r["train_loss"])) for r in rows)
        scored = [r for r in rows if r["val_event_ap25"]]
        assert [int(r["epoch"]) for r in scored] == SCHEDULE
        chosen, = [r for r in rows if r["selected"] == "1"]
        assert chosen == best(scored, "val_event_ap25")
        assert chosen["epoch"] == run["selected_epoch"]
        same(chosen["val_event_ap25"], run["selection_val_ap25"])
        same(scored[-1]["val_event_ap25"], run["last_val_ap25"])
        fields = ("selection_val_ap25", "last_val_ap25", "report_val_ap25", "test_event_ap25")
        print(f"{key[0]:12} {key[1]:3d} {chosen['epoch']:>7}", *[
            f"{float(run[k]):10.5f}" for k in fields
        ])

    print("\nMean test event AP25 by checkpoint policy")
    print("Head          Original    Aligned    Last")
    for key, checks in validation.items():
        assert [int(r["epoch"]) for r in checks] == SCHEDULE
        epochs = {r["epoch"]: r for r in curves[key]}
        for row in checks:
            same(row["replay_selection_val_ap25"], epochs[row["epoch"]]["val_event_ap25"])
        expected = {
            "original": runs[key][0]["selected_epoch"],
            "aligned": best(checks, "report_val_ap25")["epoch"],
            "last": "50",
        }
        assert [t["rule"] for t in tests[key]] == list(POLICIES)
        for entry in tests[key]:
            assert entry["epoch"] == expected[entry["rule"]]
            ref = next(r for r in checks if r["epoch"] == entry["epoch"])
            same(ref["report_val_ap25"], entry["report_val_ap25"])
            if entry["rule"] == "original":
                for metric in ("report_val_ap25", "test_event_ap25", "test_event_ap50",
                               "test_event_recall", "test_event_f1", "test_fp_per_hour"):
                    same(entry[metric], runs[key][0][metric])
    for head in sorted({k[0] for k in tests}):
        values = [mean(float(t["test_event_ap25"]) for s in range(3)
                       for t in tests[head, s] if t["rule"] == rule) for rule in POLICIES]
        print(f"{head:12}", *(f"{x:9.5f}" for x in values))
    print("\nVerified 69 training curves and 21 checkpoint replays.")


if __name__ == "__main__":
    main()
