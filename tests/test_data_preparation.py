import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from imu_surface.data_contract import (
    CHANNELS,
    LABEL_COLUMNS,
    MEASUREMENT_COLUMNS,
    SUBMISSION_COLUMNS,
    SURFACES,
    WINDOW_SIZE,
    DataContractError,
    canonical_window,
)
from imu_surface.data_split import PARTITIONS, Label, assign_groups
from imu_surface.prepare_data import prepare_data


def write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)


def measurements(ids):
    for series in ids:
        for index in reversed(range(WINDOW_SIZE)):
            yield f"{series}_{index}", series, index, *[series * 1000 + index] * len(CHANNELS)


@pytest.fixture
def raw(tmp_path):
    path = tmp_path / "raw"
    path.mkdir()
    labels = [
        (2 * group + offset, group, surface)
        for group in range(10)
        for offset, surface in enumerate(("a", "b"))
    ]
    write_csv(path / "y_train.csv", LABEL_COLUMNS, reversed(labels))
    write_csv(path / "X_train.csv", MEASUREMENT_COLUMNS, measurements(range(len(labels))))
    # The unlabelled source has its own ID namespace.
    write_csv(path / "X_test.csv", MEASUREMENT_COLUMNS, measurements([0]))
    write_csv(path / "sample_submission.csv", SUBMISSION_COLUMNS, [(0, "placeholder")])
    return path


def test_preparation_is_reproducible_and_group_disjoint(raw, tmp_path):
    output = tmp_path / "prepared"
    duplicate = tmp_path / "replay"
    prepare_data(raw, output, "synthetic")
    prepare_data(raw, output, "synthetic")
    prepare_data(raw, duplicate, "synthetic")
    for name in ("split.json", "audit.json"):
        assert (output / name).read_bytes() == (duplicate / name).read_bytes()

    split_bytes = (output / "split.json").read_bytes()
    split = json.loads(split_bytes)
    audit = json.loads((output / "audit.json").read_bytes())
    rows = split["series"]
    assert [row["series_id"] for row in rows] == list(range(20))
    assert split["seed"] == 42
    assert split["split_version"] == "group-split-v2"
    assert split["train_only_classes"] == []
    assert split["data_version"] == audit["data_version"]
    assert audit["split_sha256"] == hashlib.sha256(split_bytes).hexdigest()
    for name, digest in split["raw_sha256"].items():
        assert hashlib.sha256((raw / name).read_bytes()).hexdigest() == digest
    for group in range(10):
        entries = [row for row in rows if row["group_id"] == group]
        assert len(entries) == 2
        assert entries[0]["split"] == entries[1]["split"]
    assert set(audit["labels"]["group_intersections"].values()) == {0}
    assert [audit["labels"]["partitions"][p]["groups"] for p in PARTITIONS] == [6, 2, 2]
    for partition in PARTITIONS:
        assert set(audit["labels"]["partitions"][partition]["classes"]) == {"a", "b"}
    train_ids = [row["series_id"] for row in rows if row["split"] == "train"]
    labelled = audit["labelled_measurements"]
    assert labelled["order_breaks"] == 20 * (WINDOW_SIZE - 1)
    assert labelled["rows"] == 20 * WINDOW_SIZE
    assert labelled["train_reference"]["rows"] == len(train_ids) * WINDOW_SIZE
    channel = labelled["train_reference"]["channels"][CHANNELS[0]]
    assert channel["min"] == min(train_ids) * 1000
    assert channel["max"] == max(train_ids) * 1000 + WINDOW_SIZE - 1
    assert "train_reference" not in audit["kaggle_test_measurements"]


def test_group_assignment_is_independent_of_label_order():
    labels = {group: Label(group, "a" if group < 5 else "b") for group in range(10)}
    assignment = assign_groups(labels)
    assert assignment == assign_groups(dict(reversed(list(labels.items()))))
    for partition in PARTITIONS:
        assert {
            label.surface for label in labels.values() if assignment[label.group_id] == partition
        } == {"a", "b"}


def test_missing_class_support_fails_closed():
    labels = {group: Label(group, "rare" if group < 2 else "common") for group in range(6)}
    with pytest.raises(DataContractError, match="fewer than three groups: rare"):
        assign_groups(labels)


def test_official_single_session_hard_tiles_stays_in_train(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    labels = [
        (series, group, surface)
        for series, (group, surface) in enumerate(
            (group, surface)
            for group in range(10)
            for surface in sorted(SURFACES)
            if surface != "hard_tiles" or group == 0
        )
    ]
    write_csv(raw / "y_train.csv", LABEL_COLUMNS, labels)
    write_csv(raw / "X_train.csv", MEASUREMENT_COLUMNS, measurements(range(len(labels))))
    write_csv(raw / "X_test.csv", MEASUREMENT_COLUMNS, measurements([0]))
    write_csv(raw / "sample_submission.csv", SUBMISSION_COLUMNS, [(0, "placeholder")])
    output = tmp_path / "prepared"
    prepare_data(raw, output, "career-con-2019")

    split = json.loads((output / "split.json").read_bytes())
    audit = json.loads((output / "audit.json").read_bytes())
    assert split["train_only_classes"] == audit["train_only_classes"] == ["hard_tiles"]
    assert {row["split"] for row in split["series"] if row["group_id"] == 0} == {"train"}
    for partition, summary in audit["labels"]["partitions"].items():
        assert summary["classes"]["hard_tiles"] == (1 if partition == "train" else 0)
        assert all(summary["classes"][surface] > 0 for surface in SURFACES - {"hard_tiles"})
    assert set(audit["labels"]["group_intersections"].values()) == {0}
    with pytest.raises(DataContractError, match="fewer than three groups: hard_tiles"):
        prepare_data(raw, tmp_path / "strict", "synthetic")


def test_canonical_window_keeps_channel_order_and_removes_ids():
    samples = [(i, [10 * i + j for j in range(len(CHANNELS))]) for i in range(WINDOW_SIZE)]
    window = canonical_window(reversed(samples))
    assert len(window) == WINDOW_SIZE
    assert window[0] == tuple(float(j) for j in range(len(CHANNELS)))
    assert window[-1][-1] == 10 * (WINDOW_SIZE - 1) + len(CHANNELS) - 1
    with pytest.raises(DataContractError, match="duplicate measurement_number"):
        canonical_window([samples[0], *samples])


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("schema", "expected columns"),
        ("row_width", "unexpected CSV row width"),
        ("missing_sensor", "missing or invalid"),
        ("nonfinite", "non-finite value"),
        ("duplicate_row_id", "duplicate row_id"),
        ("duplicate_index", "duplicate measurement"),
        ("index_range", "measurement_number must"),
        ("short_window", "distinct measurements"),
        ("missing_label", "unmatched measurement series_id"),
        ("duplicate_label", "duplicate label"),
        ("unexpected_submission_series", "unmatched measurement series_id"),
    ],
)
def test_invalid_inputs_leave_no_output(raw, tmp_path, case, message):
    test_csv = raw / "X_test.csv"
    rows = list(measurements([0]))
    columns = MEASUREMENT_COLUMNS
    if case == "schema":
        columns = (*columns[:-1], "wrong")
    elif case == "row_width":
        rows[0] = rows[0][:-1]
    elif case in {"missing_sensor", "nonfinite"}:
        rows[0] = (*rows[0][:-1], "" if case == "missing_sensor" else "inf")
    elif case == "duplicate_row_id":
        rows[1] = (rows[0][0], *rows[1][1:])
    elif case == "duplicate_index":
        rows[1] = (*rows[1][:2], rows[0][2], *rows[1][3:])
    elif case == "index_range":
        rows[0] = (*rows[0][:2], WINDOW_SIZE, *rows[0][3:])
    elif case == "short_window":
        rows.pop()
    elif case == "unexpected_submission_series":
        write_csv(raw / "sample_submission.csv", SUBMISSION_COLUMNS, [(9, "placeholder")])
    else:
        labels_file = raw / "y_train.csv"
        lines = labels_file.read_text().splitlines(keepends=True)
        if case == "missing_label":
            del lines[-1]
        else:
            lines.append(lines[-1])
        labels_file.write_text("".join(lines))
    write_csv(test_csv, columns, rows)
    output = tmp_path / "prepared"
    with pytest.raises(DataContractError, match=message):
        prepare_data(raw, output, "synthetic")
    assert not output.exists()


def test_existing_bundle_is_preserved_if_raw_bytes_change(raw, tmp_path):
    output = tmp_path / "prepared"
    prepare_data(raw, output, "synthetic")
    original_split = (output / "split.json").read_bytes()
    write_csv(raw / "sample_submission.csv", SUBMISSION_COLUMNS, [(0, "new placeholder")])
    with pytest.raises(DataContractError, match="existing bundle differs"):
        prepare_data(raw, output, "synthetic")
    assert (output / "split.json").read_bytes() == original_split


def test_official_source_rejects_an_unexpected_vocabulary(raw, tmp_path):
    with pytest.raises(DataContractError, match="unexpected class vocabulary"):
        prepare_data(raw, tmp_path / "prepared", "career-con-2019")


def test_audit_test_cli_accepts_test_csv_alone(tmp_path):
    path = tmp_path / "X_test.csv"
    write_csv(path, MEASUREMENT_COLUMNS, measurements([9, 10]))
    result = subprocess.run(
        [sys.executable, "-m", "imu_surface.prepare_data", "audit-test", "--input", str(path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    output = tmp_path / "data/test-audit"
    report = json.loads((output / "audit.json").read_bytes())
    assert "Prepared" in result.stdout
    assert report["measurements"]["windows"] == 2
    assert report["input_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert report["submission_series_check"] == "not_run_without_sample_submission"
    assert sorted(p.name for p in Path(output).iterdir()) == ["audit.json"]
