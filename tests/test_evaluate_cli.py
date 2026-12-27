import json

import pytest
from synthetic import make_trajectory

from fall_detection.cli import main
from fall_detection.io.cache import SCHEMA_VERSION, CacheMeta, write_cache


def _write_cache(path, sequence, model_name, trajectory, *, n_frames=None):
    write_cache(
        trajectory,
        CacheMeta(
            schema_version=SCHEMA_VERSION,
            video_path=f"{sequence}.mp4",
            video_sha1="0" * 40,
            fps=30.0,
            width=640,
            height=480,
            n_frames=len(trajectory) if n_frames is None else n_frames,
            model_name=f"{model_name}.pt",
            ultralytics_version="8.4.x",
            tracker_yaml="bytetrack.yaml",
            conf=0.25,
            iou=0.5,
            device="cpu",
        ),
        path,
    )


def test_evaluate_command_reproduces_metrics_from_real_caches(tmp_path):
    """Removing cache loading, GT conversion, or event matching must fail."""
    model_name = "yolo26n-pose"
    model_dir = tmp_path / "cache" / model_name
    _write_cache(
        model_dir / "fall-01.parquet",
        "fall-01",
        model_name,
        make_trajectory([("stand", 2.0), ("to:lie", 0.6), ("lie", 3.0)], fps=30.0),
    )
    _write_cache(
        model_dir / "adl-01.parquet",
        "adl-01",
        model_name,
        make_trajectory([("walk", 5.0)], fps=30.0, seed=1),
    )

    annotations = tmp_path / "falls.csv"
    annotations.write_text(
        "fall-01,60,0\nfall-01,78,1\nfall-01,165,1\n", encoding="utf-8"
    )
    splits = tmp_path / "splits.yaml"
    splits.write_text(
        "seed: 42\n"
        "tune:\n  falls: []\n  adls: []\n"
        "test:\n  falls: [fall-01]\n  adls: [adl-01]\n",
        encoding="utf-8",
    )
    output = tmp_path / "evaluation.json"

    try:
        return_code = main(
            [
                "evaluate",
                "--cache-root",
                str(tmp_path / "cache"),
                "--annotations",
                str(annotations),
                "--splits",
                str(splits),
                "--config",
                "config.yaml",
                "--model",
                model_name,
                "--out",
                str(output),
            ]
        )
    except SystemExit as exc:
        return_code = int(exc.code)

    assert return_code == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["protocol"] == {
        "split": "test",
        "tol_s": 0.5,
        "n_falls": 1,
        "n_adls": 1,
    }
    assert report["models"][model_name]["metrics"] == {
        "tol_s": 0.5,
        "tp": 1,
        "fp": 0,
        "fn": 0,
        "precision": 1.0,
        "recall": 1.0,
        "f1": 1.0,
        "video_level_specificity": 1.0,
        "n_videos": 2,
        "n_adl_videos": 1,
    }
    assert report["models"][model_name]["failure_cases"] == {
        "fp": [],
        "fn": [],
    }


def _evaluate(tmp_path):
    return main(
        [
            "evaluate",
            "--cache-root",
            str(tmp_path),
            "--annotations",
            str(tmp_path / "falls.csv"),
            "--splits",
            str(tmp_path / "splits.yaml"),
            "--model",
            "synthetic",
            "--out",
            str(tmp_path / "evaluation.json"),
        ]
    )


@pytest.mark.parametrize(
    ("falls", "adls", "tune", "bad_name"),
    [
        (["fall-01", "fall-02"], ["adl-01"], [], "fall-02"),
        (["fall-01", "fall-03"], ["adl-01"], [], "fall-03"),
        (["fall-01", "fall-01"], ["adl-01"], [], "fall-01"),
        (["fall-01"], ["adl-01", "adl-01"], [], "adl-01"),
        (["fall-01"], ["fall-01"], [], "fall-01"),
        (["fall-01"], ["adl-01"], ["fall-01"], "fall-01"),
    ],
    ids=["missing", "no-event", "duplicate-fall", "duplicate-adl", "both", "tune"],
)
def test_evaluate_rejects_incomplete_or_repeated_sequences(
    tmp_path, falls, adls, tune, bad_name
):
    """Skipping a missing fall or double counting a sequence biases recall."""
    annotations = tmp_path / "falls.csv"
    annotations.write_text("fall-01,60,0\nfall-03,60,-1\n", encoding="utf-8")
    splits = tmp_path / "splits.yaml"
    splits.write_text(
        json.dumps(
            {
                "tune": {"falls": tune, "adls": []},
                "test": {"falls": falls, "adls": adls},
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "evaluation.json"
    # No cache is present. Input errors must be reported before reading a cache.
    with pytest.raises(ValueError, match=bad_name):
        _evaluate(tmp_path)
    assert not output.exists()


def test_evaluate_without_predictions_reports_undefined_metrics(tmp_path, capsys):
    model = "synthetic"
    _write_cache(
        tmp_path / model / "fall-01.parquet",
        "fall-01",
        model,
        make_trajectory([("walk", 2.0)], fps=30.0),
    )
    annotations = tmp_path / "falls.csv"
    annotations.write_text("fall-01,10,0\nfall-01,50,1\n", encoding="utf-8")
    splits = tmp_path / "splits.yaml"
    splits.write_text("test: {falls: [fall-01], adls: []}\n", encoding="utf-8")
    output = tmp_path / "evaluation.json"
    assert _evaluate(tmp_path) == 0
    metrics = json.loads(output.read_text(encoding="utf-8"))["models"][model]["metrics"]
    assert metrics["fn"] == 1
    assert metrics["precision"] is None and metrics["f1"] is None
    assert metrics["recall"] == 0.0
    assert "precision=N/A recall=0.000 F1=N/A" in capsys.readouterr().out


def test_evaluate_rejects_undecoded_adl_without_overwriting_previous_report(tmp_path):
    empty = make_trajectory([("walk", 1.0)], fps=30.0).iloc[:0]
    _write_cache(tmp_path / "synthetic/adl-01.parquet", "adl-01", "synthetic", empty)
    (tmp_path / "falls.csv").write_text("fall-01,10,0\n", encoding="utf-8")
    (tmp_path / "splits.yaml").write_text(
        "test: {falls: [], adls: [adl-01]}\n", encoding="utf-8"
    )
    output = tmp_path / "evaluation.json"
    output.write_text("previous", encoding="utf-8")
    with pytest.raises(ValueError, match="adl-01"):
        _evaluate(tmp_path)
    assert output.read_text(encoding="utf-8") == "previous"


def test_evaluate_empty_detections_and_false_alarm_keep_denominators(tmp_path, capsys):
    empty = make_trajectory([("walk", 1.0)], fps=30.0).iloc[:0]
    false_alarm = make_trajectory(
        [("stand", 2.0), ("to:lie", 0.6), ("lie", 3.0)], fps=30.0
    )
    for seq, df, frames in [
        ("fall-01", empty, 30),
        ("adl-01", empty, 30),
        ("adl-02", false_alarm, len(false_alarm)),
    ]:
        _write_cache(
            tmp_path / "synthetic" / f"{seq}.parquet",
            seq,
            "synthetic",
            df,
            n_frames=frames,
        )
    (tmp_path / "falls.csv").write_text("fall-01,10,0\n", encoding="utf-8")
    (tmp_path / "splits.yaml").write_text(
        "test: {falls: [fall-01], adls: [adl-01, adl-02]}\n", encoding="utf-8"
    )
    assert _evaluate(tmp_path) == 0
    report = json.loads((tmp_path / "evaluation.json").read_text(encoding="utf-8"))
    protocol = report["protocol"]
    metrics = report["models"]["synthetic"]["metrics"]
    assert metrics["tp"] == 0 and metrics["fp"] == 1
    assert metrics["tp"] + metrics["fn"] == protocol["n_falls"] == 1
    assert metrics["n_adl_videos"] == protocol["n_adls"] == 2
    assert metrics["n_videos"] == protocol["n_falls"] + protocol["n_adls"] == 3
    assert metrics["video_level_specificity"] == 0.5
    assert metrics["precision"] == metrics["recall"] == 0.0
    assert metrics["f1"] is None
    assert "precision=0.000 recall=0.000 F1=N/A" in capsys.readouterr().out
