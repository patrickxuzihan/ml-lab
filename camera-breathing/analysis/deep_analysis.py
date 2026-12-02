"""Phase-5 analysis: the deep model next to the classic measurements on face-only video.

Reads the phase-5 runs and, for context, the phase-4 full-frame ladders (items.jsonl,
metrics.json and manifests; no data needed) and writes into an output directory (default
results/20261201_phase5_analysis/):

  analysis.json   every number used in notes/05-improvement.md
  tables.md       the same numbers as tables
  figures/*.png   the figures
  manifest.json   input runs, git commit and package versions

On top of the runs' own summaries it computes:

- UBFC-rPPG agreement with the uncompressed estimate for every measurement and model, with
  cluster-bootstrap CIs, and again without the subjects whose face-only crop cuts the face
  box (the crop ends above the mouth; notes/05-improvement.md section 6);
- the training curves and best epochs of the final models, and the GPUs each run used;
- how many face-only crops cut the face box in each split;
- the final models trained for 60 epochs instead of 30, next to the 30-epoch ones.

  python analysis/deep_analysis.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from breathing import compression
from breathing.runinfo import RunDir, environment_snapshot, to_jsonable

PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_DIR / "results"
RUNS = {
    "face_scamps": "20261127_scamps_face-ladders_s0",
    "face_ubfc": "20261127_ubfc_face-ladders_s0",
    "full_scamps": "20261123_scamps_ladders_s0",
    "full_ubfc": "20261123_ubfc_ladders_s0",
    "data": "20261127_scamps_deep-data_s0",
    "tune": "20261128_scamps_deep-tune_s0",
    "final": "20261128_scamps_deep-final_s0",
    "eval_scamps": "20261128_scamps_deep-eval_s0",
    "eval_ubfc": "20261128_ubfc_deep-eval_s0",
    # The same final stage trained for 60 epochs, and its evaluation. The first evaluation of
    # the 60-epoch models started before they were all trained and is incomplete; it is only
    # described, not used.
    "final_long": "20261202_scamps_deep-final-long_s0",
    "eval_scamps_long": "20261203_scamps_deep-eval-long_s0",
    "eval_scamps_long_incomplete": "20261202_scamps_deep-eval-long_s0",
}
OUT_ID = "20261201_phase5_analysis"
SERIES = ("M4", "M2", "A", "B")  # categorical slots 1-4, in this order
COLORS = {"M4": "#257de0", "M2": "#f47230", "A": "#00b894", "B": "#f2a600"}
MARKERS = {"M4": "o", "M2": "s", "A": "^", "B": "D"}
NAMES = {
    "M4": "M4 head motion (classic)",
    "M2": "M2 face color (classic)",
    "A": "A deep, uncompressed training",
    "B": "B deep, compression augmentation",
}
LADDERS = {
    "x264_crf": "H.264, CRF ladder",
    "x265_crf": "H.265, CRF ladder",
    "x264_bitrate": "H.264, video-call ladder",
    "x265_bitrate": "H.265, video-call ladder",
}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, PROJECT_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CE = _load("compression_experiment", "scripts/compression_experiment.py")
CA = _load("compression_analysis", "analysis/compression_analysis.py")


def run(key: str) -> RunDir:
    return RunDir(RESULTS, RUNS[key])


def metrics_json(key: str) -> dict:
    return json.loads((run(key).path / "metrics.json").read_text())


def setting_records(key: str) -> list[dict]:
    """ok records of one setting each, windows as dicts (classic and evaluation runs)."""
    return [r for r in CE.load_records(run(key)) if r["status"] == "ok" and "setting" in r]


def ladder_of(setting: str) -> str | None:
    for ladder in LADDERS:
        codec, kind = ladder.split("_")
        if setting.startswith(codec + "_") and (kind == "crf") == ("_crf" in setting):
            return ladder
    return None


def rung_label(setting: str) -> str:
    if setting == "source":
        return "none"
    tail = setting.split("_", 1)[1]
    return tail.replace("crf", "").replace("br", "")


def face_cut(regions: dict, crop: list) -> bool:
    """The face box reaches the crop's bottom edge: the crop ends above the mouth."""
    face = regions["boxes"]["face"]
    return face is not None and face[1] >= crop[1] - crop[0]


# ---------------------------------------------------------------------------------------
# Analysis


def scamps_section(eval_key: str = "eval_scamps") -> dict:
    ev, classic, full = (
        metrics_json(eval_key),
        metrics_json("face_scamps"),
        metrics_json("full_scamps"),
    )
    kbps = CA.median_kbps(setting_records("face_scamps"))
    rows = {}
    for setting, cell in ev["settings"].items():
        row = {"kbps": kbps.get(setting), "ladder": ladder_of(setting)}
        for m in ("M2", "M4"):
            c = classic["per_setting"][setting][m]
            row[m] = {
                k: {"value": c[k]["value"], "ci": c[k]["ci"]} for k in ("success_rate", "mae")
            }
        for v in ("A", "B"):
            row[v] = cell["metrics"][v]
        m1 = full["per_setting"].get(setting, {}).get("M1")
        row["M1_full_frame"] = None if m1 is None else {"value": m1["success_rate"]["value"],
                                                        "ci": m1["success_rate"]["ci"]}  # fmt: skip
        row["paired"] = cell["paired_success_rate"]
        rows[setting] = row
    breakdown = {lad: cells["M4"] for lad, cells in classic["breakdown"].items() if "M4" in cells}
    return {"videos": ev["videos"], "models": ev["models"], "rows": rows,
            "m4_breakdown": breakdown}  # fmt: skip


def ubfc_section(protocol_eval: dict, protocol_classic: dict) -> dict:
    classic = setting_records("face_ubfc")
    deep = setting_records("eval_ubfc")
    full = setting_records("full_ubfc")
    sources = {r["video"]: r for r in classic if r["setting"] == "source"}
    cut = sorted(v for v, r in sources.items() if face_cut(r["regions"], r["regions"]["crop"]))
    kbps = CA.median_kbps(classic)
    models = sorted({w["measure"] for w in deep[0]["windows"]})

    def agreement(records: list[dict], protocol: dict, measures, keep=None) -> dict:
        kept = [r for r in records if keep is None or r["video"] not in keep]
        con = CA.consistency(kept, protocol)
        return {s: {m: c for m, c in cells.items() if m in measures} for s, cells in con.items()}

    def by_variant(con: dict) -> dict:
        out = {}
        for s, cells in con.items():
            out[s] = {}
            for v in ("A", "B"):
                vals = [cells[m]["value"] for m in models if m.startswith(v) and m in cells]
                if vals:
                    out[s][v] = {"mean": float(np.mean(vals)), "min": min(vals), "max": max(vals)}
        return out

    result = {"subjects": len(sources), "face_cut_subjects": cut, "kbps": kbps}
    order = [s.name for s in compression.expand_ladders(protocol_classic["compression"])]
    for label, keep in (("all", None), ("without_face_cut", set(cut))):
        cls = agreement(classic, protocol_classic, ("M2", "M3", "M4"), keep)
        dp = by_variant(agreement(deep, protocol_eval, models, keep))
        result[label] = {s: {**cls[s], **dp.get(s, {})} for s in order if s in cls}
    result["M1_full_frame"] = {
        s: c.get("M1") for s, c in CA.consistency(full, protocol_classic).items()
    }
    face = metrics_json("face_ubfc")
    result["reference_windows_source"] = {
        m: {k: face["per_setting"]["source"][m][k] for k in ("n_windows", "success_rate", "mae")}
        for m in ("M2", "M4")
    }
    result["excluded_windows_source"] = face["excluded_windows_source"]
    return result


def _records(key: str) -> list[dict]:
    return [r for r in run(key).records() if r["status"] == "ok"]


def _sessions(key: str) -> list[dict]:
    manifest = json.loads((run(key).path / "manifest.json").read_text())
    return [
        {"started_utc": s["started_utc"], "device": s.get("device")} for s in manifest["sessions"]
    ]


def training_section(final_key: str = "final") -> dict:
    """Best epochs, validation results, training curves and time of a final run (and, for the
    30-epoch run, the tune run it came from)."""
    records = _records
    tune = [{k: r[k] for k in ("id", "variant", "width", "lr", "best_epoch", "best_val_loss",
                               "best_val_success_rate", "parameters")}
            for r in records("tune")]  # fmt: skip
    final = records(final_key)
    out = {
        "tune": tune,
        "chosen": metrics_json("tune").get("best"),
        "epochs": run(final_key).saved_config()["train"]["train"]["epochs"],
        "final": [],
        "curves": {},
    }
    for r in final:
        hist = r["history"]
        out["final"].append({
            "id": r["id"], "variant": r["variant"], "seed": r["seed"],
            "best_epoch": r["best_epoch"], "best_val_loss": r["best_val_loss"],
            "best_val_success_rate": r["best_val_success_rate"],
            "minutes": sum(h[4] for h in hist) / 60,
        })  # fmt: skip
        out["curves"][r["id"]] = {"epoch": [h[0] for h in hist], "val_loss": [h[2] for h in hist],
                                  "val_success": [h[3] for h in hist],
                                  "train_loss": [h[1] for h in hist]}  # fmt: skip
    for v in ("A", "B"):
        rows = [f for f in out["final"] if f["variant"] == v]
        out[f"final_{v}"] = {
            "best_epochs": sorted(f["best_epoch"] for f in rows),
            "val_success_rate": [f["best_val_success_rate"] for f in rows],
            "val_loss": [f["best_val_loss"] for f in rows],
        }
    minutes = [f["minutes"] for f in out["final"]]
    out["final_minutes"] = {"median": float(np.median(minutes)), "total": float(np.sum(minutes))}
    tune_minutes = [sum(h[4] for h in r["history"]) / 60 for r in records("tune")]
    out["tune_minutes_total"] = float(np.sum(tune_minutes))
    keys = ("tune", "final", "eval_scamps", "eval_ubfc") if final_key == "final" else (
        final_key, "eval_scamps_long", "eval_scamps_long_incomplete")  # fmt: skip
    out["devices"] = {key: _sessions(key) for key in keys}
    return out


def incomplete_evaluation() -> dict:
    """What the incomplete first evaluation of the 60-epoch models covered."""
    key = "eval_scamps_long_incomplete"
    records = [r for r in run(key).records() if r["status"] == "ok"]
    return {"models": run(key).saved_config()["models"],
            "videos": len({r["video"] for r in records}), "records": len(records)}  # fmt: skip


def epochs_comparison(short: dict, long: dict) -> dict:
    """Per setting, the success rates and paired differences of the 30- and 60-epoch models."""
    out = {}
    for setting, row in short["rows"].items():
        other = long["rows"][setting]
        out[setting] = {
            "M4": row["M4"]["success_rate"],
            "A30": row["A"]["success_rate"], "A60": other["A"]["success_rate"],
            "B30": row["B"]["success_rate"], "B60": other["B"]["success_rate"],
            "B-M4_30": row["paired"].get("B-M4"), "B-M4_60": other["paired"].get("B-M4"),
            "B-A_30": row["paired"].get("B-A"), "B-A_60": other["paired"].get("B-A"),
        }  # fmt: skip
    return out


def crops_section() -> dict:
    data = [r for r in run("data").records() if r["status"] == "ok"]
    out = {}
    for split in ("test", "validation", "train"):
        rows = [r for r in data if r["split"] == split]
        out[split] = {
            "videos": len(rows),
            "face_cut": sum(face_cut(r["regions"], r["crop"]) for r in rows),
            "head_still": sum(bool(r["head_still"]) for r in rows),
        }
    for key in ("face_scamps", "face_ubfc"):
        src = [r for r in setting_records(key) if r["setting"] == "source"]
        cut = sum(face_cut(r["regions"], r["regions"]["crop"]) for r in src)
        out[key] = {"videos": len(src), "face_cut": cut}
    dm = metrics_json("data")
    out["data_run"] = {"splits": dm["splits"], "seconds_per_video": dm["seconds_per_video"]}
    return out


def analyse() -> dict:
    protocol_eval = run("eval_ubfc").saved_config()["protocol"]
    protocol_classic = run("face_ubfc").saved_config()["protocol"]
    scamps, scamps_60 = scamps_section(), scamps_section("eval_scamps_long")
    return {
        "inputs": RUNS,
        "scamps": scamps,
        "scamps_60_epochs": scamps_60,
        "epochs_30_vs_60": epochs_comparison(scamps, scamps_60),
        "ubfc": ubfc_section(protocol_eval, protocol_classic),
        "training": training_section(),
        "training_60_epochs": training_section("final_long"),
        "incomplete_60_epoch_evaluation": incomplete_evaluation(),
        "crops": crops_section(),
    }


# ---------------------------------------------------------------------------------------
# Tables


def _pct(cell, digits: int = 1) -> str:
    if cell is None:
        return "–"
    if "mean" in cell:
        mean, lo, hi = (100 * cell[k] for k in ("mean", "min", "max"))
        return f"{mean:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"
    if cell.get("value") is None:
        return "–"
    lo, hi = cell["ci"]
    return f"{100 * cell['value']:.{digits}f} [{100 * lo:.{digits}f}, {100 * hi:.{digits}f}]"


def _num(cell, digits: int = 2) -> str:
    if cell is None:
        return "–"
    if "mean" in cell:
        return f"{cell['mean']:.{digits}f} [{cell['min']:.{digits}f}, {cell['max']:.{digits}f}]"
    lo, hi = cell["ci"]
    return f"{cell['value']:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def tables(result: dict) -> str:
    sc, ub, tr, cr = result["scamps"], result["ubfc"], result["training"], result["crops"]
    lines = [
        "# Phase-5 analysis tables",
        "",
        "M2 and M4: point value [95% CI] (cluster bootstrap over subjects). A and B: mean over "
        "five seeds [min, max]. Inputs: " + ", ".join(f"`{v}`" for v in RUNS.values()) + ".",
        "",
        f"## SCAMPS test set ({sc['videos']} videos): success rate (%)",
        "",
        "M1 (full frame, phase 4) for context: the same videos with the shoulders in view.",
        "",
        "| Setting | Median kbps | M2 | M4 | A | B | M1 full frame |",
        "|---|---|---|---|---|---|---|",
    ]
    for s, row in sc["rows"].items():
        k = "–" if row["kbps"] is None else f"{row['kbps']:.0f}"
        lines.append(
            f"| {s} | {k} | {_pct(row['M2']['success_rate'])} | {_pct(row['M4']['success_rate'])} "
            f"| {_pct(row['A']['success_rate'])} | {_pct(row['B']['success_rate'])} "
            f"| {_pct(row['M1_full_frame'])} |"
        )
    lines += [
        "",
        "## SCAMPS test set: MAE (bpm)",
        "",
        "| Setting | M2 | M4 | A | B |",
        "|---|---|---|---|---|",
    ]
    for s, row in sc["rows"].items():
        lines.append(f"| {s} | {_num(row['M2']['mae'])} | {_num(row['M4']['mae'])} "
                     f"| {_num(row['A']['mae'])} | {_num(row['B']['mae'])} |")  # fmt: skip
    lines += [
        "",
        "## SCAMPS test set: paired difference in success rate (pp)",
        "",
        "Per seed, b minus a on the windows both measured; mean over seeds [min, max]; seeds "
        "with a 95% CI above / below zero.",
        "",
        "| Setting | B − A | up / down | B − M4 | up / down | B − M2 | up / down |",
        "|---|---|---|---|---|---|---|",
    ]
    for s, row in sc["rows"].items():
        cols = []
        for comp in ("B-A", "B-M4", "B-M2"):
            d = row["paired"].get(comp)
            cols += (
                ["–", "–"]
                if d is None
                else [_pct(d["delta"]), f"{d['significant_up']} / {d['significant_down']}"]
            )
        lines.append(f"| {s} | " + " | ".join(cols) + " |")
    points = [f"{lad} {b['breakdown'] or 'none'}" for lad, b in sc["m4_breakdown"].items()]
    lines += ["", "M4 breakdown points (classic run): " + ", ".join(points) + "."]

    n_cut = len(ub["face_cut_subjects"])
    titles = {
        "all": f"all {ub['subjects']} subjects",
        "without_face_cut": f"without the {n_cut} subjects whose crop cuts the face box",
    }
    for label, title in titles.items():
        lines += [
            "",
            f"## UBFC-rPPG: agreement with the uncompressed estimate (%), {title}",
            "",
            "| Setting | Median kbps | M2 | M3 | M4 | A | B | M1 full frame |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for s, cells in ub[label].items():
            k = ub["kbps"].get(s)
            m1 = ub["M1_full_frame"].get(s) if label == "all" else None
            lines.append(
                f"| {s} | {'–' if k is None else f'{k:.0f}'} | {_pct(cells.get('M2'))} "
                f"| {_pct(cells.get('M3'))} | {_pct(cells.get('M4'))} | {_pct(cells.get('A'))} "
                f"| {_pct(cells.get('B'))} | {_pct(m1)} |"
            )
    lines += [
        "",
        f"Subjects whose crop cuts the face box: {', '.join(ub['face_cut_subjects'])}.",
        "",
    ]
    ref = ub["reference_windows_source"]
    lines.append(
        "UBFC breathing windows with a usable reference on the source: "
        + ", ".join(
            f"{m} {c['n_windows']} (success {_pct(c['success_rate'])})" for m, c in ref.items()
        )
        + "; excluded: "
        + json.dumps(ub["excluded_windows_source"])
        + "."
    )
    lines += [
        "",
        "## Training",
        "",
        "| Model | Variant | Width | LR | Best epoch | Val loss | Val success (%) |",
        "|---|---|---|---|---|---|---|",
    ]
    for t in tr["tune"]:
        lines.append(
            f"| {t['id']} | {t['variant']} | {t['width']} | {t['lr']:g} | {t['best_epoch']} "
            f"| {t['best_val_loss']:.4f} | {100 * t['best_val_success_rate']:.1f} |"
        )
    lines += ["", f"Chosen: {json.dumps(tr['chosen'])}. Epochs per model: {tr['epochs']}.", ""]
    for v in ("A", "B"):
        f = tr[f"final_{v}"]
        rates = [100 * r for r in f["val_success_rate"]]
        lines.append(f"- Final {v}: best epochs {f['best_epochs']}; validation success "
                     f"{np.mean(rates):.1f} [{min(rates):.1f}, {max(rates):.1f}] %.")  # fmt: skip
    lines.append(
        f"- Minutes per final model: median {tr['final_minutes']['median']:.0f}; total "
        f"{tr['final_minutes']['total']:.0f} (final), {tr['tune_minutes_total']:.0f} (tune)."
    )
    for key, sessions in tr["devices"].items():
        lines.append(
            f"- {key}: " + "; ".join(f"{s['started_utc']} {s['device']}" for s in sessions)
        )
    lines += [
        "",
        "## Face-only crops that cut the face box",
        "",
        "| Split / run | Videos | Cut | Head still |",
        "|---|---|---|---|",
    ]
    for key in ("test", "validation", "train", "face_scamps", "face_ubfc"):
        c = cr[key]
        lines.append(f"| {key} | {c['videos']} | {c['face_cut']} | {c.get('head_still', '–')} |")
    return "\n".join(lines + epochs_tables(result)) + "\n"


def epochs_tables(result: dict) -> list[str]:
    """The 60-epoch models: test-set results, the comparison with 30 epochs, training."""
    sc, cmp_, tr = (
        result["scamps_60_epochs"],
        result["epochs_30_vs_60"],
        result["training_60_epochs"],
    )
    lines = [
        "",
        f"## SCAMPS test set, 60-epoch models ({sc['videos']} videos): success rate (%)",
        "",
        "| Setting | M2 | M4 | A | B | B − A (pp) | up / down | B − M4 (pp) | up / down |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for s, row in sc["rows"].items():
        cols = [_pct(row[m]["success_rate"]) for m in ("M2", "M4", "A", "B")]
        for comp in ("B-A", "B-M4"):
            d = row["paired"].get(comp)
            cols += (
                ["–", "–"]
                if d is None
                else [_pct(d["delta"]), f"{d['significant_up']} / {d['significant_down']}"]
            )
        lines.append(f"| {s} | " + " | ".join(cols) + " |")
    lines += ["", "## SCAMPS test set, 60-epoch models: MAE (bpm)", "",
              "| Setting | M4 | A | B |", "|---|---|---|---|"]  # fmt: skip
    for s, row in sc["rows"].items():
        lines.append(f"| {s} | {_num(row['M4']['mae'])} | {_num(row['A']['mae'])} "
                     f"| {_num(row['B']['mae'])} |")  # fmt: skip
    lines += [
        "",
        "## 30 vs 60 epochs on the SCAMPS test set: success rate (%) and B − M4 (pp)",
        "",
        "| Setting | M4 | A 30 | A 60 | B 30 | B 60 | B − M4, 30 (up / down) "
        "| B − M4, 60 (up / down) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s, c in cmp_.items():
        diffs = []
        for key in ("B-M4_30", "B-M4_60"):
            d = c[key]
            if d is None:
                diffs.append("–")
            else:
                ups = f"{d['significant_up']} / {d['significant_down']}"
                diffs.append(f"{_pct(d['delta'])} ({ups})")
        rates = " | ".join(_pct(c[k]) for k in ("M4", "A30", "A60", "B30", "B60"))
        lines.append(f"| {s} | {rates} | {diffs[0]} | {diffs[1]} |")
    lines += ["", "## Training, 60 epochs", ""]
    for v in ("A", "B"):
        f = tr[f"final_{v}"]
        rates = [100 * r for r in f["val_success_rate"]]
        lines.append(
            f"- Final {v}: best epochs {f['best_epochs']}; validation success "
            f"{np.mean(rates):.1f} [{min(rates):.1f}, {max(rates):.1f}] %; validation loss "
            f"{min(f['val_loss']):.4f}–{max(f['val_loss']):.4f}."
        )
    lines.append(f"- Minutes per model: median {tr['final_minutes']['median']:.0f}; total "
                 f"{tr['final_minutes']['total']:.0f}.")  # fmt: skip
    for key, sessions in tr["devices"].items():
        lines.append(
            f"- {key}: " + "; ".join(f"{x['started_utc']} {x['device']}" for x in sessions)
        )
    inc = result["incomplete_60_epoch_evaluation"]
    lines.append(
        f"- `{RUNS['eval_scamps_long_incomplete']}` (not used): started before training "
        f"finished; models {', '.join(inc['models'])}; {inc['videos']} videos, "
        f"{inc['records']} records."
    )
    return lines


# ---------------------------------------------------------------------------------------
# Figures


def _style(ax):
    ax.set_facecolor("white")
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT_2, labelsize=8)


def _value(cell) -> tuple[float, float, float]:
    """(point, low, high) in percent: CI for the classic methods, seed range for A and B."""
    if "mean" in cell:
        return 100 * cell["mean"], 100 * cell["min"], 100 * cell["max"]
    return 100 * cell["value"], 100 * cell["ci"][0], 100 * cell["ci"][1]


def plot_rungs(cells_by_setting: dict, title: str, ylabel: str, note: str, path: Path) -> None:
    """One panel per ladder; x: the source, then the rungs from best to worst quality."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.9), sharey=True)
    for ax, (ladder, ladder_title) in zip(axes, LADDERS.items(), strict=True):
        _style(ax)
        settings = [s for s in cells_by_setting if s == "source" or ladder_of(s) == ladder]
        x = np.arange(len(settings))
        for m in SERIES:
            pts = [_value(cells_by_setting[s][m]) for s in settings if cells_by_setting[s].get(m)]
            if len(pts) != len(settings):
                continue
            y, lo, hi = (np.array(v) for v in zip(*pts, strict=True))
            ax.fill_between(x, lo, hi, color=COLORS[m], alpha=0.15, linewidth=0)
            ax.plot(x, y, color=COLORS[m], linewidth=2, marker=MARKERS[m], markersize=5,
                    markeredgecolor="white", markeredgewidth=0.8, label=NAMES[m])  # fmt: skip
        ax.set_xticks(x, [rung_label(s) for s in settings], fontsize=7.5)
        ax.set_title(ladder_title, fontsize=9.5, color=TEXT)
        ax.set_xlabel("CRF" if "crf" in ladder else "target kbps", fontsize=8.5, color=TEXT_2)
        ax.set_ylim(-3, 103)
    axes[0].set_ylabel(ylabel, fontsize=9, color=TEXT)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 1.0))  # fmt: skip
    fig.suptitle(title, fontsize=11, color=TEXT, y=1.06)
    fig.text(0.5, -0.04, note, ha="center", fontsize=8, color=TEXT_2)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_training(curves: dict, final: list[dict], path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    best = {f["id"]: f["best_epoch"] for f in final}
    for ax, key, label in ((axes[0], "val_loss", "Validation loss (1 − r)"),
                           (axes[1], "val_success", "Validation success rate (%)")):  # fmt: skip
        _style(ax)
        ax.grid(True, axis="x", color=GRID, linewidth=0.6)
        for f in final:
            c = curves[f["id"]]
            y = np.array(c[key], dtype=float) * (100 if key == "val_success" else 1)
            v = f["variant"]
            first = f["seed"] == min(g["seed"] for g in final if g["variant"] == v)
            ax.plot(c["epoch"], y, color=COLORS[v], linewidth=1.2, alpha=0.85,
                    label=NAMES[v] if first else None)  # fmt: skip
            b = best[f["id"]]
            ax.plot([b], [y[c["epoch"].index(b)]], marker=MARKERS[v], color=COLORS[v],
                    markersize=6, markeredgecolor="white", markeredgewidth=0.8)  # fmt: skip
        ax.set_xlabel("Epoch", fontsize=8.5, color=TEXT_2)
        ax.set_ylabel(label, fontsize=9, color=TEXT)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 1.02))  # fmt: skip
    fig.suptitle(title, fontsize=11, color=TEXT, y=1.1)  # fmt: skip
    note = "Marker: the epoch kept (lowest validation loss). Validation: all versions of every "
    note += "validation video."
    fig.text(0.5, -0.05, note, ha="center", fontsize=8, color=TEXT_2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figures(result: dict, out: Path) -> list[str]:
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    sc = result["scamps"]
    plot_rungs(
        {s: {m: r[m]["success_rate"] for m in SERIES} for s, r in sc["rows"].items()},
        f"SCAMPS test set ({sc['videos']} face-only videos): success rate, exact reference",
        "Success rate (%)",
        "Where M4, A and B all reach 100% their lines overlap. Shaded: 95% CI for M2 and M4 "
        "(cluster bootstrap over videos); min–max over five seeds for A and B.",
        fig_dir / "scamps_success.png",
    )
    ub = result["ubfc"]
    plot_rungs(
        ub["all"],
        f"UBFC-rPPG ({ub['subjects']} subjects, face-only): agreement with the uncompressed",
        "Agreement (%)",
        "No reliable breathing reference: agreement is stability, not accuracy. Shaded: 95% CI "
        "for M2 and M4; min–max over five seeds for A and B.",
        fig_dir / "ubfc_agreement.png",
    )
    plot_training(result["training"]["curves"], result["training"]["final"],
                  fig_dir / "training_curves.png",
                  "Final models, 30 epochs, five seeds each: validation over training")  # fmt: skip
    sc60 = result["scamps_60_epochs"]
    plot_rungs(
        {s: {m: r[m]["success_rate"] for m in SERIES} for s, r in sc60["rows"].items()},
        f"SCAMPS test set ({sc60['videos']} face-only videos), models trained for 60 epochs",
        "Success rate (%)",
        "Where M4, A and B all reach 100% their lines overlap. Shaded: 95% CI for M2 and M4 "
        "(cluster bootstrap over videos); min–max over five seeds for A and B.",
        fig_dir / "scamps_success_60_epochs.png",
    )
    tr60 = result["training_60_epochs"]
    plot_training(tr60["curves"], tr60["final"], fig_dir / "training_curves_60_epochs.png",
                  "Final models, 60 epochs, five seeds each: validation over training")  # fmt: skip
    return sorted(p.name for p in fig_dir.glob("*.png"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=RESULTS / OUT_ID)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    result = analyse()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "analysis.json").write_text(
        json.dumps(to_jsonable(result), indent=1, allow_nan=False) + "\n"
    )
    (args.out / "tables.md").write_text(tables(result))
    if not args.no_figures:
        print("figures:", ", ".join(figures(result, args.out)), flush=True)
    snapshot = environment_snapshot(PROJECT_DIR, {"inputs": list(RUNS.values())})
    (args.out / "manifest.json").write_text(json.dumps(to_jsonable(snapshot), indent=2) + "\n")
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
