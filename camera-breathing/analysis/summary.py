"""Phase-6 summary: the headline numbers and figures of the project, for the README.

Reads the analysis outputs of phases 4 and 5 and the phase-3 UBFC-rPPG baseline (no data
needed) and writes into an output directory (default results/20261202_summary/):

  summary.json   every number the README uses, grouped by finding, with the input files
  tables.md      the same numbers as tables, including the breakdown points of every
                 measurement on every ladder
  figures/compression_scamps.png      success rate across the compression ladders (SCAMPS)
  figures/allocation_ubfc_heart.png   heart rate at 125 kbps by frame rate and resolution
  manifest.json  input files, git commit and package versions

  python analysis/summary.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from breathing.runinfo import environment_snapshot, to_jsonable

PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_DIR / "results"
INPUTS = {
    "phase3_ubfc_baseline": "20261122_ubfc_baseline_s0/metrics.json",
    "phase4": "20261125_phase4_analysis/analysis.json",
    "phase5": "20261201_phase5_analysis/analysis.json",
}
OUT_ID = "20261202_summary"
MEASURES = ("M1", "M2", "M3")
COLORS = {"M1": "#257de0", "M2": "#f47230", "M3": "#00b894"}  # categorical slots 1-3
MARKERS = {"M1": "o", "M2": "s", "M3": "^"}
NAMES = {
    "M1": "M1 breathing, shoulder motion",
    "M2": "M2 breathing, face color",
    "M3": "M3 heart rate, face color",
}
LADDERS = {
    "x264_crf": "H.264, quality ladder (CRF)",
    "x265_crf": "H.265, quality ladder (CRF)",
    "x264_bitrate": "H.264, video-call ladder",
    "x265_bitrate": "H.265, video-call ladder",
}
HEADLINE_SETTINGS = (
    "source",
    "x264_crf18",
    "x264_crf38",
    "x264_crf43",
    "x265_crf43",
    "x264_br125",
    "x265_br125",
)
UBFC_SETTINGS = ("x264_crf18", "x264_crf43", "x265_crf43", "x264_br125", "x265_br125")
HEAVY = ("x264_crf38", "x264_crf43", "x265_crf33", "x265_crf38", "x265_crf43")
CELLS = [f"d{d}_s{s}" for d in (1, 2, 3, 6) for s in (1, 2, 4)]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"
RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]  # 100-700


def load(key: str) -> dict:
    return json.loads((RESULTS / INPUTS[key]).read_text())


def cell(entry: dict, ladder: str, measure: str, setting: str) -> dict:
    """Metrics (and paired delta, if compressed) of one setting of a phase-4 ladder."""
    lad = entry["ladders"][ladder][measure]
    if setting == "source":
        return {"kbps": None, "metrics": lad["source"], "delta": None}
    row = next(r for r in lad["rows"] if r["setting"] == setting)
    return {"kbps": row["kbps"], "metrics": row["metrics"], "delta": row["delta"]}


def value_ci(m: dict, key: str) -> dict:
    return {"value": m[key]["value"], "ci": m[key]["ci"]}


def ladder_of(setting: str) -> str:
    codec = setting.split("_")[0]
    return f"{codec}_crf" if "_crf" in setting else f"{codec}_bitrate"


def rung(setting: str) -> str:
    if setting == "source":
        return "none"
    return setting.split("_", 1)[1].replace("crf", "").replace("br", "")


# ---------------------------------------------------------------------------------------
# Summary


def summarise() -> dict:
    p3, p4, p5 = load("phase3_ubfc_baseline"), load("phase4"), load("phase5")
    sc, ub = p4["scamps_ladders"], p4["ubfc_ladders"]

    uncompressed = {
        "scamps": {
            m: {
                k: value_ci(cell(sc, "x264_crf", m, "source")["metrics"], k)
                for k in ("success_rate", "mae")
            }
            for m in MEASURES
        },
        "ubfc_heart": {
            k: value_ci(cell(ub, "x264_crf", "M3", "source")["metrics"], k)
            for k in ("success_rate", "mae")
        },
        "ubfc_breathing_reference_usable": p3["reference_reliability"],
        "scamps_videos": sc["videos"],
        "ubfc_subjects": ub["videos"],
    }

    breakdown = {}
    for name, entry in (("scamps", sc), ("ubfc", ub)):
        for ladder in LADDERS:
            for m in MEASURES:
                point = entry["ladders"][ladder][m]["breakdown"]
                kbps = entry["median_kbps"].get(point) if point else None
                breakdown.setdefault(name, {}).setdefault(ladder, {})[m] = {
                    "setting": point,
                    "kbps": kbps,
                }

    headline = {}
    for setting in HEADLINE_SETTINGS:
        row = {}
        for m in MEASURES:
            c = cell(sc, ladder_of(setting) if setting != "source" else "x264_crf", m, setting)
            row[m] = value_ci(c["metrics"], "success_rate")
            row["kbps"] = c["kbps"]
            if c["delta"]:
                row[f"{m}_delta"] = {
                    k: c["delta"]["success_rate"][k] for k in ("delta", "ci", "significant")
                }
                row[f"{m}_delta_snr"] = {
                    k: c["delta"]["snr_db"][k] for k in ("delta", "ci", "significant")
                }
        headline[setting] = row

    agreement = {s: {m: ub["consistency"][s][m] for m in MEASURES} for s in UBFC_SETTINGS}
    ubfc_heart = {
        s: value_ci(cell(ub, ladder_of(s), "M3", s)["metrics"], "success_rate")
        for s in UBFC_SETTINGS
    }

    grid = p4["ubfc_allocation"]["grid"]
    allocation = {
        "raw": {c: grid["raw"]["0"]["M3"][c] for c in CELLS if c in grid["raw"]["0"]["M3"]},
        "x264_125": grid["x264"]["125"]["M3"],
        "x265_125": grid["x265"]["125"]["M3"],
        "contrasts_125": {
            codec: {
                k: p4["ubfc_allocation"]["contrasts"][codec]["125"][k]["M3"]["success_rate"]
                for k in p4["ubfc_allocation"]["contrasts"][codec]["125"]
            }
            for codec in ("x264", "x265")
        },
        "kbps": {
            c: p4["ubfc_allocation"]["median_kbps"].get(f"{codec}_br125_{c}")
            for codec in ("x264", "x265")
            for c in ("d1_s1",)
        },
    }

    cmp_ = p5["epochs_30_vs_60"]
    deep = {
        "scamps_videos": p5["scamps_60_epochs"]["videos"],
        "uncompressed": {
            k: p5["scamps_60_epochs"]["rows"]["source"][k]["success_rate"] for k in ("M4", "A", "B")
        },
        "heavy": {
            s: {
                k: cmp_[s][k]
                for k in ("M4", "A30", "A60", "B30", "B60", "B-M4_30", "B-M4_60", "B-A_60")
            }
            for s in HEAVY
        },
        "b_vs_m4_60_any_significant": any(
            c["B-M4_60"]["significant_up"] or c["B-M4_60"]["significant_down"]
            for c in cmp_.values()
            if c["B-M4_60"]
        ),
        "m4_full_frame_m1": {
            s: {
                "M4": p5["scamps"]["rows"][s]["M4"]["success_rate"],
                "M1": p5["scamps"]["rows"][s]["M1_full_frame"],
            }
            for s in ("x264_crf43", "x265_crf43")
        },
        "ubfc_agreement_x264_crf43": {
            k: p5["ubfc"]["all"]["x264_crf43"][k] for k in ("M2", "M4", "A", "B")
        },
        "ubfc_reference_windows": p5["ubfc"]["reference_windows_source"],
    }
    return {
        "inputs": INPUTS,
        "uncompressed": uncompressed,
        "breakdown": breakdown,
        "scamps_compression": headline,
        "ubfc_agreement": agreement,
        "ubfc_heart_success": ubfc_heart,
        "allocation_ubfc_heart": allocation,
        "deep_model": deep,
    }


# ---------------------------------------------------------------------------------------
# Tables


def pct(c: dict | None) -> str:
    if c is None or c.get("value") is None:
        return "–"
    lo, hi = c["ci"]
    return f"{100 * c['value']:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"


def spread(c: dict | None) -> str:
    if c is None:
        return "–"
    return f"{100 * c['mean']:.1f} [{100 * c['min']:.1f}, {100 * c['max']:.1f}]"


def delta(d: dict | None, scale: float = 100, digits: int = 1) -> str:
    if d is None:
        return "–"
    lo, hi = d["ci"]
    star = "*" if d["significant"] else ""
    point, low, high = (f"{scale * v:+.{digits}f}" for v in (d["delta"], lo, hi))
    return f"{point} [{low}, {high}]{star}"


def tables(s: dict) -> str:
    u = s["uncompressed"]
    lines = [
        "# Project summary tables",
        "",
        "Point value [95% CI] (cluster bootstrap over subjects); `*`: CI excludes zero. Inputs: "
        + ", ".join(f"`results/{v}`" for v in INPUTS.values())
        + ".",
        "",
        f"## Uncompressed (SCAMPS {u['scamps_videos']} videos, "
        f"UBFC-rPPG {u['ubfc_subjects']} subjects)",
        "",
        "| Dataset | Measure | Success rate (%) | MAE (bpm) |",
        "|---|---|---|---|",
    ]
    for m in MEASURES:
        c = u["scamps"][m]
        lines.append(
            f"| SCAMPS | {m} | {pct(c['success_rate'])} | {c['mae']['value']:.2f} "
            f"[{c['mae']['ci'][0]:.2f}, {c['mae']['ci'][1]:.2f}] |"
        )
    h = u["ubfc_heart"]
    lines.append(
        f"| UBFC-rPPG | M3 | {pct(h['success_rate'])} | {h['mae']['value']:.2f} "
        f"[{h['mae']['ci'][0]:.2f}, {h['mae']['ci'][1]:.2f}] |"
    )
    usable = u["ubfc_breathing_reference_usable"]["breathing"]["usable"]
    lo, hi = usable["ci"]
    lines += [
        "",
        f"UBFC-rPPG breathing windows whose PPG-derived reference is usable: {usable['count']} "
        f"of {usable['n']} ({100 * usable['value']:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]).",
        "",
    ]

    lines += [
        "## Breakdown points",
        "",
        "The highest-quality rung from which the success rate falls by more than 10 points "
        "and stays down (`notes/02-protocol.md` section 5). UBFC-rPPG breathing (M1, M2) "
        "uses an unreliable reference: read it with the agreement table below.",
        "",
        "| Dataset | Ladder | M1 | M2 | M3 |",
        "|---|---|---|---|---|",
    ]
    for name, ladders in s["breakdown"].items():
        for ladder, cells in ladders.items():
            cols = []
            for m in MEASURES:
                b = cells[m]
                cols.append(
                    "none" if not b["setting"] else f"{b['setting']} ({b['kbps']:.0f} kbps)"
                )
            lines.append(f"| {name} | {ladder} | " + " | ".join(cols) + " |")

    lines += [
        "",
        "## SCAMPS: success rate (%) and paired change from uncompressed (pp)",
        "",
        "| Setting | Median kbps | M1 | M2 | M3 | ΔM1 | ΔM2 | ΔM3 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for setting, row in s["scamps_compression"].items():
        k = "–" if row["kbps"] is None else f"{row['kbps']:.0f}"
        lines.append(
            f"| {setting} | {k} | "
            + " | ".join(pct(row[m]) for m in MEASURES)
            + " | "
            + " | ".join(delta(row.get(f"{m}_delta")) for m in MEASURES)
            + " |"
        )
    lines += [
        "",
        "## SCAMPS: paired change in SNR from uncompressed (dB)",
        "",
        "| Setting | ΔSNR M1 | ΔSNR M2 | ΔSNR M3 |",
        "|---|---|---|---|",
    ]
    for setting, row in s["scamps_compression"].items():
        if setting != "source":
            lines.append(
                f"| {setting} | "
                + " | ".join(delta(row.get(f"{m}_delta_snr"), 1, 1) for m in MEASURES)
                + " |"
            )

    lines += [
        "",
        "## UBFC-rPPG: agreement with the uncompressed estimate (%) and heart-rate "
        "success against the contact PPG (%)",
        "",
        "| Setting | M1 agreement | M2 agreement | M3 agreement | M3 success |",
        "|---|---|---|---|---|",
    ]
    for setting, row in s["ubfc_agreement"].items():
        lines.append(
            f"| {setting} | "
            + " | ".join(pct(row[m]) for m in MEASURES)
            + f" | {pct(s['ubfc_heart_success'][setting])} |"
        )

    a = s["allocation_ubfc_heart"]
    lines += [
        "",
        "## UBFC-rPPG: heart-rate success (%) at 125 kbps by frame rate and resolution",
        "",
        "Cells `d<k>_s<n>`: every k-th frame kept, width and height divided by n.",
        "",
        "| Cell | No compression | H.264 125 kbps | H.265 125 kbps |",
        "|---|---|---|---|",
    ]
    for c in CELLS:
        lines.append(
            f"| {c} | {pct(a['raw'].get(c))} | {pct(a['x264_125'].get(c))} "
            f"| {pct(a['x265_125'].get(c))} |"
        )
    lines += ["", "Contrasts at 125 kbps against full frame rate and resolution (pp):", ""]
    for codec, cs in a["contrasts_125"].items():
        lines.append(f"- {codec}: " + "; ".join(f"{k} {delta(v)}" for k, v in cs.items()))

    d = s["deep_model"]
    lines += [
        "",
        f"## Deep model on face-only SCAMPS ({d['scamps_videos']} videos): success rate (%)",
        "",
        "A and B: mean over five seeds [min, max]; B − M4 and B − A: paired per seed, mean "
        "[min, max], seeds with a CI above / below zero.",
        "",
        "| Setting | M4 | A 30 | A 60 | B 30 | B 60 | B − M4, 60 | B − A, 60 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for setting, c in d["heavy"].items():
        cols = [
            pct(c["M4"]),
            spread(c["A30"]),
            spread(c["A60"]),
            spread(c["B30"]),
            spread(c["B60"]),
        ]
        for key in ("B-M4_60", "B-A_60"):
            x = c[key]
            cols.append(f"{spread(x['delta'])} ({x['significant_up']} / {x['significant_down']})")
        lines.append(f"| {setting} | " + " | ".join(cols) + " |")
    lines += [
        "",
        f"Any of the 25 settings with a seed whose B − M4 (60 epochs) CI excludes zero: "
        f"{d['b_vs_m4_60_any_significant']}.",
        "",
        "UBFC-rPPG x264 CRF 43, agreement (%): "
        + ", ".join(
            f"{k} {pct(v) if 'value' in v else spread(v)}"
            for k, v in d["ubfc_agreement_x264_crf43"].items()
        )
        + ".",
    ]
    return "\n".join(lines) + "\n"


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


def spread_labels(values: list[float], gap: float = 6.0) -> list[float]:
    """Label heights for sorted line ends, moved apart so that neighbours are at least `gap`
    apart (values in percent)."""
    out = []
    for v in values:
        out.append(v if not out else max(v, out[-1] + gap))
    return out


def plot_compression(p4: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sc = p4["scamps_ladders"]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.9), sharey=True)
    for ax, (ladder, title) in zip(axes, LADDERS.items(), strict=True):
        _style(ax)
        ends = []
        for m in MEASURES:
            lad = sc["ladders"][ladder][m]
            cells = [("source", lad["source"])] + [
                (r["setting"], r["metrics"]) for r in lad["rows"]
            ]
            x = np.arange(len(cells))
            y = np.array([100 * c["success_rate"]["value"] for _, c in cells])
            lo = np.array([100 * c["success_rate"]["ci"][0] for _, c in cells])
            hi = np.array([100 * c["success_rate"]["ci"][1] for _, c in cells])
            ax.fill_between(x, lo, hi, color=COLORS[m], alpha=0.15, linewidth=0)
            ax.plot(
                x,
                y,
                color=COLORS[m],
                linewidth=2,
                marker=MARKERS[m],
                markersize=5,
                markeredgecolor="white",
                markeredgewidth=0.8,
                label=NAMES[m],
            )
            ends.append((y[-1], m, x[-1]))
        for (y_end, m, x_end), y_label in zip(
            sorted(ends), spread_labels([e[0] for e in sorted(ends)]), strict=True
        ):
            ax.annotate(
                m,
                (x_end, y_end),
                xytext=(x_end + 0.25, y_label),
                textcoords="data",
                va="center",
                fontsize=8,
                color=TEXT,
            )
        ax.set_xticks(x, [rung(s) for s, _ in cells], fontsize=7.5)
        ax.set_title(title, fontsize=9.5, color=TEXT)
        ax.set_xlabel("CRF" if "crf" in ladder else "target kbps", fontsize=8.5, color=TEXT_2)
        ax.set_ylim(-3, 103)
    axes[0].set_ylabel("Success rate (%)", fontsize=9, color=TEXT)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=8.5,
        bbox_to_anchor=(0.5, 1.0),
    )
    fig.suptitle(
        f"SCAMPS ({sc['videos']} videos): success rate against the exact reference, "
        "from uncompressed to the lowest quality",
        fontsize=11,
        color=TEXT,
        y=1.06,
    )
    fig.text(
        0.5,
        -0.04,
        "Success: within ±2 bpm (breathing) or ±5 bpm (heart rate). Shaded: "
        "95% CI (cluster bootstrap over videos).",
        ha="center",
        fontsize=8,
        color=TEXT_2,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_allocation(alloc: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("ramp", RAMP)
    panels = (
        ("raw", "No compression"),
        ("x264_125", "H.264, 125 kbps"),
        ("x265_125", "H.265, 125 kbps"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.8))
    image = None
    for ax, (key, title) in zip(axes, panels, strict=True):
        grid = np.array(
            [[100 * alloc[key][f"d{d}_s{s}"]["value"] for s in (1, 2, 4)] for d in (1, 2, 3, 6)]
        )
        image = ax.imshow(grid, cmap=cmap, vmin=0, vmax=100, aspect="auto")
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                v = grid[i, j]
                ax.text(
                    j,
                    i,
                    f"{v:.0f}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if v >= 55 else TEXT,
                )
        ax.set_xticks(range(3), ["full", "1/2", "1/4"])
        ax.set_yticks(range(4), ["all", "1/2", "1/3", "1/6"])
        ax.set_xlabel("Resolution", fontsize=8.5, color=TEXT_2)
        ax.set_title(title, fontsize=9.5, color=TEXT)
        ax.tick_params(colors=TEXT_2, labelsize=8, length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    axes[0].set_ylabel("Frames kept", fontsize=9, color=TEXT)
    bar = fig.colorbar(image, ax=axes, fraction=0.025, pad=0.02)
    bar.set_label("Heart-rate success rate (%)", fontsize=8.5, color=TEXT)
    bar.ax.tick_params(labelsize=8, colors=TEXT_2)
    fig.suptitle(
        "UBFC-rPPG (42 subjects): heart rate at 125 kbps, by frame rate and resolution",
        fontsize=11,
        color=TEXT,
        y=1.02,
    )
    fig.text(
        0.45,
        -0.06,
        "Success: within ±5 bpm of the contact PPG. With H.264, fewer pixels help; "
        "with H.265, full resolution is better.",
        ha="center",
        fontsize=8,
        color=TEXT_2,
    )
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=RESULTS / OUT_ID)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    summary = summarise()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(
        json.dumps(to_jsonable(summary), indent=1, allow_nan=False) + "\n"
    )
    (args.out / "tables.md").write_text(tables(summary))
    if not args.no_figures:
        fig_dir = args.out / "figures"
        fig_dir.mkdir(exist_ok=True)
        plot_compression(load("phase4"), fig_dir / "compression_scamps.png")
        plot_allocation(summary["allocation_ubfc_heart"], fig_dir / "allocation_ubfc_heart.png")
    snapshot = environment_snapshot(PROJECT_DIR, {"inputs": list(INPUTS.values())})
    (args.out / "manifest.json").write_text(json.dumps(to_jsonable(snapshot), indent=2) + "\n")
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
