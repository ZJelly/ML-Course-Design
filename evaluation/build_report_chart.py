"""Plot the frozen first-run evidence coverage without rerunning the model."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties


ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "evaluation" / "holdout_automatic_summary.json"
OUTPUT = ROOT / "report_assets" / "figure_1_evidence_recall.png"
FONT = FontProperties(fname=r"C:\Windows\Fonts\msyh.ttc")


def main():
    data = json.loads(SUMMARY.read_text(encoding="utf-8"))
    total = data["marked_points"]
    keys = ("bm25", "semantic", "hybrid", "selected")
    names = ("BM25", "BGE", "RRF 融合", "最终选段")
    counts = [round(data["point_recall"][key] * total) for key in keys]
    assert total == 31 and counts == [24, 22, 24, 26]

    fig, ax = plt.subplots(figsize=(6.8, 2.9), dpi=220)
    bars = ax.barh(names[::-1], [count / total * 100 for count in counts[::-1]],
                   color=["#1e6f9a", "#7895a6", "#7895a6", "#7895a6"])
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 20, 40, 60, 80, 100], labels=["0%", "20%", "40%", "60%", "80%", "100%"])
    ax.set_title("冻结新题的严格标注要点命中率", fontproperties=FONT, fontsize=13, loc="left", pad=12)
    ax.set_xlabel("31 个标注要点；只衡量证据命中，不代表回答正确", fontproperties=FONT, fontsize=9)
    ax.grid(axis="x", color="#dfe5e8", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    for label in ax.get_yticklabels():
        label.set_fontproperties(FONT)
    for bar, count in zip(bars, counts[::-1]):
        ax.text(bar.get_width() + 1.2, bar.get_y() + bar.get_height() / 2,
                f"{count}/{total}", va="center", fontsize=9)
    OUTPUT.parent.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUTPUT, bbox_inches="tight", facecolor="white")
    print(OUTPUT)


if __name__ == "__main__":
    main()
