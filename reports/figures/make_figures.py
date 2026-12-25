"""Компактные графики для отчёта по локальным артефактам SortWaste.

Запуск из корня репозитория:
    .venv/bin/python reports/figures/make_figures.py
"""
from pathlib import Path
import csv
import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
DATASET = ROOT / "datasets/datasets/nhichu/dataset-sortwaste/versions/1/export_sortwaste"
CLASSES = ["PET", "HDPE", "MixedSoftPlastic", "ECAL", "Metal", "Cardboard", "MixedRigidPlastic", "PETOil"]
COLORS = {
    "PET": "#1f77b4", "HDPE": "#ff7f0e", "MixedSoftPlastic": "#2ca02c",
    "ECAL": "#d62728", "Metal": "#9467bd", "Cardboard": "#8c564b",
    "MixedRigidPlastic": "#e377c2", "PETOil": "#7f7f7f",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 200,
})


def read_results(path):
    epochs, map50, map50_95 = [], [], []
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            epochs.append(int(float(row["epoch"])))
            map50.append(float(row["metrics/mAP50(B)"]))
            map50_95.append(float(row["metrics/mAP50-95(B)"]))
    return epochs, map50, map50_95


def plot_validation_map():
    runs = [
        ("YOLO11n, optimizer=auto (18 эпох)", ROOT / "runs/detect/runs/main_yolo11n/results.csv", "#1f77b4", "o"),
        ("YOLO11n, AdamW, lr0=0.00025 (31 эпоха)", ROOT / "runs/yolo11n_lr00025/results.csv", "#ff7f0e", "s"),
        ("YOLO11s, optimizer=auto (22 эпохи)", ROOT / "runs/main_yolo11s/results.csv", "#2ca02c", "D"),
    ]
    annot_offsets = {
        "YOLO11n, optimizer=auto (18 эпох)": (-4, -16),
        "YOLO11n, AdamW, lr0=0.00025 (31 эпоха)": (0, -17),
        "YOLO11s, optimizer=auto (22 эпохи)": (0, 11),
    }
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    summary = {}
    for label, path, color, marker in runs:
        ep, _, m = read_results(path)
        best_i = max(range(len(m)), key=lambda i: m[i])
        ax.plot(ep, m, color=color, marker=marker, markersize=3.5, linewidth=1.6, label=label)
        ax.plot(ep[best_i], m[best_i], marker="*", markersize=13, color=color,
                markeredgecolor="black", markeredgewidth=0.6, zorder=5)
        ax.annotate(f"{m[best_i]:.3f} (эп. {ep[best_i]})",
                    (ep[best_i], m[best_i]), textcoords="offset points",
                    xytext=annot_offsets[label], ha="center", fontsize=8,
                    color=color, fontweight="bold",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.0))
        summary[label] = {"epochs": len(ep), "best_epoch": ep[best_i], "best_map50_95": m[best_i]}
    ax.set_xlabel("Эпоха обучения")
    ax.set_ylabel("Валидационный mAP@0.5:0.95")
    ax.set_title("Динамика валидационного mAP@0.5:0.95 по эпохам", fontsize=11)
    ax.set_ylim(0.20, 0.45)
    ax.set_xlim(0.5, 32)
    ax.legend(loc="lower right", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(OUT / "val_map50_95_epochs.png", bbox_inches="tight")
    plt.close(fig)
    return summary


def plot_counting_sensitivity():
    cpu = json.loads((ROOT / "reports/counting_evaluation_195_cpu.json").read_text(encoding="utf-8"))
    gpu = json.loads((ROOT / "reports/counting_evaluation_195_gpu.json").read_text(encoding="utf-8"))
    rules = [f"gap={x['max_frame_gap']}, d={x['max_distance']:.2f}" for x in cpu["manual_sensitivity"]]
    series = [
        ("Ручные отметки", [x["f1"] for x in cpu["manual_sensitivity"]], "#1f77b4", "o", "-"),
        ("Автоматический подсчёт, CPU", [x["f1"] for x in cpu["automatic_sensitivity"]], "#d62728", "s", "-"),
        ("Автоматический подсчёт, GPU", [x["f1"] for x in gpu["automatic_sensitivity"]], "#ff7f0e", "D", "--"),
    ]
    x = list(range(len(rules)))
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    offsets = {
        "Ручные отметки": [(0, 8), (0, 8), (0, 8), (-30, 0)],
        "Автоматический подсчёт, CPU": [(0, 8), (0, 8), (0, 8), (0, 8)],
        "Автоматический подсчёт, GPU": [(0, -15), (0, -15), (0, -15), (0, -15)],
    }
    for label, vals, color, marker, ls in series:
        ax.plot(x, vals, color=color, marker=marker, linewidth=1.8, linestyle=ls, markersize=6, label=label)
        for xi, v, off in zip(x, vals, offsets[label]):
            ax.annotate(f"{v:.3f}", (xi, v), textcoords="offset points",
                        xytext=off, ha="center", fontsize=7.5, color=color)
    ax.axvspan(1.75, 2.25, color="#cccccc", alpha=0.25, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(rules, fontsize=8.5)
    ax.set_xlabel("Правило сопоставления (допуск по кадрам, порог расстояния)")
    ax.set_ylabel("F1 подсчёта событий")
    ax.set_title("Чувствительность F1 к правилам сопоставления (195 кадров)", fontsize=11)
    ax.set_ylim(0.35, 0.95)
    ax.text(2, 0.92, "основной режим", ha="center", va="center", fontsize=8, color="#555555")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "counting_f1_sensitivity.png", bbox_inches="tight")
    plt.close(fig)
    return {"rules": rules, "series": {label: vals for label, vals, *_ in series}}


def plot_sample_collage():
    samples = ["0008_1920_5", "0019_2235_5", "0008_2597_5", "0019_2305_5"]
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 5.6))
    meta = []
    for ax, stem in zip(axes.flat, samples):
        img_path = DATASET / "test/images" / f"{stem}.png"
        lab_path = DATASET / "test/labels" / f"{stem}.txt"
        im = Image.open(img_path).convert("RGB")
        w, h = im.size
        ax.imshow(im)
        boxes = []
        used = []
        for line in lab_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cid = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:5])
            name = CLASSES[cid]
            boxes.append((name, (cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h))
            if name not in used:
                used.append(name)
        dense = len(boxes) > 10
        for name, x0, y0, bw_px, bh_px in boxes:
            ax.add_patch(Rectangle((x0, y0), bw_px, bh_px, fill=False,
                                   edgecolor=COLORS[name], linewidth=1.0 if dense else 1.6))
            if not dense:
                ax.text(x0, max(0, y0 - 2), name, color="white", fontsize=6.5,
                        bbox=dict(facecolor=COLORS[name], edgecolor="none", pad=1.0, alpha=0.85),
                        va="bottom", ha="left")
        n_boxes = len(boxes)
        ax.set_title(f"{stem}.png — test, объектов: {n_boxes}", fontsize=9)
        if dense:
            ax.set_xlabel("Классы: " + ", ".join(used), fontsize=6.2, labelpad=2)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#999999")
        meta.append({"id": stem, "split": "test", "image": str(img_path.relative_to(ROOT)),
                     "label": str(lab_path.relative_to(ROOT)), "objects": n_boxes, "classes": used})
    fig.suptitle("Реальные кадры SortWaste (test split, официальная разметка)", fontsize=12, y=0.99)
    fig.text(0.5, 0.005,
             "Рамки и классы нанесены из официальных label-файлов датасета; изображения не изменялись, кроме масштабирования.",
             ha="center", fontsize=7.5, color="#444444")
    fig.tight_layout(rect=(0, 0.03, 1, 0.96), h_pad=2.2, w_pad=2.0)
    fig.savefig(OUT / "sortwaste_samples_collage.png", bbox_inches="tight")
    plt.close(fig)
    return meta


def copy_test_pr_curve():
    src = ROOT / "reports/final_test_yolo11s/BoxPR_curve.png"
    dst = OUT / "test_pr_curve_yolo11s.png"
    shutil.copyfile(src, dst)
    return {
        "source": str(src.relative_to(ROOT)),
        "output": str(dst.relative_to(ROOT)),
        "note": "Официальный вывод Ultralytics val на test split (776 изображений), без изменений",
    }


if __name__ == "__main__":
    info = {
        "validation_map": plot_validation_map(),
        "counting_sensitivity": plot_counting_sensitivity(),
        "samples": plot_sample_collage(),
        "test_pr_curve": copy_test_pr_curve(),
    }
    (OUT / "figures_data.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=2))
