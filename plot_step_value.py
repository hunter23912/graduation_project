from pathlib import Path
import csv
import re
import numpy as np
import yaml

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE_DIR = Path("results/download_data/msmda")
SAVE_DIR = Path("results/images/tensorboard_csv")
SUMMARY_YAML = SAVE_DIR / "msmda_mean_acc.yml"
SUB_ACC_SVG = SAVE_DIR / "sub_acc_bar.svg"

COMPARE_YAML = SAVE_DIR / "methods_mean_acc_compare.yml"
COMPARE_SVG = SAVE_DIR / "methods_mean_acc_compare.svg"

PLOTS_ONE = {
    "msmda2_msmda2_sub6_sess0_0325_1608.csv": {
        "title": "MSMDA - sub6",
        "xlabel": "Step",
        "ylabel": "Test Acc",
        "legend": "Value",
        "output_svg": "dann_sub6_test_acc.svg",
    },
}

METHOD_SUMMARIES = {
    "ConformerLite": SAVE_DIR / "conformerlite_loso_mean_acc.yml",
    "DANN": SAVE_DIR / "dann_mean_acc.yml",
    "DAN_MMD": SAVE_DIR / "dan_mmd_mean_acc.yml",
    # "MSMDA": SAVE_DIR / "msmda_mean_acc.yml",
}

METHOD_COLORS = {
    "DANN": "#7AA6C2",
    "DAN_MMD": "#88C27E",
    "MSMDA": "#E7A36A",
    "ConformerLite": "#B08CC6",
}


def read_step_value(csv_path: Path):
    steps, values = [], []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            step = row.get("Step")
            value = row.get("Value")
            if step is None or value is None:
                continue
            steps.append(float(step))
            values.append(float(value))
    return steps, values


def extract_sub_id(csv_path: Path) -> int:
    match = re.search(r"sub(\d+)", csv_path.stem, flags=re.IGNORECASE)
    return int(match.group(1)) if match else -1


def load_summary_yml(yaml_path: Path):
    with yaml_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    best_acc_each_sub = data.get("best_acc_each_sub", {})
    if isinstance(best_acc_each_sub, dict):
        values = np.asarray(list(best_acc_each_sub.values()), dtype=float)
    else:
        values = np.asarray(best_acc_each_sub, dtype=float)
    mean = float(data.get("mean", values.mean() if len(values) else 0.0))
    std = float(data.get("std", values.std() if len(values) else 0.0))
    return values, mean, std


def plot_sub_acc_bar(
    yaml_path: Path = SUMMARY_YAML,
    output_path: Path = SUB_ACC_SVG,
    title: str = "acc per sub",
):
    values, mean, std = load_summary_yml(yaml_path)
    if values.size == 0:
        print(f"No sub accuracy values found in: {yaml_path}")
        return None

    with yaml_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    best_acc_each_sub = data.get("best_acc_each_sub", {})
    if isinstance(best_acc_each_sub, dict):
        sub_items = sorted(
            best_acc_each_sub.items(),
            key=lambda item: int(re.sub(r"\D", "", str(item[0])) or -1),
        )
        labels = [str(k) for k, _ in sub_items]
        values = np.asarray([float(v) for _, v in sub_items], dtype=float)
    else:
        labels = [f"sub{i}" for i in range(len(values))]

    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(11, 5))
    x = np.arange(len(values))
    bars = plt.bar(
        x,
        values,
        color="#7AA6C2",
        alpha=0.9,
        width=0.72,
        edgecolor="#3C5D7A",
        linewidth=0.8,
    )

    plt.axhline(
        mean, color="#D95F02", linestyle="--", linewidth=2, label=f"mean {mean:.4f}"
    )
    plt.fill_between(
        [-0.5, len(values) - 0.5],
        [mean - std, mean - std],
        [mean + std, mean + std],
        color="#D95F02",
        alpha=0.12,
        label=f"± std ({std:.4f})",
    )

    plt.xticks(x, labels, rotation=45, ha="right")
    plt.ylabel("Accuracy")
    plt.title(title)
    plt.ylim(0.0, min(1.0, max(float(values.max()) + 0.05, mean + std + 0.05)))
    plt.grid(True, axis="y", linestyle="--", alpha=0.3)
    plt.legend(loc="upper left")

    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.008,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    plt.tight_layout()
    plt.savefig(output_path, format="svg", dpi=300)
    plt.close()

    print(f"saved sub accuracy svg: {output_path}")
    print(f"mean: {mean:.4f} | std: {std:.4f}")
    return output_path


def plot_csv(csv_name: str, cfg: dict) -> Path:
    csv_path = BASE_DIR / csv_name
    steps, values = read_step_value(csv_path)

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    output_path = SAVE_DIR / cfg["output_svg"]

    plt.figure(figsize=(9, 5))
    plt.plot(steps, values, label=cfg.get("legend", "Value"), linewidth=2)
    plt.xlabel(cfg.get("xlabel"))
    plt.ylabel(cfg.get("ylabel"))
    plt.title(cfg.get("title", csv_path.stem))
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, format="svg", dpi=300)
    plt.close()

    return output_path


def calculate_mean_std():
    best_items = []
    for csv_path in sorted(BASE_DIR.glob("*.csv")):
        _, values = read_step_value(csv_path)
        if values:
            best_items.append(
                {
                    "sub": extract_sub_id(csv_path),
                    "file": csv_path.name,
                    "best_acc": max(values),
                }
            )

    if best_items:
        best_items = sorted(best_items, key=lambda item: item["sub"])
        best_values = np.asarray([item["best_acc"] for item in best_items], dtype=float)
        SAVE_DIR.mkdir(parents=True, exist_ok=True)
        with SUMMARY_YAML.open("w", encoding="utf-8") as f:
            f.write("best_acc_each_sub:\n")
            for item in best_items:
                f.write(f"  sub{item['sub']}: {item['best_acc']:.8f}\n")
            f.write(f"mean: {best_values.mean():.8f}\n")
            f.write(f"std: {best_values.std():.8f}\n")
            f.write(f"count: {len(best_values)}\n")
        print("Best Acc by Sub:")
        for item in best_items:
            print(f"sub{item['sub']}: {item['best_acc']:.8f} ({item['file']})")
        print(f"Best Acc Values: {best_values}")
        print(f"Best Acc Mean±Std: {best_values.mean():.4f} ± {best_values.std():.4f}")
        print(f"saved yaml: {SUMMARY_YAML}")


def compare_methods_acc():
    labels, means, stds = [], [], []
    for name, yaml_path in METHOD_SUMMARIES.items():
        if not yaml_path.exists():
            continue
        _, mean, std = load_summary_yml(yaml_path)
        labels.append(name)
        means.append(mean)
        stds.append(std)

    if not labels:
        return

    means_arr = np.asarray(means, dtype=float)
    stds_arr = np.asarray(stds, dtype=float)

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "methods": [
            {
                "name": label,
                "mean": float(mean),
                "std": float(std),
            }
            for label, mean, std in zip(labels, means_arr.tolist(), stds_arr.tolist())
        ]
    }
    with COMPARE_YAML.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, allow_unicode=True, sort_keys=False)

    plt.figure(figsize=(9, 5))
    x = np.arange(len(labels))
    colors = [METHOD_COLORS.get(label, "#B0B0B0") for label in labels]
    plt.bar(
        x,
        means_arr,
        color=colors,
        yerr=stds_arr,
        capsize=6,
        alpha=1,
        error_kw={
            "ecolor": (0.2, 0.2, 0.2, 0.5),
            "elinewidth": 1.2,
            "capthick": 1.2,
        },
    )
    plt.xticks(x, labels)
    plt.ylabel("Best Accuracy")
    plt.title("Methods Comparison: Mean ± Std")
    plt.ylim(0.0, min(1.0, float(np.max(means_arr + stds_arr)) * 1.1))
    plt.grid(True, axis="y", linestyle="--", alpha=0.3)
    for idx, (mean, std) in enumerate(zip(means_arr, stds_arr)):
        plt.text(
            idx,
            mean + 0.005,
            f"{mean:.3f}\n±{std:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    plt.tight_layout()
    plt.savefig(COMPARE_SVG, format="svg", dpi=300)
    plt.close()

    print("\nMethods ranking:")
    for label, mean, std in zip(labels, means_arr, stds_arr):
        print(f"{label}: {mean:.4f} ± {std:.4f}")
    print(f"saved compare yaml: {COMPARE_YAML}")
    print(f"saved compare svg: {COMPARE_SVG}")


def plot_one_curve():
    for csv_name, cfg in PLOTS_ONE.items():
        output_path = plot_csv(csv_name, cfg)
        print(f"saved: {output_path}")


def main() -> None:
    # calculate_mean_std()
    # plot_sub_acc_bar()
    compare_methods_acc()
    # plot_one_curve()


if __name__ == "__main__":
    main()
