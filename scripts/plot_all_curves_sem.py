import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# -----------------------------
# 스타일 설정
# -----------------------------
sns.set_theme(style="white", context="talk", font_scale=1.0)

plt.rcParams.update({
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 1.0,
    "grid.alpha": 0.2,
})

COLORS = {
    "zero": "#E1840A",
    "res": "#0F9EC9",
    "random": "#0DBD33",
}

# -----------------------------
# 경로 설정
# -----------------------------
ZERO_DIR = Path("analysis/cumulative_ablation_zero")
RES_DIR  = Path("analysis/cumulative_ablation_resampling")
RAND_DIR_PREFIX = "analysis/cumulative_ablation_random_seed"

SAVE_DIR = Path("analysis/plots_sem")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

METRIC = "base_token_rank_post_mean"

# -----------------------------
# 유틸
# -----------------------------
def load_curve(path):
    return pd.read_csv(path)


def get_all_datasets(base_dir):
    return sorted([
        p.parent.relative_to(base_dir)
        for p in base_dir.rglob("curve.csv")
    ])


def load_random_curves(dataset):
    curves = []
    for s in range(5):
        p = Path(f"{RAND_DIR_PREFIX}{s}") / dataset / "curve.csv"
        if p.exists():
            curves.append(pd.read_csv(p))
    return curves


# -----------------------------
# rank → Δrank
# -----------------------------
def to_improvement(curve):
    y = curve[METRIC].values
    baseline = y[0]
    return baseline - y


# -----------------------------
# 스타일 공통
# -----------------------------
def apply_style(ax):
    ax.legend(
        frameon=False,
        fontsize=9,
        handlelength=1.5,
        loc="best"
    )

    ax.tick_params(axis='both', labelsize=9)

    ax.grid(True, linestyle='--', alpha=0.25)

    ax.locator_params(axis='y', nbins=5)


# -----------------------------
# dataset별 그래프
# -----------------------------
def plot_per_dataset(dataset):
    zero_path = ZERO_DIR / dataset / "curve.csv"
    res_path  = RES_DIR  / dataset / "curve.csv"

    if not zero_path.exists() or not res_path.exists():
        print(f"[SKIP] {dataset}")
        return

    zero = load_curve(zero_path)
    res  = load_curve(res_path)
    random_curves = load_random_curves(dataset)

    x = zero["cumulative_head_count"].values

    fig, ax = plt.subplots(figsize=(7, 4.5))

    zero_y = to_improvement(zero)
    res_y  = to_improvement(res)

    # Zero
    ax.plot(x, zero_y, label="Zero Ablation",
            linewidth=2.5, color=COLORS["zero"])

    # Resampling
    ax.plot(x, res_y, label="Activation Patching",
            linewidth=2.5, color=COLORS["res"])

    # Random (seed variance)
    if random_curves:
        ys = np.array([to_improvement(c) for c in random_curves])
        mean = ys.mean(axis=0)
        std  = ys.std(axis=0)

        ax.plot(x, mean, label="Random",
                linestyle="--", linewidth=2,
                color=COLORS["random"])

        ax.fill_between(
            x, mean - std, mean + std,
            color=COLORS["random"], alpha=0.12
        )

    # 기준선
    ax.axhline(0, linestyle='--', linewidth=1.0, color='gray', alpha=0.3)

    # 라벨
    ax.set_title(str(dataset), fontsize=13, weight='bold')
    ax.set_xlabel("Heads Removed", fontsize=10)
    ax.set_ylabel("Performance Change (Δ rank)", fontsize=10)

    apply_style(ax)

    plt.tight_layout(pad=1.2)

    save_path = SAVE_DIR / f"{str(dataset).replace('/', '_')}.png"
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()

    print("[SAVED]", save_path)


# -----------------------------
# 전체 평균 그래프 (std 포함 핵심)
# -----------------------------
def plot_average():
    datasets = get_all_datasets(ZERO_DIR)

    zero_all = []
    res_all  = []
    rand_dataset_means = []

    for dataset in datasets:
        z_path = ZERO_DIR / dataset / "curve.csv"
        r_path = RES_DIR  / dataset / "curve.csv"

        if not z_path.exists() or not r_path.exists():
            continue

        z = load_curve(z_path)
        r = load_curve(r_path)

        zero_all.append(to_improvement(z))
        res_all.append(to_improvement(r))

        rand_curves = load_random_curves(dataset)
        if rand_curves:
            ys = np.array([to_improvement(rc) for rc in rand_curves])
            rand_dataset_means.append(ys.mean(axis=0))

    zero_all = np.array(zero_all)
    res_all  = np.array(res_all)
    rand_dataset_means = np.array(rand_dataset_means)

    x = range(1, zero_all.shape[1] + 1)

    fig, ax = plt.subplots(figsize=(7, 4.5))

    # Zero + std
    zero_mean = zero_all.mean(axis=0)
    zero_sem  = zero_all.std(axis=0) / np.sqrt(len(zero_all))

    ax.plot(x, zero_mean,
            label="Zero Ablation",
            linewidth=2.5, color=COLORS["zero"])

    ax.fill_between(
        x,
        zero_mean - zero_sem,
        zero_mean + zero_sem,
        color=COLORS["zero"],
        alpha=0.12
    )

    # Resampling + std
    res_mean = res_all.mean(axis=0)
    res_sem  = res_all.std(axis=0) / np.sqrt(len(res_all))

    ax.plot(x, res_mean,
            label="Activation Patching",
            linewidth=2.5, color=COLORS["res"])

    ax.fill_between(
        x,
        res_mean - res_sem,
        res_mean + res_sem,
        color=COLORS["res"],
        alpha=0.12
    )

    # Random
    if len(rand_dataset_means) > 0:
        rand_mean = rand_dataset_means.mean(axis=0)
        rand_sem  = rand_dataset_means.std(axis=0) / np.sqrt(len(rand_dataset_means))

        ax.plot(x, rand_mean,
                label="Random",
                linestyle="--", linewidth=2,
                color=COLORS["random"])

        ax.fill_between(
            x,
            rand_mean - rand_sem,
            rand_mean + rand_sem,
            color=COLORS["random"],
            alpha=0.12
        )

    # 기준선
    ax.axhline(0, linestyle='--', linewidth=1.0, color='gray', alpha=0.3)

    # 라벨
    ax.set_title("Average over all datasets", fontsize=13, weight='bold')
    ax.set_xlabel("Heads Removed", fontsize=10)
    ax.set_ylabel("Performance Change (Δ rank)", fontsize=10)

    apply_style(ax)

    plt.tight_layout()

    save_path = SAVE_DIR / "average_curve.png"
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()

    print("[SAVED]", save_path)


# -----------------------------
# main
# -----------------------------
def main():
    datasets = get_all_datasets(ZERO_DIR)
    print("Total datasets:", len(datasets))

    for d in datasets:
        plot_per_dataset(d)

    plot_average()


if __name__ == "__main__":
    main()