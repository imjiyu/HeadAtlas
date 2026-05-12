import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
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
    "res":  "#0F9EC9",
    "random": "#0DBD33",
}

# -----------------------------
# 경로 설정
# -----------------------------
BASE     = Path("analysis/topk_keep_ablation")
ZERO_DIR = BASE / "zero"
RES_DIR  = BASE / "resampling"
RAND_DIR = BASE / "random"

SAVE_DIR = Path("analysis/plots_topk_keep_dense")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

METRIC  = "base_token_rank_post_mean"
LOG2_KS = [1, 2, 4, 8, 16, 32, 64, 128, 256]

# -----------------------------
# 유틸
# -----------------------------
def load_curve(path: Path):
    if not path.exists():

        return None
    return pd.read_csv(path)


def get_baseline_rank(curve: pd.DataFrame) -> float:
    """baseline (all heads) row에서 rank 값 추출."""
    row = curve[curve["keep_k"] == "baseline (all)"]
    if len(row) == 0:
        row = curve[curve["keep_k"].astype(str) == "256"]
    return float(row[METRIC].values[0])


def extract_delta_y(curve: pd.DataFrame, baseline_rank: float, ks=LOG2_KS) -> np.ndarray:
    """
    Δrank = baseline_rank - modified_rank
    양수: rank 상승 = 성능 저하
    0에 가까울수록 baseline과 유사 = 성능 잘 유지
    """
    df = curve.copy()
    df = df[df["keep_k"].apply(lambda x: str(x).isdigit())]
    df["keep_k"] = df["keep_k"].astype(int)

    vals = []
    for k in ks:
        row = df[df["keep_k"] == k]
        if len(row) > 0:
            rank_val = float(row[METRIC].values[0])
            vals.append(baseline_rank - rank_val)
        else:
            vals.append(np.nan)
    return np.array(vals)


def get_all_datasets(base_dir: Path) -> list:
    return sorted([
        p.parent.relative_to(base_dir)
        for p in base_dir.rglob("curve.csv")
    ])


def load_random_delta_ys(dataset, ks=LOG2_KS) -> list:
    ys = []
    for s in range(5):
        p = RAND_DIR / f"seed{s}" / dataset / "curve.csv"
        c = load_curve(p)
        if c is not None:
            baseline_rank = get_baseline_rank(c)
            ys.append(extract_delta_y(c, baseline_rank, ks))
    return ys


def apply_style(ax, title: str):
    ax.set_title(title, fontsize=12, weight="bold")
    ax.set_xlabel("Heads Kept (top-K)", fontsize=10)
    ax.set_ylabel("Δ Rank (baseline - modified)", fontsize=10)
    ax.set_xscale("linear")
    ax.set_xticks(LOG2_KS)
    ax.set_xticklabels([str(k) if k in [1, 4, 8, 32, 64, 128, 256] else "" for k in LOG2_KS])
    #ax.xaxis.set_major_formatter(ticker.ScalarFormatter())
    ax.tick_params(axis="both", labelsize=7)
    # ax.tick_params(axis="x", rotation=45)

    ax.margins(x=0.05)
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.axhline(0, linestyle="--", linewidth=1.0, color="gray", alpha=0.3)
    ax.legend(frameon=False, fontsize=9, handlelength=1.5, loc="best")

# -----------------------------
# dataset별 그래프
# -----------------------------
def plot_per_dataset(dataset):
    zero_curve = load_curve(ZERO_DIR / dataset / "curve.csv")
    res_curve  = load_curve(RES_DIR  / dataset / "curve.csv")

    if zero_curve is None or res_curve is None:
        print(f"[SKIP] {dataset}")
        return

    x = LOG2_KS
    zy = extract_delta_y(zero_curve, get_baseline_rank(zero_curve))
    ry = extract_delta_y(res_curve,  get_baseline_rank(res_curve))
    rand_ys = load_random_delta_ys(dataset)

    fig, ax = plt.subplots(figsize=(7, 4.5))

    ax.plot(x, zy, label="Zero Ablation",
            linewidth=2.5, color=COLORS["zero"], marker="o", markersize=5)
    ax.plot(x, ry, label="Activation Patching",
            linewidth=2.5, color=COLORS["res"],  marker="o", markersize=5)

    if rand_ys:
        rand_arr  = np.array(rand_ys)
        rand_mean = np.nanmean(rand_arr, axis=0)
        rand_sem = np.nanstd(rand_arr, axis=0).flatten() / np.sqrt(len(rand_arr))

        ax.plot(x, rand_mean, label="Random",
                linestyle="--", linewidth=2,
                color=COLORS["random"], marker="o", markersize=5)
        ax.fill_between(x, rand_mean.flatten() - rand_sem, rand_mean.flatten() + rand_sem,
                        color=COLORS["random"], alpha=0.12)

    apply_style(ax, str(dataset))
    plt.tight_layout(pad=1.2)

    save_path = SAVE_DIR / f"{str(dataset).replace('/', '_')}.png"
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print("[SAVED]", save_path)


# -----------------------------
# 전체 평균 그래프
# -----------------------------
def plot_average(datasets):
    zero_all = []
    res_all  = []
    rand_dataset_means = []

    for dataset in datasets:
        zc = load_curve(ZERO_DIR / dataset / "curve.csv")
        rc = load_curve(RES_DIR  / dataset / "curve.csv")
        if zc is None or rc is None:
            continue

        zero_all.append(extract_delta_y(zc, get_baseline_rank(zc)))
        res_all.append(extract_delta_y(rc,  get_baseline_rank(rc)))

        rand_ys = load_random_delta_ys(dataset)
        if rand_ys:
            rand_arr = np.array(rand_ys)
            rand_dataset_means.append(np.nanmean(rand_arr, axis=0))

    if not zero_all:
        print("[SKIP] no data for average plot")
        return

    zero_all = np.array(zero_all)
    res_all  = np.array(res_all)
    x = LOG2_KS

    fig, ax = plt.subplots(figsize=(7, 4.5))

    zero_mean = np.nanmean(zero_all, axis=0)
    zero_sem  = np.nanstd(zero_all,  axis=0) / np.sqrt(len(zero_all))
    ax.plot(x, zero_mean, label="Zero Ablation",
            linewidth=2.5, color=COLORS["zero"], marker="o", markersize=5)
    ax.fill_between(x, zero_mean - zero_sem, zero_mean + zero_sem,
                    color=COLORS["zero"], alpha=0.12)

    res_mean = np.nanmean(res_all, axis=0)
    res_sem  = np.nanstd(res_all,  axis=0) / np.sqrt(len(res_all))
    ax.plot(x, res_mean, label="Activation Patching",
            linewidth=2.5, color=COLORS["res"],  marker="o", markersize=5)
    ax.fill_between(x, res_mean - res_sem, res_mean + res_sem,
                    color=COLORS["res"],  alpha=0.12)

    if rand_dataset_means:
        rand_all  = np.array(rand_dataset_means)
        rand_mean = np.nanmean(rand_all, axis=0)
        rand_sem  = np.nanstd(rand_all,  axis=0).flatten() / np.sqrt(len(rand_all))
        ax.plot(x, rand_mean, label="Random",
                linestyle="--", linewidth=2,
                color=COLORS["random"], marker="o", markersize=5)
        ax.fill_between(x, rand_mean.flatten() - rand_sem, rand_mean.flatten() + rand_sem,
                        color=COLORS["random"], alpha=0.15)

    apply_style(ax, f"Average over all datasets (n={len(zero_all)})")
    plt.tight_layout()

    save_path = SAVE_DIR / "average_curve.png"
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print("[SAVED]", save_path)


# -----------------------------
# main
# -----------------------------
def main():
    datasets = get_all_datasets(ZERO_DIR)
    print(f"Total datasets: {len(datasets)}")
    for d in datasets:
        plot_per_dataset(d)
    plot_average(datasets)


if __name__ == "__main__":
    main()
