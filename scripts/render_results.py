"""Render README/REPORT tables from the result files (English and Russian).

Reads results/meta_results_{own,pymfe}{,_ungrouped}.csv,
results/wilcoxon_{own,pymfe}.csv, results/extraction_time_{own,pymfe}.csv and
results/invariance_audit_summary.csv so every document quotes exactly the same
numbers from one source.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

LEARNER_LABELS = {
    "random_forest": ("Random forest (meta)", "Случайный лес (мета-модель)"),
    "logistic": ("Logistic regression (meta)", "Логистическая регрессия (мета-модель)"),
    "knn": ("kNN (meta)", "kNN (мета-модель)"),
    "majority": ("Majority baseline", "Базовая стратегия: самый частый класс"),
    "single_best": ("Single-best baseline", "Базовая стратегия: глобально лучший алгоритм"),
}
BASELINE_LABELS = {
    "majority": ("vs majority", "против частого класса"),
    "single_best": ("vs single-best", "против глобально лучшего"),
}
PROTOCOL_SUFFIX = {"grouped": "", "ungrouped": "_ungrouped"}


def learner_table(kind: str, protocol: str, lang: int) -> str:
    """Markdown table of meta-learners vs baselines for one feature set/protocol."""
    frame = pd.read_csv(RESULTS_DIR / f"meta_results_{kind}{PROTOCOL_SUFFIX[protocol]}.csv")
    headers = (
        ["Meta-learner", "Meta-accuracy (mean ± std)", "Regret vs oracle (mean ± std)"],
        [
            "Мета-модель",
            "Мета-точность (среднее ± ст. откл.)",
            "Проигрыш оракулу (среднее ± ст. откл.)",
        ],
    )[lang]
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for record in frame.to_dict("records"):
        label = LEARNER_LABELS[str(record["learner"])][lang]
        lines.append(
            f"| {label} | {record['accuracy_mean']:.3f} ± {record['accuracy_std']:.3f} "
            f"| {record['regret_mean']:.4f} ± {record['regret_std']:.4f} |"
        )
    return "\n".join(lines)


def wilcoxon_table(kind: str, lang: int) -> str:
    """Paired Wilcoxon (grouped folds): learners vs both baselines."""
    frame = pd.read_csv(RESULTS_DIR / f"wilcoxon_{kind}.csv")
    headers = (
        ["Learner", "Baseline", "Mean regret difference", "p-value (one-sided)"],
        ["Мета-модель", "Базовая стратегия", "Средняя разность проигрыша", "p-значение"],
    )[lang]
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for record in frame.to_dict("records"):
        learner = LEARNER_LABELS[str(record["learner"])][lang]
        baseline = BASELINE_LABELS[str(record["baseline"])][lang]
        lines.append(
            f"| {learner} | {baseline} | {record['mean_regret_difference']:+.4f} "
            f"| {record['p_value']:.4g} |"
        )
    return "\n".join(lines)


def comparison_table(lang: int) -> str:
    """Own vs PyMFE: best meta-learner quality (grouped) and extraction time."""
    rows = []
    for kind in ("own", "pymfe"):
        frame = pd.read_csv(RESULTS_DIR / f"meta_results_{kind}.csv")
        best = frame.sort_values("regret_mean").iloc[0]
        timing = pd.read_csv(RESULTS_DIR / f"extraction_time_{kind}.csv", index_col=0)
        n_features = pd.read_csv(
            RESULTS_DIR / f"metafeatures_{kind}.csv", index_col=0, nrows=1
        ).shape[1]
        rows.append(
            {
                "kind": kind,
                "n": n_features,
                "acc": f"{best['accuracy_mean']:.3f}",
                "regret": f"{best['regret_mean']:.4f}",
                "median_s": f"{timing['extraction_seconds'].median():.2f}",
                "total_s": f"{timing['extraction_seconds'].sum():.0f}",
            }
        )
    headers = (
        [
            "Feature set",
            "# features",
            "Best meta-accuracy",
            "Best regret",
            "Median s/dataset",
            "Total s",
        ],
        [
            "Набор метапризнаков",
            "Число признаков",
            "Лучшая мета-точность",
            "Лучший проигрыш оракулу",
            "Медиана, с/набор",
            "Всего, с",
        ],
    )[lang]
    labels = {
        "own": ("Own (hand-implemented)", "Собственные (реализованы вручную)"),
        "pymfe": ("PyMFE", "PyMFE"),
    }
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for row in rows:
        lines.append(
            f"| {labels[row['kind']][lang]} | {row['n']} | {row['acc']} | {row['regret']} "
            f"| {row['median_s']} | {row['total_s']} |"
        )
    return "\n".join(lines)


def invariance_table(lang: int) -> str:
    """Permutation-invariance audit summary per extractor and feature group."""
    frame = pd.read_csv(RESULTS_DIR / "invariance_audit_summary.csv")
    aggregated = frame.groupby(["extractor", "group"])[["invariant", "total"]].sum().reset_index()
    headers = (
        ["Extractor", "Feature group", "Invariant / total"],
        ["Экстрактор", "Группа признаков", "Инвариантно / всего"],
    )[lang]
    extractor_labels = {
        "own": ("Own (stabilized)", "Собственный (со стабилизацией)"),
        "pymfe_stabilized": ("PyMFE on stabilized data", "PyMFE на стабилизированных данных"),
        "pymfe_raw": ("PyMFE on raw order", "PyMFE на исходном порядке"),
    }
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for record in aggregated.to_dict("records"):
        label = extractor_labels.get(str(record["extractor"]), (record["extractor"],) * 2)[lang]
        lines.append(
            f"| {label} | {record['group']} | {int(record['invariant'])} / {int(record['total'])} |"
        )
    return "\n".join(lines)


def main() -> None:
    """Print all tables in both languages."""
    for lang, title in ((0, "English"), (1, "Russian")):
        print(f"\n## {title}\n")
        for kind in ("own", "pymfe"):
            for protocol in ("grouped", "ungrouped"):
                print(f"### {kind} / {protocol}\n")
                print(learner_table(kind, protocol, lang))
                print()
            print(f"### wilcoxon {kind}\n")
            print(wilcoxon_table(kind, lang))
            print()
        print("### comparison (grouped)\n")
        print(comparison_table(lang))
        print()
        print("### invariance audit\n")
        print(invariance_table(lang))
        print()


if __name__ == "__main__":
    main()
