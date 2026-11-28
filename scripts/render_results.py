"""Render README/REPORT tables from the result files (English and Russian).

Reads results/meta_results_own.csv, results/meta_results_pymfe.csv and
results/extraction_time_{own,pymfe}.csv so every document quotes exactly the
same numbers from one source.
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


def learner_table(kind: str, lang: int) -> str:
    """Markdown table of meta-learners vs baselines for one feature set."""
    frame = pd.read_csv(RESULTS_DIR / f"meta_results_{kind}.csv")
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


def comparison_table(lang: int) -> str:
    """Own vs PyMFE: best meta-learner quality and extraction time."""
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


def main() -> None:
    """Print all tables in both languages."""
    for lang, title in ((0, "English"), (1, "Russian")):
        print(f"\n## {title}\n")
        for kind in ("own", "pymfe"):
            print(f"### {kind}\n")
            print(learner_table(kind, lang))
            print()
        print("### comparison\n")
        print(comparison_table(lang))
        print()


if __name__ == "__main__":
    main()
