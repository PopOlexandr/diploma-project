
from __future__ import annotations

from datetime import datetime

from .metrics import MethodResult


def _md_table(rows: list[dict]) -> str:
    if not rows:
        return "_Немає даних._"
    headers = list(rows[0].keys())
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    return "\n".join(lines)


def build_report(
    results: dict[str, MethodResult],
    *,
    dataset_name: str,
    n_samples: int | None,
    n_features: int | None,
    scaler: str,
    baseline_knn: float | None = None,
) -> str:
    """Побудувати повний Markdown-звіт за поточними результатами."""
    rows = [r.to_row() for r in results.values()]
    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    parts = [
        "# Звіт про зменшення розмірності даних",
        f"_Сформовано: {now}_",
        "",
        "## Набір даних",
        f"- Назва: **{dataset_name}**",
        f"- Обʼєктів: {n_samples}",
        f"- Ознак (після обробки): {n_features}",
        f"- Масштабування: {scaler or '—'}",
        "",
        "## Результати методів",
        _md_table(rows),
        "",
    ]

    if baseline_knn is not None and baseline_knn == baseline_knn:  # not nan
        parts += [
            f"Базова точність KNN на повних даних: **{baseline_knn:.4f}** "
            "(орієнтир для порівняння зі стисненими даними).",
            "",
        ]

    if rows:
        best_mse = min(rows, key=lambda r: r["MSE"])
        best_r2 = max(rows, key=lambda r: r["R²"])
        fastest = min(rows, key=lambda r: r["Час, с"])
        parts += [
            "## Висновки",
            f"- Найменша похибка відновлення (MSE): **{best_mse['Метод']}** "
            f"({best_mse['MSE']}).",
            f"- Найбільше збереженої інформації (R²): **{best_r2['Метод']}** "
            f"({best_r2['R²']}).",
            f"- Найшвидший метод: **{fastest['Метод']}** ({fastest['Час, с']} с).",
            "",
        ]

    nn_params = {name: r.params for name, r in results.items() if r.params}
    if nn_params:
        parts.append("## Параметри навчання")
        for name, params in nn_params.items():
            pretty = ", ".join(f"{k}={v}" for k, v in params.items())
            parts.append(f"- **{name}**: {pretty}")
        parts.append("")

    return "\n".join(parts)
