
from __future__ import annotations

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from matplotlib.figure import Figure

_TEXT = "#E4E8F1"
_GRID = "rgba(255,255,255,0.08)"
_ACCENT = "#7C9CFF"
_ACCENT2 = "#A77CFF"
_ACCENT3 = "#FF9C7C"
_MPL_BG = "#0E141F"
_MPL_BORDER = "#2A3343"


def _style_plotly(fig: go.Figure, grid: bool = True) -> go.Figure:
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color=_TEXT,
        margin=dict(l=10, r=10, t=50, b=10),
    )
    if grid:
        fig.update_xaxes(gridcolor=_GRID, zerolinecolor=_GRID)
        fig.update_yaxes(gridcolor=_GRID, zerolinecolor=_GRID)
    return fig


def _style_mpl(fig: Figure, *axes) -> Figure:
    fig.patch.set_facecolor(_MPL_BG)
    for ax in axes:
        ax.set_facecolor(_MPL_BG)
        ax.tick_params(colors=_TEXT)
        ax.xaxis.label.set_color(_TEXT)
        ax.yaxis.label.set_color(_TEXT)
        ax.title.set_color(_TEXT)
        for spine in ax.spines.values():
            spine.set_color(_MPL_BORDER)
        legend = ax.get_legend()
        if legend is not None:
            legend.get_frame().set_facecolor(_MPL_BG)
            legend.get_frame().set_edgecolor(_MPL_BORDER)
            for text in legend.get_texts():
                text.set_color(_TEXT)
    return fig


def feature_histogram(values, name: str) -> tuple[go.Figure, dict]:
    
    v = np.asarray(values, dtype=np.float64)
    v = v[~np.isnan(v)]
    stats = {
        "mean": float(v.mean()),
        "median": float(np.median(v)),
        "std": float(v.std()),
        "min": float(v.min()),
        "max": float(v.max()),
    }

    fig = px.histogram(
        x=v, nbins=30, opacity=0.85,
        color_discrete_sequence=[_ACCENT], title=f"Розподіл: {name}",
    )
    fig.add_vline(x=stats["mean"], line_dash="dash", line_color=_ACCENT2)
    fig.add_vline(x=stats["median"], line_dash="dot", line_color=_ACCENT3)
    fig.add_trace(go.Scatter(
        x=[None], y=[None], mode="lines", name=f"Середнє = {stats['mean']:.2f}",
        line=dict(color=_ACCENT2, dash="dash"),
    ))
    fig.add_trace(go.Scatter(
        x=[None], y=[None], mode="lines", name=f"Медіана = {stats['median']:.2f}",
        line=dict(color=_ACCENT3, dash="dot"),
    ))
    fig.update_layout(
        xaxis_title=name, yaxis_title="Кількість", bargap=0.05,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return _style_plotly(fig), stats


def scatter_latent(
    latent: np.ndarray,
    target: np.ndarray | None = None,
    target_names: list[str] | None = None,
    title: str = "Латентний простір",
) -> go.Figure:
    """Інтерактивна діаграма розсіювання латентного простору (2D або 3D).

    Якщо компонент більше 3 — беремо перші три (для візуалізації).
    """
    dim = min(latent.shape[1], 3)
    coords = latent[:, :dim]

    color = None
    continuous = False
    if target is not None:
        target = np.asarray(target)
        if target_names is not None:
            color = np.array([target_names[int(t)] for t in target])
        elif np.issubdtype(target.dtype, np.floating):
            color = target          
            continuous = True
        else:
            color = target.astype(str)

    labels = {"x": "Компонента 1", "y": "Компонента 2", "z": "Компонента 3"}
    if dim >= 3:
        fig = px.scatter_3d(
            x=coords[:, 0], y=coords[:, 1], z=coords[:, 2],
            color=color, title=title, labels=labels, opacity=0.7,
        )
    elif dim == 2:
        fig = px.scatter(
            x=coords[:, 0], y=coords[:, 1],
            color=color, title=title, labels=labels, opacity=0.7,
        )
    else:  
        fig = px.scatter(
            x=coords[:, 0], y=np.zeros(len(coords)),
            color=color, title=title, labels=labels, opacity=0.7,
        )
    fig.update_traces(marker=dict(size=5))
    if continuous:
        fig.update_layout(coloraxis_colorbar_title="Позиція")
    else:
        fig.update_layout(legend_title_text="Клас")
    
    return _style_plotly(fig, grid=(dim < 3))


def scree_plot(eigenvalues: np.ndarray, title: str = "Графік власних значень (Scree)") -> Figure:
    
    eigenvalues = np.asarray(eigenvalues, dtype=np.float64)
    ratio = eigenvalues / eigenvalues.sum()
    cumulative = np.cumsum(ratio)
    x = np.arange(1, len(ratio) + 1)

    fig = Figure(figsize=(7, 4))
    ax = fig.add_subplot(111)
    ax.bar(x, ratio, alpha=0.6, label="Пояснена дисперсія")
    ax.plot(x, cumulative, "o-", color="crimson", label="Накопичена дисперсія")
    ax.axhline(0.95, ls="--", color="gray", lw=1, label="95% інформації")
    ax.set_xlabel("Номер компоненти")
    ax.set_ylabel("Частка дисперсії")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return _style_mpl(fig, ax)


def loss_curve(
    train_loss: list[float],
    val_loss: list[float] | None = None,
    title: str = "Крива навчання",
) -> Figure:
    """Графік втрат за епохами (навчальна та валідаційна)."""
    fig = Figure(figsize=(7, 4))
    ax = fig.add_subplot(111)
    epochs = range(1, len(train_loss) + 1)
    ax.plot(epochs, train_loss, label="Навчальна (train)")
    if val_loss and not all(np.isnan(val_loss)):
        ax.plot(epochs, val_loss, label="Валідаційна (val)")
    ax.set_xlabel("Епоха")
    ax.set_ylabel("Втрата (MSE)")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return _style_mpl(fig, ax)


def image_reconstruction_grid(
    originals: np.ndarray,
    reconstructions: dict[str, np.ndarray],
    image_shape: tuple[int, int],
    n: int = 8,
) -> Figure:
    """Сітка: верхній рядок — оригінали, далі — відновлення кожним методом.

    Args:
        originals: Масив оригінальних зразків (n_samples, n_features).
        reconstructions: {назва_методу: відновлені дані}.
        image_shape: Розмір зображення (висота, ширина).
        n: Скільки прикладів показати.
    """
    n = min(n, originals.shape[0])
    rows = 1 + len(reconstructions)
    fig = Figure(figsize=(1.3 * n, 1.4 * rows))
    fig.patch.set_facecolor(_MPL_BG)

    def _imshow(ax, vec):
        ax.imshow(vec.reshape(image_shape), cmap="gray")
        ax.axis("off")

    def _row_label(ax, text):
        ax.text(-0.35, 0.5, text, transform=ax.transAxes, ha="right",
                va="center", fontsize=9, color=_TEXT)

    for j in range(n):
        ax = fig.add_subplot(rows, n, j + 1)
        _imshow(ax, originals[j])
        if j == 0:
            _row_label(ax, "Оригінал")

    for i, (name, recon) in enumerate(reconstructions.items(), start=1):
        for j in range(n):
            ax = fig.add_subplot(rows, n, i * n + j + 1)
            _imshow(ax, recon[j])
            if j == 0:
                _row_label(ax, name)
    fig.tight_layout()
    return fig


def mse_vs_components(
    ks: list[int], mse_values: list[float],
    title: str = "Похибка відновлення vs кількість компонент",
) -> Figure:
    """Графік залежності MSE від кількості компонент (для лінійних методів)."""
    fig = Figure(figsize=(7, 4))
    ax = fig.add_subplot(111)
    ax.plot(ks, mse_values, "o-", color=_ACCENT)
    ax.set_xlabel("Кількість компонент")
    ax.set_ylabel("MSE відновлення")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return _style_mpl(fig, ax)


def tsne_2d(X: np.ndarray, perplexity: int = 30, max_samples: int = 1500, seed: int = 42):
    
    from sklearn.manifold import TSNE

    X = np.asarray(X, dtype=np.float64)
    idx = None
    if X.shape[0] > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(X.shape[0], size=max_samples, replace=False)
        X = X[idx]
    perplexity = min(perplexity, max(5, X.shape[0] // 4))
    emb = TSNE(n_components=2, perplexity=perplexity, init="pca",
               random_state=seed).fit_transform(X)
    return emb, idx


def error_distribution(errors: np.ndarray, title: str = "Розподіл похибки відновлення") -> Figure:
    """Гістограма похибки відновлення по обʼєктах (де метод помиляється сильніше)."""
    errors = np.asarray(errors, dtype=np.float64)
    fig = Figure(figsize=(7, 4))
    ax = fig.add_subplot(111)
    ax.hist(errors, bins=40, color=_ACCENT, alpha=0.85)
    ax.axvline(float(np.mean(errors)), ls="--", color=_ACCENT2, label="середнє")
    ax.set_xlabel("Похибка відновлення (MSE на обʼєкт)")
    ax.set_ylabel("Кількість обʼєктів")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return _style_mpl(fig, ax)


def image_grid(images: np.ndarray, image_shape: tuple[int, int],
               title: str = "", n: int = 10) -> Figure:
    """Рядок зображень (для згенерованих VAE зразків)."""
    n = min(n, images.shape[0])
    fig = Figure(figsize=(1.3 * n, 1.6))
    fig.patch.set_facecolor(_MPL_BG)
    for j in range(n):
        ax = fig.add_subplot(1, n, j + 1)
        ax.imshow(np.clip(images[j].reshape(image_shape), 0, 1), cmap="gray")
        ax.axis("off")
    if title:
        fig.suptitle(title, color=_TEXT, fontsize=11)
    fig.tight_layout()
    return fig


def comparison_bar(rows: list[dict], metric: str = "MSE") -> go.Figure:
    """Стовпчиковий графік порівняння методів за обраною метрикою."""
    methods = [r["Метод"] for r in rows]
    values = [r[metric] for r in rows]
    fig = go.Figure(go.Bar(x=methods, y=values, text=values, textposition="auto",
                           marker_color=_ACCENT))
    fig.update_layout(
        title=f"Порівняння методів за метрикою {metric}",
        xaxis_title="Метод",
        yaxis_title=metric,
    )
    return _style_plotly(fig)
