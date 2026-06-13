
from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np


def reconstruction_mse(original: np.ndarray, reconstructed: np.ndarray) -> float:
    original = np.asarray(original, dtype=np.float64)
    reconstructed = np.asarray(reconstructed, dtype=np.float64)
    return float(np.mean((original - reconstructed) ** 2))


def reconstruction_r2(original: np.ndarray, reconstructed: np.ndarray) -> float:
    
    original = np.asarray(original, dtype=np.float64)
    reconstructed = np.asarray(reconstructed, dtype=np.float64)
    ss_res = np.sum((original - reconstructed) ** 2)
    ss_tot = np.sum((original - original.mean(axis=0)) ** 2)
    if ss_tot == 0:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def reconstruction_mae(original: np.ndarray, reconstructed: np.ndarray) -> float:
    original = np.asarray(original, dtype=np.float64)
    reconstructed = np.asarray(reconstructed, dtype=np.float64)
    return float(np.mean(np.abs(original - reconstructed)))


def trustworthiness_score(
    X: np.ndarray, latent: np.ndarray, n_neighbors: int = 10, max_samples: int = 1000
) -> float:
    """Trustworthiness ∈ [0, 1]: наскільки добре збережено локальну структуру.

    Оцінює, чи залишаються найближчі сусіди точки в латентному просторі тими
    самими, що й у вихідному. 1 — структуру збережено ідеально. На відміну від
    MSE, метрика оцінює не точність відновлення, а збереження взаємного
    розташування точок — це ключове для зменшення розмірності.

    Для великих наборів обчислюється на випадковій підмножині (``max_samples``),
    бо алгоритм має квадратичну складність.
    """
    from sklearn.manifold import trustworthiness

    X = np.asarray(X, dtype=np.float64)
    Z = np.asarray(latent, dtype=np.float64)
    n = X.shape[0]
    if n > max_samples:
        rng = np.random.default_rng(0)
        idx = rng.choice(n, size=max_samples, replace=False)
        X, Z = X[idx], Z[idx]
    n_neighbors = min(n_neighbors, X.shape[0] - 1)
    if n_neighbors < 1:
        return float("nan")
    return float(trustworthiness(X, Z, n_neighbors=n_neighbors))


def classification_accuracy(
    latent: np.ndarray,
    target,
    n_neighbors: int = 5,
    test_size: float = 0.3,
    max_samples: int = 3000,
    seed: int = 42,
) -> float:
    """Точність KNN-класифікатора, навченого на стиснених даних.

    Відповідає на питання «чи зберігає стиснення корисну інформацію?»: якщо на
    латентному представленні класи все ще добре розділяються, то зменшення
    розмірності не знищило корисний сигнал. Повертає частку правильних
    відповідей на тестовій вибірці; ``nan`` — якщо мітки відсутні чи неперервні.
    """
    if target is None:
        return float("nan")
    target = np.asarray(target)
    if np.issubdtype(target.dtype, np.floating):
        return float("nan")  

    from sklearn.model_selection import train_test_split
    from sklearn.neighbors import KNeighborsClassifier

    Z = np.asarray(latent)
    if Z.shape[0] > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(Z.shape[0], size=max_samples, replace=False)
        Z, target = Z[idx], target[idx]
    if len(np.unique(target)) < 2:
        return float("nan")

    X_tr, X_te, y_tr, y_te = train_test_split(
        Z, target, test_size=test_size, random_state=seed, stratify=target
    )
    knn = KNeighborsClassifier(n_neighbors=min(n_neighbors, len(X_tr)))
    knn.fit(X_tr, y_tr)
    return float(knn.score(X_te, y_te))


@contextmanager
def timer():
    

    class _T:
        elapsed: float = 0.0

    t = _T()
    start = time.perf_counter()
    try:
        yield t
    finally:
        t.elapsed = time.perf_counter() - start


@dataclass
class MethodResult:

    method: str
    dataset: str
    n_components: int
    mse: float
    r2: float
    elapsed_sec: float
    latent: np.ndarray | None = None  
    reconstructed: np.ndarray | None = None  
    mae: float = float("nan")
    trustworthiness: float = float("nan")
    compression_ratio: float = float("nan")  
    knn_accuracy: float = float("nan")  
    params: dict = field(default_factory=dict)  

    def to_row(self) -> dict:
        
        return {
            "Метод": self.method,
            "Набір": self.dataset,
            "Компонент": self.n_components,
            "MSE": round(self.mse, 6),
            "MAE": round(self.mae, 6),
            "R²": round(self.r2, 4),
            "Trustworthiness": round(self.trustworthiness, 4),
            "Точність KNN": round(self.knn_accuracy, 4),
            "Стиснення, x": round(self.compression_ratio, 1),
            "Час, с": round(self.elapsed_sec, 4),
        }


def evaluate(
    *,
    method: str,
    dataset: str,
    n_components: int,
    X: np.ndarray,
    latent: np.ndarray,
    reconstructed: np.ndarray,
    elapsed_sec: float,
    target=None,
    params: dict | None = None,
    with_trustworthiness: bool = True,
) -> MethodResult:
    """Зібрати :class:`MethodResult`, порахувавши всі метрики одразу.

    Централізує обчислення метрик, щоб усі вкладки (PCA/SVD/AE/VAE) рахували їх
    однаково та без дублювання коду.
    """
    n_features = X.shape[1]
    compression = n_features / n_components if n_components else float("nan")
    trust = (
        trustworthiness_score(X, latent)
        if with_trustworthiness and latent is not None
        else float("nan")
    )
    knn = classification_accuracy(latent, target) if latent is not None else float("nan")
    return MethodResult(
        method=method,
        dataset=dataset,
        n_components=n_components,
        mse=reconstruction_mse(X, reconstructed),
        r2=reconstruction_r2(X, reconstructed),
        mae=reconstruction_mae(X, reconstructed),
        elapsed_sec=elapsed_sec,
        latent=latent,
        reconstructed=reconstructed,
        trustworthiness=trust,
        compression_ratio=compression,
        knn_accuracy=knn,
        params=params or {},
    )
