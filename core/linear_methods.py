
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LinearReducer:
    

    n_components: int
    mean_: np.ndarray | None = None
    components_: np.ndarray | None = None  
    explained_variance_: np.ndarray | None = None
    explained_variance_ratio_: np.ndarray | None = None

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Спроєктувати дані у простір головних компонент (стиснення)."""
        Xc = np.asarray(X, dtype=np.float64) - self.mean_
        return Xc @ self.components_.T

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        """Відновити дані з компонент назад у вихідний простір."""
        return np.asarray(Z, dtype=np.float64) @ self.components_ + self.mean_

    def reconstruct(self, X: np.ndarray) -> np.ndarray:
        """Стиснути та одразу відновити (для оцінки втрати інформації)."""
        return self.inverse_transform(self.transform(X))


class PCAManual(LinearReducer):
    """Метод головних компонент через власні вектори коваріаційної матриці.

    Алгоритм:
        1. Центрування даних: Xc = X − mean.
        2. Коваріаційна матриця C = (Xcᵀ · Xc) / (n − 1).
        3. Спектральний розклад: C = V · Λ · Vᵀ (np.linalg.eigh, бо C симетрична).
        4. Сортуємо власні вектори за спаданням власних значень.
        5. Беремо перші ``n_components`` векторів як головні компоненти.
    """

    def __init__(self, n_components: int):
        super().__init__(n_components=n_components)

    def fit(self, X: np.ndarray) -> "PCAManual":
        X = np.asarray(X, dtype=np.float64)
        n_samples = X.shape[0]

        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_

        cov = (Xc.T @ Xc) / (n_samples - 1)

       
        eigvals, eigvecs = np.linalg.eigh(cov)

        order = np.argsort(eigvals)[::-1]
        eigvals = eigvals[order]
        eigvecs = eigvecs[:, order]

        k = self.n_components
        self.components_ = eigvecs[:, :k].T  
        self.explained_variance_ = eigvals[:k]
        total_variance = eigvals.sum()
        self.explained_variance_ratio_ = eigvals[:k] / total_variance
        
        self.all_eigenvalues_ = eigvals
        return self

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class SVDManual(LinearReducer):
    

    def __init__(self, n_components: int):
        super().__init__(n_components=n_components)

    def fit(self, X: np.ndarray) -> "SVDManual":
        X = np.asarray(X, dtype=np.float64)
        n_samples = X.shape[0]

        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_

        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        self.U_, self.S_, self.Vt_ = U, S, Vt

        k = self.n_components
        self.components_ = Vt[:k]  
        self.singular_values_ = S[:k]

        
        variance = (S ** 2) / (n_samples - 1)
        self.explained_variance_ = variance[:k]
        self.explained_variance_ratio_ = variance[:k] / variance.sum()
        self.all_singular_values_ = S
        return self

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def verify_against_sklearn(X: np.ndarray, n_components: int, tol: float = 1e-6) -> dict:
    
    from sklearn.decomposition import PCA as SkPCA

    ours = PCAManual(n_components).fit(X)
    recon_ours = ours.reconstruct(X)

    sk = SkPCA(n_components=n_components).fit(X)
    recon_sk = sk.inverse_transform(sk.transform(X))

    diff = float(np.max(np.abs(recon_ours - recon_sk)))
    return {
        "max_abs_diff": diff,
        "match": diff < tol,
        "explained_ratio_ours": ours.explained_variance_ratio_.tolist(),
        "explained_ratio_sklearn": sk.explained_variance_ratio_.tolist(),
    }
