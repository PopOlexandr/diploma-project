
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Dataset:
    

    name: str
    X: pd.DataFrame
    target: np.ndarray | None = None
    target_names: list[str] | None = None
    description: str = ""
    is_image: bool = False
    image_shape: tuple[int, int] | None = None
    meta: dict = field(default_factory=dict)

    @property
    def n_samples(self) -> int:
        return self.X.shape[0]

    @property
    def n_features(self) -> int:
        return self.X.shape[1]


BUILTIN_DATASETS: dict[str, str] = {
    "wine": "Wine — хімічний аналіз вин (13 ознак, 3 класи)",
    "breast_cancer": "Breast Cancer — діагностика пухлин (30 ознак, 2 класи)",
    "iris": "Iris — види ірисів (4 ознаки, 3 класи)",
    "digits": "Digits 8×8 — рукописні цифри (миттєво, 64 ознаки)",
    "mnist": "MNIST 28×28 — рукописні цифри (завантаження з мережі)",
    "swiss_roll": "Swiss Roll — синтетичний нелінійний 3D-набір",
    "s_curve": "S-крива — синтетичний нелінійний 3D-набір",
}


def load_builtin(key: str, mnist_subset: int = 3000) -> Dataset:
    
    if key in ("wine", "breast_cancer", "iris"):
        return _load_sklearn_tabular(key)
    if key == "digits":
        return _load_digits()
    if key == "mnist":
        return _load_mnist(subset=mnist_subset)
    if key in ("swiss_roll", "s_curve"):
        return _load_manifold(key)
    raise ValueError(f"Невідомий набір даних: {key!r}")


def _load_sklearn_tabular(key: str) -> Dataset:
    from sklearn import datasets as sk

    loaders = {
        "wine": sk.load_wine,
        "breast_cancer": sk.load_breast_cancer,
        "iris": sk.load_iris,
    }
    bunch = loaders[key]()
    X = pd.DataFrame(bunch.data, columns=bunch.feature_names)
    return Dataset(
        name=key,
        X=X,
        target=bunch.target,
        target_names=list(bunch.target_names),
        description=bunch.DESCR.strip().split("\n")[0] if hasattr(bunch, "DESCR") else "",
    )


def _load_digits() -> Dataset:
    from sklearn.datasets import load_digits

    bunch = load_digits()
    X = pd.DataFrame(
        bunch.data / 16.0,
        columns=[f"px_{i}" for i in range(bunch.data.shape[1])],
    )
    return Dataset(
        name="digits",
        X=X,
        target=bunch.target,
        target_names=[str(i) for i in range(10)],
        description="Рукописні цифри 8×8 пікселів (sklearn load_digits).",
        is_image=True,
        image_shape=(8, 8),
    )


def _load_mnist(subset: int = 3000) -> Dataset:
    
    from sklearn.datasets import fetch_openml

    bunch = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
    data = bunch.data.astype(np.float32) / 255.0
    targets = bunch.target.astype(int)
    if subset and subset < data.shape[0]:
        rng = np.random.default_rng(42)
        idx = rng.choice(data.shape[0], size=subset, replace=False)
        data, targets = data[idx], targets[idx]
    X = pd.DataFrame(data, columns=[f"px_{i}" for i in range(data.shape[1])])
    return Dataset(
        name="mnist",
        X=X,
        target=targets,
        target_names=[str(i) for i in range(10)],
        description=f"MNIST 28×28, підмножина {data.shape[0]} зразків.",
        is_image=True,
        image_shape=(28, 28),
    )


def _load_manifold(key: str, n_samples: int = 2000, noise: float = 0.05) -> Dataset:
    
    from sklearn.datasets import make_s_curve, make_swiss_roll

    if key == "swiss_roll":
        data, color = make_swiss_roll(n_samples=n_samples, noise=noise, random_state=42)
        name, human = "swiss_roll", "Швейцарський рулет (Swiss Roll)"
    else:
        data, color = make_s_curve(n_samples=n_samples, noise=noise, random_state=42)
        name, human = "s_curve", "S-крива (S-curve)"

    X = pd.DataFrame(data, columns=["x", "y", "z"])
    return Dataset(
        name=name,
        X=X,
        target=color,           
        target_names=None,      
        description=f"{human}: синтетичний нелінійний 3D-набір, "
                    f"{n_samples} точок, шум {noise}.",
        meta={"continuous_target": True},
    )


def load_csv(file, **read_kwargs) -> Dataset:
    
    df = pd.read_csv(file, **read_kwargs)
    return Dataset(
        name="Власний CSV",
        X=df,
        description=f"Завантажений файл: {df.shape[0]} рядків, {df.shape[1]} стовпців.",
    )
