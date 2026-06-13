
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import data_loader, preprocessing  # noqa: E402
from core.autoencoder import AutoencoderModel, TrainConfig  # noqa: E402
from core.linear_methods import PCAManual, SVDManual, verify_against_sklearn  # noqa: E402
from core.metrics import reconstruction_mse, reconstruction_r2, timer  # noqa: E402
from core.vae import VAEConfig, VAEModel  # noqa: E402


def main() -> int:
    print("== Завантаження даних (wine) ==")
    ds = data_loader.load_builtin("wine")
    print(f"  {ds.n_samples} рядків × {ds.n_features} ознак")

    print("== Препроцесинг ==")
    pre = preprocessing.preprocess(ds.X, scaler="standard")
    X = pre.X
    for line in pre.report:
        print("  -", line)

    k = 2
    results = []

    print("== PCA (вручну) ==")
    with timer() as t:
        pca = PCAManual(k).fit(X)
        recon = pca.reconstruct(X)
    results.append(("PCA", reconstruction_mse(X, recon), reconstruction_r2(X, recon), t.elapsed))
    print(f"  пояснена дисперсія: {pca.explained_variance_ratio_}")

    print("== SVD (вручну) ==")
    with timer() as t:
        svd = SVDManual(k).fit(X)
        recon = svd.reconstruct(X)
    results.append(("SVD", reconstruction_mse(X, recon), reconstruction_r2(X, recon), t.elapsed))

    print("== Звірка PCA з scikit-learn ==")
    check = verify_against_sklearn(X, k)
    print(f"  max_abs_diff={check['max_abs_diff']:.2e}  match={check['match']}")

    print("== Autoencoder ==")
    with timer() as t:
        ae = AutoencoderModel(TrainConfig(epochs=20, latent_dim=k)).fit(X)
        recon = ae.reconstruct(X)
    results.append(("Autoencoder", reconstruction_mse(X, recon), reconstruction_r2(X, recon), t.elapsed))

    print("== VAE ==")
    with timer() as t:
        vae = VAEModel(VAEConfig(epochs=20, latent_dim=k, beta=0.5)).fit(X)
        recon = vae.reconstruct(X)
    results.append(("VAE", reconstruction_mse(X, recon), reconstruction_r2(X, recon), t.elapsed))

    print("\n== Підсумок ==")
    print(f"  {'Метод':<14}{'MSE':>10}{'R²':>10}{'Час, с':>10}")
    for name, mse, r2, sec in results:
        print(f"  {name:<14}{mse:>10.4f}{r2:>10.4f}{sec:>10.3f}")

    assert check["match"], "Ручний PCA НЕ збігається зі scikit-learn!"
    print("\nУсе працює ✓")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
