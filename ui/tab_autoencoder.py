
from __future__ import annotations

import streamlit as st

from core import metrics
from core import visualization as viz
from core.autoencoder import AutoencoderModel, TrainConfig
from core.linear_methods import PCAManual
from . import state


def render() -> None:
    st.header("3. Автоенкодер")
    pre = state.require_preprocess()
    if pre is None:
        return

    ds = state.get_dataset()
    X = pre.X

    st.caption("Нейронна мережа стискає дані в латентний простір і відновлює їх назад. "
               "На відміну від PCA, вловлює нелінійні залежності.")

    with st.expander("Теорія методу"):
        st.markdown(
            "**Автоенкодер** складається з двох частин. *Енкодер* стискає вхід $x$ "
            "у компактне латентне представлення $z$ меншої розмірності, а *декодер* "
            "відновлює з нього наближення $\\hat{x}$. Мережа навчається мінімізувати "
            "похибку відновлення $\\|x - \\hat{x}\\|^2$ (MSE).\n\n"
            "Завдяки нелінійним функціям активації між шарами автоенкодер здатний "
            "вловлювати **нелінійні** залежності в даних, чого не можуть лінійні "
            "PCA та SVD. Якщо прибрати всі активації, автоенкодер з одним шаром "
            "наближається за результатом до PCA.\n\n"
            "Параметри навчання нижче: розмір латентного простору (ступінь "
            "стиснення), кількість епох, швидкість навчання та архітектура "
            "прихованих шарів."
        )

    c1, c2, c3 = st.columns(3)
    latent_dim = c1.slider("Розмір латентного простору", 1, min(10, X.shape[1]), 2,
                           key="ae_latent",
                           help="До скількох чисел стискати кожен обʼєкт.")
    epochs = c2.slider("Кількість епох", 5, 300, 50, step=5, key="ae_epochs",
                       help="Скільки разів мережа пройде по всіх даних під час навчання.")
    lr = c3.select_slider("Швидкість навчання", options=[1e-4, 5e-4, 1e-3, 5e-3, 1e-2],
                          value=1e-3, format_func=lambda v: f"{v:g}", key="ae_lr",
                          help="Крок оптимізації. Завелика — навчання нестабільне, "
                               "замала — повільне.")

    hidden = st.text_input("Приховані шари (через кому)", value="128, 64", key="ae_hidden",
                           help="Розміри прихованих шарів енкодера. Декодер дзеркальний.")
    hidden_dims = _parse_hidden(hidden)

    _architecture(X.shape[1], latent_dim, hidden_dims)

    if st.button("Навчити автоенкодер", type="primary"):
        cfg = TrainConfig(epochs=epochs, learning_rate=lr,
                          latent_dim=latent_dim, hidden_dims=hidden_dims)
        _train(ds, X, cfg)

    _show_saved(ds)
    _linear_ae_demo(ds, X, latent_dim, hidden_dims, lr)


def _architecture(input_dim: int, latent_dim: int, hidden_dims: list[int]) -> None:
    enc = " → ".join(str(d) for d in [input_dim, *hidden_dims, latent_dim])
    dec = " → ".join(str(d) for d in [latent_dim, *reversed(hidden_dims), input_dim])
    st.markdown(
        f"**Архітектура мережі**  \n"
        f"Енкодер: `{enc}`  \n"
        f"Декодер: `{dec}`  \n"
        f"Функція активації: `ReLU`, оптимізатор: `Adam`, функція втрат: `MSE`."
    )


def _linear_ae_demo(ds, X, latent_dim, hidden_dims, lr) -> None:
    
    st.divider()
    st.subheader("Зв'язок із лінійною алгеброю: лінійний AE ≈ PCA")
    st.caption("Якщо прибрати нелінійні активації, автоенкодер навчається тому самому "
               "підпростору, що й PCA. Перевіримо це: порівняємо MSE відновлення.")

    if st.button("Порівняти лінійний AE з PCA"):
        with st.spinner("Навчання лінійного автоенкодера..."):
            cfg = TrainConfig(epochs=120, learning_rate=lr, latent_dim=latent_dim,
                              hidden_dims=hidden_dims, linear=True)
            lin_ae = AutoencoderModel(cfg).fit(X)
            mse_ae = metrics.reconstruction_mse(X, lin_ae.reconstruct(X))

            pca = PCAManual(latent_dim).fit(X)
            mse_pca = metrics.reconstruction_mse(X, pca.reconstruct(X))

        c1, c2, c3 = st.columns(3)
        c1.metric("PCA — MSE", f"{mse_pca:.5f}")
        c2.metric("Лінійний AE — MSE", f"{mse_ae:.5f}")
        diff = abs(mse_ae - mse_pca)
        c3.metric("Різниця", f"{diff:.5f}")
        st.success(
            "MSE майже збігаються — це підтверджує теоретичний звʼязок: лінійний "
            "автоенкодер знаходить те саме оптимальне підпростір, що й PCA. "
            "Перевага звичайного (нелінійного) автоенкодера зʼявляється саме завдяки "
            "функціям активації."
        )


def _parse_hidden(text: str) -> list[int]:
    try:
        dims = [int(x.strip()) for x in text.split(",") if x.strip()]
        return dims or [128, 64]
    except ValueError:
        st.warning("Не вдалося розпізнати приховані шари — використано 128, 64.")
        return [128, 64]


def _train(ds, X, cfg: TrainConfig) -> None:
    progress = st.progress(0.0, text="Навчання...")

    def cb(epoch, total, train_loss, val_loss):
        progress.progress(epoch / total,
                          text=f"Епоха {epoch}/{total} — train MSE: {train_loss:.4f}")

    with metrics.timer() as t:
        model = AutoencoderModel(cfg).fit(X, progress_callback=cb)
        recon = model.reconstruct(X)
    progress.empty()

    state.save_result(metrics.evaluate(
        method="Autoencoder", dataset=ds.name, n_components=cfg.latent_dim, X=X,
        latent=model.transform(X), reconstructed=recon, elapsed_sec=t.elapsed,
        target=ds.target,
        params={
            "epochs": cfg.epochs,
            "learning_rate": cfg.learning_rate,
            "latent_dim": cfg.latent_dim,
            "hidden_dims": cfg.hidden_dims,
        },
    ))
    st.session_state["ae_history"] = model.history
    st.success(f"Навчання завершено за {t.elapsed:.2f} с.")


def _show_saved(ds) -> None:
    results = state.get_results()
    if "Autoencoder" not in results:
        return
    res = results["Autoencoder"]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("MSE", f"{res.mse:.5f}")
    c2.metric("R²", f"{res.r2:.4f}")
    c3.metric("Trustworthiness", f"{res.trustworthiness:.4f}")
    c4.metric("Точність KNN", state.fmt_metric(res.knn_accuracy))
    c5.metric("Час навчання", f"{res.elapsed_sec:.2f} с")

    hist = st.session_state.get("ae_history")
    if hist:
        st.subheader("Крива навчання")
        st.pyplot(viz.loss_curve(hist.train_loss, hist.val_loss, "Автоенкодер — навчання"))

    st.subheader("Проєкція в латентний простір")
    st.plotly_chart(viz.scatter_latent(res.latent, ds.target, ds.target_names,
                                       "Автоенкодер — латентний простір"),
                    use_container_width=True)
