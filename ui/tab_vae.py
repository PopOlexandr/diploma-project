"""Вкладка «VAE»: варіаційний автоенкодер."""
from __future__ import annotations

import streamlit as st

from core import metrics
from core import visualization as viz
from core.vae import VAEConfig, VAEModel
from . import state


def render() -> None:
    st.header("4. Варіаційний автоенкодер (VAE)")
    pre = state.require_preprocess()
    if pre is None:
        return

    ds = state.get_dataset()
    X = pre.X

    st.caption("VAE кодує вхід у розподіл, а не в точку. Параметр β керує балансом "
               "між точністю відновлення та структурованістю латентного простору.")

    with st.expander("Теорія методу"):
        st.markdown(
            "**Варіаційний автоенкодер (VAE)** — імовірнісне розширення "
            "автоенкодера. Енкодер кодує вхід не в одну точку, а в розподіл: "
            "повертає середнє $\\mu$ та логарифм дисперсії $\\log\\sigma^2$. "
            "Латентний вектор отримують за *трюком репараметризації* "
            "$z = \\mu + \\sigma \\cdot \\varepsilon$, де $\\varepsilon \\sim N(0, 1)$ — "
            "це робить семплювання диференційовним і дозволяє навчати мережу.\n\n"
            "Функція втрат складається з двох доданків: "
            "$L = L_{\\text{рек}} + \\beta \\cdot L_{KL}$, де $L_{\\text{рек}}$ — "
            "похибка відновлення, а $L_{KL}$ — розбіжність Кульбака–Лейблера, що "
            "наближає латентний розподіл до стандартного нормального $N(0, 1)$.\n\n"
            "Параметр **β** керує балансом: більше β — більш структурований і "
            "неперервний латентний простір, але гірша точність відновлення."
        )

    c1, c2, c3 = st.columns(3)
    latent_dim = c1.slider("Розмір латентного простору", 1, min(10, X.shape[1]), 2,
                           key="vae_latent",
                           help="Розмірність латентного розподілу.")
    epochs = c2.slider("Кількість епох", 5, 300, 50, step=5, key="vae_epochs",
                       help="Скільки разів мережа пройде по всіх даних.")
    lr = c3.select_slider("Швидкість навчання", options=[1e-4, 5e-4, 1e-3, 5e-3, 1e-2],
                          value=1e-3, format_func=lambda v: f"{v:g}", key="vae_lr",
                          help="Крок оптимізації.")

    c4, c5 = st.columns(2)
    beta = c4.slider("β (вага KL-доданка)", 0.0, 5.0, 1.0, step=0.1, key="vae_beta",
                     help="Більше β — більш структурований латент, але гірша точність "
                          "відновлення.")
    hidden = c5.text_input("Приховані шари (через кому)", value="128, 64", key="vae_hidden")

    if st.button("Навчити VAE", type="primary"):
        hidden_dims = _parse_hidden(hidden)
        cfg = VAEConfig(epochs=epochs, learning_rate=lr, latent_dim=latent_dim,
                        hidden_dims=hidden_dims, beta=beta)
        _train(ds, X, cfg)

    _show_saved(ds)
    _generation_section(ds)


def _generation_section(ds) -> None:
    """Генерація нових зразків із латентного простору (унікальна можливість VAE)."""
    model = st.session_state.get("vae_model")
    if model is None:
        return

    st.divider()
    st.subheader("Генерація нових зразків")
    st.caption("VAE може створювати нові обʼєкти, семплюючи точки з латентного "
               "простору N(0, 1) і пропускаючи їх через декодер. Звичайний "
               "автоенкодер так не вміє.")

    n = st.slider("Скільки зразків згенерувати", 5, 15, 10, key="vae_gen_n")
    if st.button("Згенерувати"):
        generated = model.generate(n=n)
        if ds.is_image and ds.image_shape is not None:
            st.pyplot(viz.image_grid(generated, ds.image_shape,
                                     "Згенеровані зразки", n=n))
        else:
            import pandas as pd
            cols = state.get_preprocess().feature_names
            st.dataframe(pd.DataFrame(generated, columns=cols), use_container_width=True)
            st.caption("Згенеровані значення ознак (у нормалізованому масштабі).")


def _parse_hidden(text: str) -> list[int]:
    try:
        dims = [int(x.strip()) for x in text.split(",") if x.strip()]
        return dims or [128, 64]
    except ValueError:
        st.warning("Не вдалося розпізнати приховані шари — використано 128, 64.")
        return [128, 64]


def _train(ds, X, cfg: VAEConfig) -> None:
    progress = st.progress(0.0, text="Навчання...")

    def cb(epoch, total, train_loss, val_loss):
        progress.progress(epoch / total,
                          text=f"Епоха {epoch}/{total} — loss: {train_loss:.4f}")

    with metrics.timer() as t:
        model = VAEModel(cfg).fit(X, progress_callback=cb)
        recon = model.reconstruct(X)
    progress.empty()

    state.save_result(metrics.evaluate(
        method="VAE", dataset=ds.name, n_components=cfg.latent_dim, X=X,
        latent=model.transform(X), reconstructed=recon, elapsed_sec=t.elapsed,
        target=ds.target,
        params={
            "epochs": cfg.epochs,
            "learning_rate": cfg.learning_rate,
            "latent_dim": cfg.latent_dim,
            "hidden_dims": cfg.hidden_dims,
            "beta": cfg.beta,
        },
    ))
    st.session_state["vae_history"] = model.history
    st.session_state["vae_model"] = model
    st.success(f"Навчання завершено за {t.elapsed:.2f} с.")


def _show_saved(ds) -> None:
    results = state.get_results()
    if "VAE" not in results:
        return
    res = results["VAE"]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("MSE", f"{res.mse:.5f}")
    c2.metric("R²", f"{res.r2:.4f}")
    c3.metric("Trustworthiness", f"{res.trustworthiness:.4f}")
    c4.metric("Точність KNN", state.fmt_metric(res.knn_accuracy))
    c5.metric("Час навчання", f"{res.elapsed_sec:.2f} с")

    hist = st.session_state.get("vae_history")
    if hist:
        st.subheader("Криві навчання")
        st.pyplot(viz.loss_curve(hist.train_loss, hist.val_loss, "VAE — загальна втрата"))
        if hist.kl_loss and hist.recon_loss:
            st.pyplot(viz.loss_curve(hist.recon_loss, hist.kl_loss,
                                     "VAE — реконструкція (train) vs KL (val-лінія)"))

    st.subheader("Проєкція в латентний простір")
    st.plotly_chart(viz.scatter_latent(res.latent, ds.target, ds.target_names,
                                       "VAE — латентний простір"),
                    use_container_width=True)
