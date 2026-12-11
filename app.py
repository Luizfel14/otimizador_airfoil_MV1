import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from motor_mdo import load_selig_from_lines, run_optimization

st.set_page_config(page_title="Otimizador MDO Aerodesign", layout="wide")
st.title("Otimizador Paramétrico de Aerofólios (Bézier + XFOIL Multi-Re)")
st.markdown("Carregue um perfil baseline (`.dat`), defina os Reynolds, as restrições e o objetivo. "
            "Os ganhos são medidos **em relação ao baseline** (perfil original exato no Hicks-Henne), nos mesmos Re, NCrit e Mach.")

with st.sidebar:
    st.header("1. Perfil e Parametrização")
    uploaded_file = st.file_uploader("Upload do arquivo .dat (Selig)", type=["dat", "txt"])
    metodo_txt = st.radio("Parametrização", ["Bézier", "Hicks-Henne sobre o perfil original"],
                          help="Hicks-Henne: baseline = perfil original exato + lombadas suaves. "
                               "Bézier: baseline = ajuste Bézier do perfil.")
    metodo = "hicks-henne" if metodo_txt.startswith("Hicks") else "bezier"
    if metodo == "hicks-henne":
        n_lombadas = st.slider("Lombadas por lado", 4, 10, 6, 1, help="Variáveis = 2 × lombadas")
        amp_max = st.slider("Amplitude máx. de cada lombada (% corda)", 0.2, 3.0, 1.0, 0.1) / 100.0
        bezier_degree, delta = 10, 0.065
    else:
        bezier_degree = st.select_slider("Grau da Curva de Bézier", options=[8, 10, 12], value=10,
                                         help="Grau 8 = 14 variáveis | Grau 10 = 18 | Grau 12 = 22")
        delta = st.slider("Deslocamento máx. dos pontos de controle (fração da corda)", 0.02, 0.10, 0.065, 0.005)
        n_lombadas, amp_max = 6, 0.01

    st.header("2. Reynolds e condições do XFOIL")
    re_txt = st.text_input("Lista de Reynolds (separados por vírgula)", "200000, 300000, 400000",
                           help="Use poucos Re, e os que importam: decolagem e cruzeiro.")
    re_list = [int(float(r)) for r in re_txt.replace(";", ",").split(",") if r.strip()]
    ncrit = st.number_input("NCrit (use o MESMO no XFLR5)", value=9.0, step=1.0)
    mach = st.number_input("Mach (use o MESMO no XFLR5)", value=0.0, step=0.01, format="%.2f")

    st.header("3. Restrições Geométricas e Estabilidade")
    min_max_tc = st.slider("Espessura Máx. Mínima (% corda)", 8.0, 18.0, 11.0, 0.5) / 100.0
    max_max_tc = st.slider("Espessura Máx. Limite (% corda)", 10.0, 22.0, 15.5, 0.5) / 100.0
    spar_x = st.slider("Posição da Longarina (% corda)", 15, 45, 30, 5) / 100.0
    min_spar_tc = st.slider("Espessura Mín. na Longarina (% corda)", 6.0, 16.0, 10.0, 0.5) / 100.0
    min_te_tc = st.number_input("Espessura Mín. Bordo de Fuga em 95%c", value=0.002, step=0.001, format="%.3f")
    min_cm = st.number_input("Limite de Momento Picador (Cm mín. até o estol)", value=-0.32, step=0.01)

    st.header("4. Objetivo")
    peso_cl = st.slider("Peso do ganho de CLmax", 0.0, 1.0, 0.85, 0.05)
    peso_ld = round(1.0 - peso_cl, 2)
    st.caption(f"Peso do ganho de L/D no cruzeiro: **{peso_ld:.2f}**")
    cl_c = st.slider("Faixa de Cl de cruzeiro (para o L/D)", 0.4, 2.0, (1.0, 1.6), 0.1)
    tol_ld = st.slider("Perda de L/D tolerada sem penalidade (%)", 0.0, 10.0, 3.0, 0.5) / 100.0
    peso_estol = st.slider("Penalidade de estol mais brusco que o baseline", 0.0, 1.0, 0.2, 0.05)

    st.header("5. Busca")
    max_fev = st.slider("Máximo de avaliações", 200, 3000, 1200, 100)
    pop_size = st.slider("População do Differential Evolution", 10, 40, 20, 2)
    n_threads = st.slider("XFOILs em paralelo", 1, 8, 4, 1)
    seed = st.number_input("Semente aleatória (reprodutibilidade)", value=42, step=1)
    st.caption(f"Cada avaliação roda {len(re_list)} XFOIL(s). Total ≈ {max_fev * len(re_list)} rodadas.")


def tabela(res):
    linhas = []
    for re, b, o in zip(res["re_list"], res["ref"], res["opt"]):
        mb = b[1]
        mo = o[1] if o is not None else None
        def f(k, m):
            return np.nan if m is None else m[k]
        linhas.append({
            "Re": f"{re:,}".replace(",", "."),
            "CLmax base": mb["clmax"], "CLmax otim": f("clmax", mo),
            "ΔCLmax %": 100 * (f("clmax", mo) / mb["clmax"] - 1),
            "α estol base": mb["alfa_estol"], "α estol otim": f("alfa_estol", mo),
            "L/D cruz base": mb["ld_cruz"], "L/D cruz otim": f("ld_cruz", mo),
            "Cm mín base": mb["cm_min"], "Cm mín otim": f("cm_min", mo),
        })
    return pd.DataFrame(linhas)


def dat_txt(nome, coords):
    return nome + "\n" + "\n".join(f"  {x:.6f}  {y:.6f}" for x, y in coords) + "\n"


if uploaded_file is None:
    st.info("Faça o upload de um arquivo .dat na barra lateral (ex: S1223.dat) para começar.")
    st.stop()

lines = uploaded_file.getvalue().decode("utf-8", errors="ignore").splitlines()
upper_orig, lower_orig = load_selig_from_lines(lines)

if st.button("Iniciar Otimização Multi-Reynolds", type="primary"):
    mdo_specs = {"min_max_tc": min_max_tc, "max_max_tc": max_max_tc, "spar_x": spar_x,
                 "min_spar_tc": min_spar_tc, "min_te_tc": min_te_tc, "min_cm": min_cm}
    weights = {"cl_max": peso_cl, "ld_max": peso_ld, "estol": peso_estol}
    barra = st.progress(0.0)
    status = st.empty()

    def update_ui(curr, total, best):
        barra.progress(min(curr / total, 1.0))
        status.text(f"Avaliação {curr}/{total} | melhor score: {best:+.4f}  (0 = baseline)")

    try:
        with st.spinner("Rodando XFOIL..."):
            res = run_optimization(upper_orig, lower_orig, re_list, mdo_specs, weights,
                                   metodo=metodo, n_lombadas=n_lombadas, amp_max=amp_max,
                                   bezier_degree=bezier_degree, max_fev=max_fev, pop_size=pop_size,
                                   delta=delta, ncrit=ncrit, mach=mach, cl_cruz=cl_c, tol_ld=tol_ld,
                                   n_threads=n_threads, seed=int(seed), progress_callback=update_ui)
    except RuntimeError as e:
        st.error(str(e))
        st.stop()
    st.session_state["res"] = res

res = st.session_state.get("res")
if res is None:
    st.stop()

barra_ok = res["best_score"]
st.success(f"Concluído em {res['n_avaliacoes']} avaliações. Score confirmado: 0 (baseline) → {barra_ok:+.4f} "
           f"(na busca: {res.get('score_busca', barra_ok):+.4f}). "
           f"Parametrização: {res.get('metodo', 'Bézier')}. "
           f"Desvio do baseline ao original: máx {res['erro_ajuste']['max']*100:.3f}% c, "
           f"RMS {res['erro_ajuste']['rms']*100:.3f}% c.")

st.subheader("Resumo por Reynolds")
st.dataframe(tabela(res).round(3), use_container_width=True)

c1, c2 = st.columns([2, 1])
with c1:
    cp_u, cp_l = res["control_points"]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(*res["base_coords"].T, "k--", lw=1.5, label="Baseline")
    ax.plot(*res["opt_coords"].T, "b-", lw=2.2, label="Otimizado")
    ax.scatter(*cp_u.T, color="red", s=22, zorder=5, label="Pontos de controle / picos das lombadas")
    ax.scatter(*cp_l.T, color="red", s=22, zorder=5)
    ax.axvline(spar_x, color="orange", ls=":", label=f"Longarina ({spar_x*100:.0f}%c)")
    ax.set_xlabel("x / c"); ax.set_ylabel("y / c"); ax.axis("equal")
    ax.grid(True, ls=":", alpha=0.6); ax.legend()
    st.pyplot(fig)
with c2:
    st.subheader("Exportar")
    st.download_button("Baixar perfil OTIMIZADO (.dat)", dat_txt("MDO-OPTIMIZED", res["opt_coords"]),
                       file_name="perfil_MDO_otimizado.dat", mime="text/plain")
    st.download_button("Baixar BASELINE (.dat)", dat_txt("MDO-BASE", res["base_coords"]),
                       file_name="perfil_MDO_baseline.dat", mime="text/plain")
    st.caption("Compare os dois no XFLR5 com o mesmo NCrit e Mach usados aqui.")

st.subheader("Polares por Reynolds")
for re, b, o in zip(res["re_list"], res["ref"], res["opt"]):
    if o is None:
        st.warning(f"Re {re:,}: o XFOIL não convergiu para o otimizado.")
        continue
    pb, po = b[0], o[0]
    st.markdown(f"**Re = {re:,}**".replace(",", "."))
    cols = st.columns(3)
    for col, (titulo, xb, yb, xo, yo, xl, yl) in zip(cols, [
        ("Cl x α", pb[:, 0], pb[:, 1], po[:, 0], po[:, 1], "α (°)", "Cl"),
        ("Cl x Cd", pb[:, 2], pb[:, 1], po[:, 2], po[:, 1], "Cd", "Cl"),
        ("Cm x α", pb[:, 0], pb[:, 3], po[:, 0], po[:, 3], "α (°)", "Cm"),
    ]):
        with col:
            fig, ax = plt.subplots(figsize=(5, 3.5))
            ax.plot(xb, yb, "k--", marker=".", label="Baseline")
            ax.plot(xo, yo, "b-", marker=".", lw=2, label="Otimizado")
            ax.set_title(titulo); ax.set_xlabel(xl); ax.set_ylabel(yl)
            ax.grid(True, ls=":", alpha=0.6); ax.legend()
            st.pyplot(fig)
            plt.close(fig)
