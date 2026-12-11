"""
motor_mdo.py  (versão 2)
Otimização de aerofólios por curvas de Bézier + XFOIL, multi-Reynolds.

Mudanças em relação à versão 1:
  1. NCrit e Mach são parâmetros (padrão NCrit 9, igual ao XFLR5) e valem para
     o otimizador e para as polares de comparação.
  2. Varredura de alfa fina perto do estol (0,5°) para medir CLmax de verdade;
     o CLmax é refinado por uma parábola nos 3 pontos em volta do pico.
  3. Função objetivo nova, em ganho RELATIVO ao baseline Bézier em cada Re:
        score = peso_cl * ganho de CLmax + peso_ld * ganho de L/D no cruzeiro
     O bônus por "estolar mais tarde" foi removido. Cm, perda de L/D e estol
     brusco entram como penalidades com limites explícitos.
  4. Se o XFOIL falhar em algum Re, ou não chegar a passar do pico de Cl, o
     candidato é punido (antes ele era avaliado só nos Re que convergiram, o
     que podia premiar perfis ruins).
  5. Semente aleatória, população maior e avaliações em paralelo (threads,
     cada XFOIL roda em sua própria pasta temporária).
  6. Erro do ajuste Bézier ao perfil original é medido e devolvido.
"""
import os
import shutil
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from math import comb

import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import differential_evolution, least_squares, minimize

# Usa o ~/bin/xfoil-nofpe (criado pelo xfoil_sem_fpe.sh) se existir; senão, "xfoil".
_NOFPE = os.path.expanduser("~/bin/xfoil-nofpe")
XFOIL_EXE = _NOFPE if os.path.exists(_NOFPE) else "xfoil"
NCRIT_PADRAO = 9.0
MACH_PADRAO = 0.0             # 0.0 para bater com o padrão do XFLR5
# (início, fim, passo): grosso na parte linear, fino perto do estol
ALFA_PADRAO = ((0.0, 8.0, 1.0), (8.5, 21.0, 0.5))
# Nº de painéis via PPAR. None = usa o padrão do XFOIL (160), sem passar pelo
# menu PPAR (o xfoil do Ubuntu pode travar nele).
N_PAINEIS = None
FALHA = 10.0                  # valor devolvido ao otimizador para candidato inválido


# ----------------------------------------------------------------------------
# Geometria
# ----------------------------------------------------------------------------
def bezier_curve(control_points, n_points=120):
    n = len(control_points) - 1
    beta = np.linspace(0, np.pi, n_points)
    t = 0.5 * (1 - np.cos(beta))
    curve = np.zeros((n_points, 2))
    for i in range(n + 1):
        bernstein = comb(n, i) * (t ** i) * ((1 - t) ** (n - i))
        curve += np.outer(bernstein, control_points[i])
    return curve


def load_selig_from_lines(lines):
    coords = []
    for line in lines[1:]:
        parts = line.strip().split()
        if len(parts) >= 2:
            try:
                coords.append([float(parts[0]), float(parts[1])])
            except ValueError:
                continue
    coords = np.array(coords)
    le_idx = np.argmin(coords[:, 0])
    upper = coords[:le_idx + 1][::-1]
    lower = coords[le_idx:]
    upper[:, 0] = np.clip(upper[:, 0], 0.0, 1.0)
    lower[:, 0] = np.clip(lower[:, 0], 0.0, 1.0)
    return upper, lower


def _interp_lado(pts):
    # remove x repetidos (interp1d exige x estritamente crescente)
    x, idx = np.unique(pts[:, 0], return_index=True)
    return interp1d(x, pts[idx, 1], kind="cubic", fill_value="extrapolate")


def fit_initial_bezier(upper_orig, lower_orig, degree=8):
    beta_cp = np.linspace(0, np.pi, degree)
    x_fixed_interior = 0.5 * (1 - np.cos(beta_cp[1:-1]))
    x_cp = np.concatenate(([0.0, 0.0], x_fixed_interior, [1.0]))

    def fit_side(target_pts, is_upper):
        y_te = target_pts[-1, 1]
        interp = _interp_lado(target_pts)
        y1_init = 0.08 if is_upper else -0.04
        y_init = np.concatenate(([y1_init], interp(x_fixed_interior)))

        def res_fn(y_p):
            cp = np.column_stack((x_cp, np.concatenate(([0.0], y_p, [y_te]))))
            c = bezier_curve(cp, 130)
            w = np.where(c[:, 0] < 0.05, 2.5, 1.0)
            return (c[:, 1] - interp(c[:, 0])) * w

        res = least_squares(res_fn, y_init, max_nfev=2000)
        return res.x, y_te

    yu, yu_te = fit_side(upper_orig, True)
    yl, yl_te = fit_side(lower_orig, False)
    return x_cp, yu, yu_te, yl, yl_te


def erro_ajuste(upper_orig, lower_orig, x_cp, yu, yu_te, yl, yl_te):
    """Desvio máximo e RMS (em fração da corda) entre o Bézier e o original."""
    erros = []
    for pts, y, y_te in ((upper_orig, yu, yu_te), (lower_orig, yl, yl_te)):
        c = _curva(x_cp, y, y_te, 400)
        dentro = (pts[:, 0] > 0.002) & (pts[:, 0] < 0.998)
        y_bez = np.interp(pts[dentro, 0], c[:, 0], c[:, 1])
        erros.append(pts[dentro, 1] - y_bez)
    e = np.concatenate(erros)
    return {"max": float(np.max(np.abs(e))), "rms": float(np.sqrt(np.mean(e ** 2)))}


def _curva(x_cp, y_int, y_te, n_points):
    cp = np.column_stack((x_cp, np.concatenate(([0.0], y_int, [y_te]))))
    return bezier_curve(cp, n_points)


def montar_perfil(x_cp, yu, yu_te, yl, yl_te, n_points=120):
    up = _curva(x_cp, yu, yu_te, n_points)
    lo = _curva(x_cp, yl, yl_te, n_points)
    return up, lo, np.vstack((up[::-1], lo[1:]))


def check_mdo_geometry(upper_curve, lower_curve, mdo_specs):
    x_grid = np.linspace(0.01, 0.99, 200)
    yu = np.interp(x_grid, upper_curve[:, 0], upper_curve[:, 1])
    yl = np.interp(x_grid, lower_curve[:, 0], lower_curve[:, 1])
    thickness = yu - yl

    if np.min(thickness) <= 0.0003:
        return False, 1e4

    max_tc = np.max(thickness)
    spar_tc = np.interp(mdo_specs["spar_x"], x_grid, thickness)
    te_tc = np.interp(0.95, x_grid, thickness)

    penalty = 0.0
    if spar_tc < mdo_specs["min_spar_tc"]:
        penalty += 500.0 * (mdo_specs["min_spar_tc"] - spar_tc) ** 2
    if max_tc < mdo_specs["min_max_tc"]:
        penalty += 500.0 * (mdo_specs["min_max_tc"] - max_tc) ** 2
    if max_tc > mdo_specs["max_max_tc"]:
        penalty += 500.0 * (max_tc - mdo_specs["max_max_tc"]) ** 2
    if te_tc < mdo_specs["min_te_tc"]:
        penalty += 500.0 * (mdo_specs["min_te_tc"] - te_tc) ** 2

    return (penalty == 0.0), penalty


def salvar_dat(coords, caminho, nome):
    with open(caminho, "w") as f:
        f.write(nome + "\n")
        for x, y in coords:
            f.write(f"  {x:.6f}  {y:.6f}\n")


# ----------------------------------------------------------------------------
# XFOIL
# ----------------------------------------------------------------------------
def comandos_xfoil(reynolds, alfas=ALFA_PADRAO, ncrit=NCRIT_PADRAO, mach=MACH_PADRAO,
                   n_paineis=None):
    """Roteiro de comandos enviado ao XFOIL (lê c.dat, grava c.pol)."""
    n_paineis = N_PAINEIS if n_paineis is None else n_paineis
    aseq = "\n".join(f"ASEQ {a0} {a1} {da}" for a0, a1, da in alfas)
    return ("PLOP\nG F\n\n"
            "LOAD c.dat\n"
            + (f"PPAR\nN {n_paineis}\n\n\n" if n_paineis else "")
            + "PANE\n"
            "OPER\n"
            f"VISC {reynolds:.0f}\n"
            f"M {mach}\n"
            f"VPAR\nN {ncrit}\n\n"
            "ITER 200\n"
            "PACC\nc.pol\n\n"
            f"{aseq}\n"
            "PACC\n\nQUIT\n")


def run_xfoil_polar(coords, reynolds, alfas=ALFA_PADRAO, ncrit=NCRIT_PADRAO,
                    mach=MACH_PADRAO, timeout=60):
    """Roda o XFOIL numa pasta temporária própria (nomes curtos, seguro em
    paralelo). Devolve array [alfa, Cl, Cd, Cm] ordenado por alfa, ou None."""
    pasta = tempfile.mkdtemp(prefix="xf_")
    try:
        salvar_dat(coords, os.path.join(pasta, "c.dat"), "CAND")
        cmd = comandos_xfoil(reynolds, alfas, ncrit, mach)
        try:
            subprocess.run([XFOIL_EXE], input=cmd.encode("ascii"), cwd=pasta,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=timeout)
        except subprocess.TimeoutExpired:
            pass  # aproveita o que já foi gravado na polar
        except OSError:
            return None

        pol = os.path.join(pasta, "c.pol")
        if not os.path.exists(pol):
            return None
        data = []
        with open(pol) as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 5:
                    try:
                        a, cl, cd, _, cm = map(float, parts[:5])
                    except ValueError:
                        continue
                    if cd > 0 and np.isfinite(cl):
                        data.append([a, cl, cd, cm])
    finally:
        shutil.rmtree(pasta, ignore_errors=True)

    if len(data) < 6:
        return None
    data = np.array(data)
    _, idx = np.unique(data[:, 0], return_index=True)
    return data[idx]


# ----------------------------------------------------------------------------
# Métricas de uma polar
# ----------------------------------------------------------------------------
def analisar_polar(polar, cl_cruz=(1.0, 1.6)):
    a, cl, cd, cm = polar.T
    i = int(np.argmax(cl))
    clmax, a_estol = cl[i], a[i]

    # refina o pico com uma parábola nos 3 pontos vizinhos
    if 0 < i < len(cl) - 1:
        c2, c1, c0 = np.polyfit(a[i - 1:i + 2], cl[i - 1:i + 2], 2)
        if c2 < 0:
            a_v = -c1 / (2 * c2)
            if a[i - 1] <= a_v <= a[i + 1]:
                a_estol, clmax = a_v, c0 + c1 * a_v + c2 * a_v ** 2

    # estol "capturado": existe ponto depois do pico com Cl menor
    capturado = bool(np.any((a > a[i]) & (cl < cl[i] - 0.01)))

    # queda de Cl nos 2° depois do estol (estol brusco)
    pos = (a > a[i]) & (a <= a[i] + 2.0)
    queda = float(max(0.0, cl[i] - np.min(cl[pos]))) if np.any(pos) else 0.0

    # L/D médio na faixa de Cl de cruzeiro (ramo antes do estol)
    ramo_cl, ramo_ld = cl[:i + 1], (cl / cd)[:i + 1]
    ordem = np.argsort(ramo_cl)
    alvo = np.linspace(cl_cruz[0], cl_cruz[1], 7)
    dentro = (alvo >= ramo_cl.min()) & (alvo <= ramo_cl.max())
    ld_cruz = float(np.mean(np.interp(alvo[dentro], ramo_cl[ordem], ramo_ld[ordem]))) if np.any(dentro) else np.nan

    cm_min = float(np.min(cm[:i + 1]))  # Cm só até o estol
    return {"clmax": float(clmax), "alfa_estol": float(a_estol), "capturado": capturado,
            "queda_estol": queda, "ld_cruz": ld_cruz, "ld_max": float(np.max(cl / cd)),
            "cm_min": cm_min}


def avaliar_perfil(coords, re_list, xf_kw, cl_cruz):
    """Polar e métricas em cada Re. Devolve lista (None onde o XFOIL falhou)."""
    out = []
    for re in re_list:
        p = run_xfoil_polar(coords, re, **xf_kw)
        out.append(None if p is None else (p, analisar_polar(p, cl_cruz)))
    return out


# ----------------------------------------------------------------------------
# Otimização
# ----------------------------------------------------------------------------
def run_optimization(upper_orig, lower_orig, re_list, mdo_specs, weights,
                     bezier_degree=8, max_fev=1200, pop_size=20, delta=0.065,
                     ncrit=NCRIT_PADRAO, mach=MACH_PADRAO, cl_cruz=(1.0, 1.6),
                     tol_ld=0.03, n_threads=4, seed=42, progress_callback=None):
    """
    weights: {"cl_max": peso do ganho de CLmax, "ld_max": peso do ganho de L/D,
              "estol": peso da penalidade de estol brusco (opcional, padrão 0.2)}
    tol_ld:  perda de L/D de cruzeiro tolerada sem penalidade (0.03 = 3 %).
    """
    xf_kw = {"ncrit": ncrit, "mach": mach}
    x_cp, yu0, yu_te, yl0, yl_te = fit_initial_bezier(upper_orig, lower_orig, bezier_degree)
    ajuste = erro_ajuste(upper_orig, lower_orig, x_cp, yu0, yu_te, yl0, yl_te)
    n_side = len(yu0)
    x0 = np.concatenate((yu0, yl0))
    bounds = [(v - delta, v + delta) for v in x0]
    w_estol = weights.get("estol", 0.2)

    # --- referência: baseline Bézier em cada Re ---
    _, _, base_coords = montar_perfil(x_cp, yu0, yu_te, yl0, yl_te)
    ref = avaliar_perfil(base_coords, re_list, xf_kw, cl_cruz)
    falhou = [re for re, r in zip(re_list, ref) if r is None or not r[1]["capturado"]]
    if falhou:
        raise RuntimeError(f"O baseline não convergiu até o estol em Re = {falhou}. "
                           "Reveja a faixa de alfa, o NCrit ou a lista de Re.")
    ref_m = [r[1] for r in ref]

    lock = threading.Lock()
    estado = {"n": 0, "best": 0.0, "best_x": x0.copy(), "hist": [(0, 0.0)]}

    def score_de(metricas):
        g_cl, g_ld, pen = [], [], 0.0
        for m, r in zip(metricas, ref_m):
            g_cl.append(m["clmax"] / r["clmax"] - 1.0)
            ld_rel = m["ld_cruz"] / r["ld_cruz"] - 1.0 if np.isfinite(m["ld_cruz"]) else -1.0
            g_ld.append(ld_rel)
            if ld_rel < -tol_ld:                       # perda de L/D além da tolerância
                pen += 5.0 * (-tol_ld - ld_rel)
            if m["cm_min"] < mdo_specs["min_cm"]:     # momento picador além do limite
                pen += 10.0 * (mdo_specs["min_cm"] - m["cm_min"])
            pen += w_estol * max(0.0, m["queda_estol"] - r["queda_estol"]) / r["clmax"]
        return (weights["cl_max"] * np.mean(g_cl) + weights["ld_max"] * np.mean(g_ld) - pen)

    def objective(v):
        with lock:
            estado["n"] += 1
            n = estado["n"]
        up, lo, coords = montar_perfil(x_cp, v[:n_side], yu_te, v[n_side:], yl_te, 105)
        ok, geo_pen = check_mdo_geometry(up, lo, mdo_specs)
        if not ok:
            return FALHA + geo_pen
        res = avaliar_perfil(coords, re_list, xf_kw, cl_cruz)
        if any(r is None or not r[1]["capturado"] for r in res):
            return FALHA  # não convergiu ou não passou do estol em algum Re
        s = score_de([r[1] for r in res])
        with lock:
            if s > estado["best"]:
                estado["best"], estado["best_x"] = s, v.copy()
                estado["hist"].append((n, s))
        return -s

    def progresso(*_a, **_k):
        if progress_callback:
            progress_callback(estado["n"], max_fev, estado["best"])

    rng = np.random.default_rng(seed)
    init = np.clip(x0 + rng.uniform(-0.02, 0.02, (pop_size, len(x0))),
                   [b[0] for b in bounds], [b[1] for b in bounds])
    init[0] = x0
    max_gen = max(5, int(0.75 * max_fev) // pop_size - 1)

    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        differential_evolution(objective, bounds, init=init, maxiter=max_gen, tol=1e-4,
                               polish=False, seed=seed, updating="deferred",
                               workers=pool.map, callback=progresso)

    restante = max(60, max_fev - estado["n"])
    minimize(objective, estado["best_x"], method="Powell", bounds=bounds,
             callback=progresso,
             options={"maxiter": 30, "maxfev": restante, "ftol": 1e-4})
    progresso()

    bx = estado["best_x"]
    _, _, opt_coords = montar_perfil(x_cp, bx[:n_side], yu_te, bx[n_side:], yl_te)
    opt = avaliar_perfil(opt_coords, re_list, xf_kw, cl_cruz)

    cp_u = np.column_stack((x_cp, np.concatenate(([0.0], bx[:n_side], [yu_te]))))
    cp_l = np.column_stack((x_cp, np.concatenate(([0.0], bx[n_side:], [yl_te]))))
    return {
        "base_coords": base_coords, "opt_coords": opt_coords,
        "base_score": 0.0, "best_score": estado["best"], "history": estado["hist"],
        "control_points": (cp_u, cp_l), "erro_ajuste": ajuste,
        "re_list": list(re_list), "ref": ref, "opt": opt, "n_avaliacoes": estado["n"],
    }
