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
# Uma polar normal leva ~1-2 s. Candidatos que não convergem podem travar o XFOIL
# por muito tempo; acima deste limite (s) a polar é cortada.
TIMEOUT_XFOIL = 15
N_PONTOS = 120        # pontos por lado do perfil: o MESMO na busca e na avaliação final
TOP_K = 8             # nº de melhores candidatos reavaliados no fim
ARQ_PARCIAL = "melhor_parcial.dat"   # gravado na pasta onde o app roda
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


def _dist_curva(curva, pts):
    """Vetores (dx, dy) de cada ponto alvo ao ponto mais próximo da curva densa."""
    d2 = ((pts[:, None, :] - curva[None, :, :]) ** 2).sum(axis=2)
    k = np.argmin(d2, axis=1)
    return pts - curva[k]


def _x_de_pesos(w, n):
    """x dos pontos de controle P2..P(n-1), crescentes entre 0 e 1, a partir de
    pesos livres w (n-2 valores). P0 e P1 ficam em x = 0 e Pn em x = 1."""
    g = np.exp(np.concatenate((w, [0.0])))      # n-1 intervalos entre P1 e Pn
    return np.cumsum(g / g.sum())[:-1]


def _ajustar_lado(target, grau, x_livre=True, n_denso=1500):
    """Ajusta um lado (BA -> BF) do perfil por Bézier de grau `grau`.
    P0 = (0,0) e P1 = (0,y1) dão tangente vertical no BA; Pn = (1, y_te).
    1ª etapa: só y, com x em espaçamento cosseno (como na versão antiga).
    2ª etapa (x_livre): x e y livres, minimizando a DISTÂNCIA perpendicular
    aos pontos do arquivo, com peso maior perto do BA."""
    n = grau
    y_te = target[-1, 1]
    interp = _interp_lado(target)
    x_cos = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)[1:-1]))
    y1_ini = np.sign(np.mean(target[:, 1]) + 1e-9) * 0.04
    pts = target[(target[:, 0] > 1e-6)]
    peso = np.where(pts[:, 0] < 0.05, 3.0, 1.0)[:, None]

    def curva(x_int, y_int, n_pts=n_denso):
        cp = np.column_stack((np.concatenate(([0.0, 0.0], x_int, [1.0])),
                              np.concatenate(([0.0], y_int, [y_te]))))
        return bezier_curve(cp, n_pts)

    def res_y(y_int):
        return (_dist_curva(curva(x_cos, y_int), pts) * peso).ravel()

    y_ini = np.concatenate(([y1_ini], interp(x_cos)))
    r1 = least_squares(res_y, y_ini, max_nfev=3000)
    if not x_livre:
        return np.concatenate(([0.0, 0.0], x_cos, [1.0])), r1.x, y_te

    # pesos iniciais que reproduzem o espaçamento cosseno
    gaps = np.diff(np.concatenate(([0.0], x_cos, [1.0])))
    w_ini = np.log(gaps[:-1] / gaps[-1])

    def res_xy(z):
        w, y_int = z[:n - 2], z[n - 2:]
        return (_dist_curva(curva(_x_de_pesos(w, n), y_int), pts) * peso).ravel()

    r2 = least_squares(res_xy, np.concatenate((w_ini, r1.x)), max_nfev=4000)
    x_int = _x_de_pesos(r2.x[:n - 2], n)
    return np.concatenate(([0.0, 0.0], x_int, [1.0])), r2.x[n - 2:], y_te


def fit_initial_bezier(upper_orig, lower_orig, degree=10, x_livre=True):
    """Devolve (x_cp, yu, yu_te, yl, yl_te). x_cp é uma tupla (x_cp_sup, x_cp_inf),
    porque com x livre cada lado tem seus próprios x de pontos de controle."""
    xu, yu, yu_te = _ajustar_lado(upper_orig, degree, x_livre)
    xl, yl, yl_te = _ajustar_lado(lower_orig, degree, x_livre)
    return (xu, xl), yu, yu_te, yl, yl_te


def _lados(x_cp):
    return x_cp if isinstance(x_cp, tuple) else (x_cp, x_cp)


def erro_ajuste(upper_orig, lower_orig, x_cp, yu, yu_te, yl, yl_te):
    """Desvio máximo e RMS (fração da corda), medido na perpendicular à curva."""
    xu, xl = _lados(x_cp)
    e = []
    for pts, xc, y, y_te in ((upper_orig, xu, yu, yu_te), (lower_orig, xl, yl, yl_te)):
        d = _dist_curva(_curva(xc, y, y_te, 3000), pts)
        e.append(np.hypot(d[:, 0], d[:, 1]))
    e = np.concatenate(e)
    return {"max": float(np.max(e)), "rms": float(np.sqrt(np.mean(e ** 2)))}


def _curva(x_cp, y_int, y_te, n_points):
    cp = np.column_stack((x_cp, np.concatenate(([0.0], y_int, [y_te]))))
    return bezier_curve(cp, n_points)


def montar_perfil(x_cp, yu, yu_te, yl, yl_te, n_points=120):
    xu, xl = _lados(x_cp)
    up = _curva(xu, yu, yu_te, n_points)
    lo = _curva(xl, yl, yl_te, n_points)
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
                    mach=MACH_PADRAO, timeout=TIMEOUT_XFOIL):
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
    return limpar_polar(data[idx])


def limpar_polar(p, salto=0.10, max_remover=3):
    """Remove pontos espúrios do XFOIL: valores absurdos e picos isolados
    (ponto que foge mais de `salto` em Cl da reta entre os vizinhos)."""
    ok = np.all(np.isfinite(p), axis=1) & (p[:, 1] < 3.2) & (p[:, 2] > 0.003)
    p = p[ok]
    for _ in range(max_remover):
        if len(p) < 6:
            break
        a, cl = p[:, 0], p[:, 1]
        desvio = np.zeros(len(p))
        for i in range(1, len(p) - 1):
            if a[i + 1] - a[i - 1] <= 2.5:
                esperado = cl[i - 1] + (cl[i + 1] - cl[i - 1]) * (a[i] - a[i - 1]) / (a[i + 1] - a[i - 1])
                desvio[i] = abs(cl[i] - esperado)
        j = int(np.argmax(desvio))
        if desvio[j] <= salto:
            break
        p = np.delete(p, j, axis=0)
    return p if len(p) >= 6 else None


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
# Parametrizações
# ----------------------------------------------------------------------------
def _reamostrar_lado(pts, n):
    """Reamostra um lado (BA -> BF) em n pontos com espaçamento cosseno,
    por spline cúbica no próprio x (mantém a forma original)."""
    xs = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    return np.column_stack((xs, _interp_lado(pts)(xs)))


def hicks_henne(x, h, largura=3.0):
    """Lombada de Hicks-Henne: vale 0 no BA e no BF e 1 em x = h."""
    x = np.clip(x, 1e-9, 1.0)
    return np.sin(np.pi * x ** (np.log(0.5) / np.log(h))) ** largura


def parametrizacao_bezier(upper_orig, lower_orig, grau=10, delta=0.065):
    x_cp, yu0, yu_te, yl0, yl_te = fit_initial_bezier(upper_orig, lower_orig, grau)
    n = len(yu0)

    def montar(v):
        return montar_perfil(x_cp, v[:n], yu_te, v[n:], yl_te, N_PONTOS)

    def pontos(v):
        xu, xl = _lados(x_cp)
        return (np.column_stack((xu, np.concatenate(([0.0], v[:n], [yu_te])))),
                np.column_stack((xl, np.concatenate(([0.0], v[n:], [yl_te])))))

    x0 = np.concatenate((yu0, yl0))
    return {"nome": f"Bézier grau {grau}", "x0": x0,
            "bounds": [(a - delta, a + delta) for a in x0],
            "montar": montar, "pontos": pontos,
            "ajuste": erro_ajuste(upper_orig, lower_orig, x_cp, yu0, yu_te, yl0, yl_te)}


def parametrizacao_hicks_henne(upper_orig, lower_orig, n_lombadas=6, amp_max=0.01,
                               picos=None, largura=3.0):
    """Perfil = original EXATO + soma de lombadas de Hicks-Henne em cada lado.
    Variáveis: amplitude de cada lombada (fração da corda), limitada a ±amp_max.
    Com todas as amplitudes zero, o perfil é o original (baseline = S1223 real)."""
    up0 = _reamostrar_lado(upper_orig, N_PONTOS)
    lo0 = _reamostrar_lado(lower_orig, N_PONTOS)
    if picos is None:  # mais lombadas perto do BA, onde o estol é decidido
        picos = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n_lombadas + 2)[1:-1]))
        picos = np.clip(picos, 0.03, 0.95)
    picos = np.asarray(picos)
    B_up = np.array([hicks_henne(up0[:, 0], h, largura) for h in picos])  # (n, N)
    B_lo = np.array([hicks_henne(lo0[:, 0], h, largura) for h in picos])
    n = len(picos)

    def montar(v):
        up, lo = up0.copy(), lo0.copy()
        up[:, 1] += v[:n] @ B_up
        lo[:, 1] += v[n:] @ B_lo
        return up, lo, np.vstack((up[::-1], lo[1:]))

    def pontos(v):
        up, lo, _ = montar(v)
        return (np.column_stack((picos, np.interp(picos, up[:, 0], up[:, 1]))),
                np.column_stack((picos, np.interp(picos, lo[:, 0], lo[:, 1]))))

    return {"nome": f"Hicks-Henne ({n} lombadas por lado, ±{amp_max*100:.1f}% c)",
            "x0": np.zeros(2 * n), "bounds": [(-amp_max, amp_max)] * (2 * n),
            "montar": montar, "pontos": pontos,
            "ajuste": erro_ajuste_reamostragem(upper_orig, lower_orig, up0, lo0)}


def erro_ajuste_reamostragem(upper_orig, lower_orig, up0, lo0):
    erros = []
    for pts, c in ((upper_orig, up0), (lower_orig, lo0)):
        dentro = (pts[:, 0] > 0.002) & (pts[:, 0] < 0.998)
        erros.append(pts[dentro, 1] - np.interp(pts[dentro, 0], c[:, 0], c[:, 1]))
    e = np.concatenate(erros)
    return {"max": float(np.max(np.abs(e))), "rms": float(np.sqrt(np.mean(e ** 2)))}


# ----------------------------------------------------------------------------
# Otimização
# ----------------------------------------------------------------------------
def run_optimization(upper_orig, lower_orig, re_list, mdo_specs, weights,
                     metodo="bezier", n_lombadas=6, amp_max=0.01,
                     bezier_degree=10, max_fev=1200, pop_size=20, delta=0.065,
                     ncrit=NCRIT_PADRAO, mach=MACH_PADRAO, cl_cruz=(1.0, 1.6),
                     tol_ld=0.03, n_threads=4, seed=42, progress_callback=None):
    """
    weights: {"cl_max": peso do ganho de CLmax, "ld_max": peso do ganho de L/D,
              "estol": peso da penalidade de estol brusco (opcional, padrão 0.2)}
    tol_ld:  perda de L/D de cruzeiro tolerada sem penalidade (0.03 = 3 %).
    metodo:  "hicks-henne" (baseline = perfil original exato) ou "bezier".
    """
    xf_kw = {"ncrit": ncrit, "mach": mach}
    if metodo == "bezier":
        par = parametrizacao_bezier(upper_orig, lower_orig, bezier_degree, delta)
    else:
        par = parametrizacao_hicks_henne(upper_orig, lower_orig, n_lombadas, amp_max)
    x0, bounds, montar, ajuste = par["x0"], par["bounds"], par["montar"], par["ajuste"]
    w_estol = weights.get("estol", 0.2)

    # --- referência: baseline Bézier em cada Re ---
    up_b, lo_b, base_coords = montar(x0)
    ok_b, _ = check_mdo_geometry(up_b, lo_b, mdo_specs)
    if not ok_b:
        raise RuntimeError("O próprio baseline viola as restrições geométricas (espessura "
                           "máx., longarina ou bordo de fuga). Afrouxe-as na barra lateral.")
    ref = avaliar_perfil(base_coords, re_list, xf_kw, cl_cruz)
    falhou = [re for re, r in zip(re_list, ref) if r is None or not r[1]["capturado"]]
    if falhou:
        raise RuntimeError(f"O baseline não convergiu até o estol em Re = {falhou}. "
                           "Reveja a faixa de alfa, o NCrit ou a lista de Re.")
    ref_m = [r[1] for r in ref]

    lock = threading.Lock()
    estado = {"fase": "de", "n": 0, "best": 0.0, "best_x": x0.copy(), "hist": [(0, 0.0)],
              "top": []}  # (score, vetor) dos melhores, para reavaliar no fim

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
        try:
            return _objective(v)
        finally:
            if estado["fase"] == "powell":   # Powell roda na thread principal
                progresso()

    def _objective(v):
        with lock:
            estado["n"] += 1
            n = estado["n"]
        up, lo, coords = montar(v)
        ok, geo_pen = check_mdo_geometry(up, lo, mdo_specs)
        if not ok:
            return FALHA + geo_pen
        res = avaliar_perfil(coords, re_list, xf_kw, cl_cruz)
        if any(r is None or not r[1]["capturado"] for r in res):
            return FALHA  # não convergiu ou não passou do estol em algum Re
        s = score_de([r[1] for r in res])
        with lock:
            estado["top"].append((s, v.copy()))
            estado["top"] = sorted(estado["top"], key=lambda t: -t[0])[:TOP_K]
            if s > estado["best"]:
                estado["best"], estado["best_x"] = s, v.copy()
                estado["hist"].append((n, s))
                try:  # salva o melhor até agora, para não perder nada se parar
                    salvar_dat(coords, ARQ_PARCIAL, f"MDO-PARCIAL score={s:+.4f} aval={n}")
                except OSError:
                    pass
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

    estado["fase"] = "powell"
    restante = max(60, max_fev - estado["n"])
    minimize(objective, estado["best_x"], method="Powell", bounds=bounds,
             options={"maxiter": 30, "maxfev": restante, "ftol": 1e-4})
    estado["fase"] = "fim"
    progresso()

    # --- reavaliação dos melhores, um por vez e com folga de tempo ---
    # Protege contra o otimizador ter "explorado" um resultado espúrio do XFOIL:
    # só vale o score que se repete numa segunda rodada.
    xf_final = dict(xf_kw, timeout=max(40, TIMEOUT_XFOIL))
    confirmados = []
    for s_busca, v in estado["top"]:
        _, _, c = montar(v)
        res = avaliar_perfil(c, re_list, xf_final, cl_cruz)
        if any(r is None or not r[1]["capturado"] for r in res):
            continue
        confirmados.append((score_de([r[1] for r in res]), s_busca, v, c, res))
    if confirmados:
        s_conf, s_busca, bx, opt_coords, opt = max(confirmados, key=lambda t: t[0])
    else:
        s_conf, s_busca, bx = 0.0, 0.0, x0
        opt_coords, opt = base_coords, ref

    cp_u, cp_l = par["pontos"](bx)
    return {
        "base_coords": base_coords, "opt_coords": opt_coords,
        "base_score": 0.0, "best_score": s_conf, "score_busca": s_busca,
        "history": estado["hist"],
        "control_points": (cp_u, cp_l), "erro_ajuste": ajuste, "metodo": par["nome"],
        "variaveis": bx,
        "re_list": list(re_list), "ref": ref, "opt": opt, "n_avaliacoes": estado["n"],
    }
