"""
Compara ajustes Bézier ao perfil original, no critério que importa: a polar do XFOIL.
Para cada configuração (grau, x livre ou não) mostra o erro geométrico e o CLmax,
alfa de estol, L/D de cruzeiro e Cm, lado a lado com o perfil ORIGINAL.
Também salva o .dat de cada ajuste, para conferir no XFLR5.

Uso (na pasta do motor_mdo.py):
    python3 comparar_ajustes.py ~/S1223.dat 300000
"""
import os
import sys
import time

import numpy as np

import motor_mdo as M

arq = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "S1223.dat")
re = float(sys.argv[2]) if len(sys.argv) > 2 else 300000
configs = [(8, False), (10, False), (10, True), (12, True)]

with open(arq, errors="ignore") as f:
    linhas = f.read().splitlines()
up, lo = M.load_selig_from_lines(linhas)
orig = np.vstack((up[::-1], lo[1:]))


def metricas(coords):
    p = M.run_xfoil_polar(coords, re, timeout=60)
    return None if p is None else M.analisar_polar(p)


print(f"XFOIL: {M.XFOIL_EXE} | Re = {re:,.0f} | NCrit {M.NCRIT_PADRAO} | Mach {M.MACH_PADRAO}\n")
m0 = metricas(orig)
if m0 is None:
    sys.exit("O XFOIL falhou no perfil original.")

cab = f"{'ajuste':<22}{'erro máx %c':>11}{'RMS %c':>9}{'CLmax':>8}{'ΔCLmax%':>9}{'α estol':>9}{'L/D cruz':>10}{'Cm mín':>9}"
print(cab)
print("-" * len(cab))
print(f"{'ORIGINAL':<22}{'-':>11}{'-':>9}{m0['clmax']:>8.3f}{'-':>9}{m0['alfa_estol']:>9.2f}"
      f"{m0['ld_cruz']:>10.1f}{m0['cm_min']:>9.3f}")

for grau, x_livre in configs:
    t0 = time.time()
    x_cp, yu, yu_te, yl, yl_te = M.fit_initial_bezier(up, lo, grau, x_livre)
    e = M.erro_ajuste(up, lo, x_cp, yu, yu_te, yl, yl_te)
    _, _, c = M.montar_perfil(x_cp, yu, yu_te, yl, yl_te, M.N_PONTOS)
    nome = f"grau {grau}{' x livre' if x_livre else ''}"
    M.salvar_dat(c, f"ajuste_g{grau}{'_xlivre' if x_livre else ''}.dat", f"BEZ-{nome.upper()}")
    m = metricas(c)
    if m is None:
        print(f"{nome:<22}{e['max']*100:>11.3f}{e['rms']*100:>9.3f}   XFOIL falhou")
        continue
    print(f"{nome:<22}{e['max']*100:>11.3f}{e['rms']*100:>9.3f}{m['clmax']:>8.3f}"
          f"{100*(m['clmax']/m0['clmax']-1):>9.2f}{m['alfa_estol']:>9.2f}"
          f"{m['ld_cruz']:>10.1f}{m['cm_min']:>9.3f}   ({time.time()-t0:.0f} s)")

print("\nOs arquivos ajuste_*.dat ficaram nesta pasta, para conferir no XFLR5.")
