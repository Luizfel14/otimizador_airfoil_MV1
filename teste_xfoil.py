"""
Diagnóstico: roda o XFOIL no baseline Bézier, com e sem o menu PPAR, e mostra tudo.
Uso (na mesma pasta do motor_mdo.py):
    python3 teste_xfoil.py ~/S1223.dat 300000
"""
import os
import shutil
import subprocess
import sys
import tempfile
import time

import motor_mdo as M

arq = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "S1223.dat")
re = float(sys.argv[2]) if len(sys.argv) > 2 else 300000

print("XFOIL_EXE =", M.XFOIL_EXE, "| encontrado em:", shutil.which(M.XFOIL_EXE))

with open(arq, errors="ignore") as f:
    up, lo = M.load_selig_from_lines(f.read().splitlines())
x_cp, yu, yu_te, yl, yl_te = M.fit_initial_bezier(up, lo, 8)
print("Erro do ajuste Bézier:", M.erro_ajuste(up, lo, x_cp, yu, yu_te, yl, yl_te))
_, _, coords = M.montar_perfil(x_cp, yu, yu_te, yl, yl_te)
M.salvar_dat(coords, "baseline_bezier_diag.dat", "S1223-BEZ-BASE")


def rodar(nome, n_paineis):
    print(f"\n################ Variante {nome} ################")
    pasta = tempfile.mkdtemp(prefix="xf_diag_")
    M.salvar_dat(coords, os.path.join(pasta, "c.dat"), "CAND")
    cmd = M.comandos_xfoil(re, n_paineis=n_paineis)
    t0 = time.time()
    try:
        r = subprocess.run([M.XFOIL_EXE], input=cmd.encode("ascii"), cwd=pasta,
                           capture_output=True, timeout=120)
        out, err = r.stdout.decode(errors="ignore"), r.stderr.decode(errors="ignore")
        print(f"XFOIL terminou em {time.time() - t0:.1f} s, código de saída {r.returncode}")
    except subprocess.TimeoutExpired as e:
        out, err = (e.stdout or b"").decode(errors="ignore"), (e.stderr or b"").decode(errors="ignore")
        print("XFOIL estourou o tempo de 120 s")
    print("--- últimas 25 linhas da saída ---")
    print("\n".join(out.splitlines()[-25:]))
    print("--- mensagens de erro (stderr) ---")
    print(err.strip() or "(nenhuma)")
    pol = os.path.join(pasta, "c.pol")
    ok = os.path.exists(pol)
    print("--- polar ---")
    print(open(pol).read()[-1500:] if ok else "(não foi criada)")
    shutil.rmtree(pasta, ignore_errors=True)
    return ok


a = rodar("A: sem PPAR (160 painéis padrão)", 0)
b = rodar("B: com PPAR N 200", 200)
print(f"\nRESUMO: sem PPAR -> {'OK' if a else 'FALHOU'} | com PPAR -> {'OK' if b else 'FALHOU'}")

p = M.run_xfoil_polar(coords, re)
print("Métricas com a configuração atual do motor:",
      "XFOIL falhou" if p is None else M.analisar_polar(p))
