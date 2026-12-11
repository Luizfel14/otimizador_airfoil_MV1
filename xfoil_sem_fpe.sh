#!/bin/sh
# Cria ~/bin/xfoil-nofpe: roda o /usr/bin/xfoil do Ubuntu SEM as armadilhas de
# ponto flutuante (SIGFPE) com que o pacote foi compilado.
# Como funciona: uma biblioteca minúscula, carregada antes do XFOIL via LD_PRELOAD,
# anula as funções do gfortran/libm que liga essas armadilhas na inicialização.
# Uso:  sh xfoil_sem_fpe.sh
set -e
mkdir -p "$HOME/bin"
cat > "$HOME/bin/nofpe.c" <<'EOF'
/* O main de um programa compilado com -ffpe-trap chama _gfortran_set_fpe;
   aqui ela vira uma função vazia, e as armadilhas nunca são ligadas. */
void _gfortran_set_fpe(int val) { (void)val; }
int feenableexcept(int excepts) { (void)excepts; return 0; }
EOF
gcc -shared -fPIC -O2 -o "$HOME/bin/nofpe.so" "$HOME/bin/nofpe.c"
cat > "$HOME/bin/xfoil-nofpe" <<EOF
#!/bin/sh
LD_PRELOAD="$HOME/bin/nofpe.so" exec /usr/bin/xfoil "\$@"
EOF
chmod +x "$HOME/bin/xfoil-nofpe"
echo "Pronto: $HOME/bin/xfoil-nofpe"
echo "No motor_mdo.py use:  XFOIL_EXE = \"$HOME/bin/xfoil-nofpe\""
