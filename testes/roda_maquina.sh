#!/usr/bin/env bash
# Roda a bateria completa de testes (Serial, MPI e CUDA) numa máquina com GPU
# NVIDIA e empacota os resultados para enviar ao grupo.
#
# O que o script faz:
#   1. pergunta o nome da máquina (a pasta de saída é testes/dados/<nome>/);
#   2. confere as dependências e oferece instalar, uma a uma, o que faltar (apt);
#   3. CUDA: roda cuda/verifica.sh (double e mista) gravando em testes/dados/<nome>/;
#   4. Serial e MPI: clona o repositório do seminário MPI no commit fixo, compila
#      e roda as mesmas cargas e repetições (MPI com P = 1, 4 e 8), conferindo se
#      o resultado fica a menos de 3 sigma de PI/4;
#   5. registra o ambiente (CPU, GPU, sistema, versões e commits);
#   6. gera resultados_<nome>_<data>.tar.gz na raiz do repositório.
#
# Uso:
#   bash testes/roda_maquina.sh [opções] [calls1 calls2 ...]
#
# Opções:
#   -n, --nome NOME   Nome da máquina (padrão: pergunta; sugere o hostname)
#   -r, --reps N      Repetições por configuração (padrão: 5)
#   -y, --sim         Responde "sim" a todas as perguntas
#   --pular-cuda      Não roda a parte CUDA
#   --pular-cpu       Não roda Serial e MPI
#   -h, --help        Exibe esta ajuda
#
# Exemplos:
#   bash testes/roda_maquina.sh                    # Bateria completa (1M..1B, 5 reps)
#   bash testes/roda_maquina.sh -r 1 10000000      # Teste rápido: só 10M, 1 repetição

set -uo pipefail
export LC_ALL=C

REPS=5
NOME=""
AUTO_SIM=0
RODA_CUDA=1
RODA_CPU=1
CALLS_LIST=()
DEFAULT_CALLS=(1000000 10000000 100000000 500000000 1000000000)
PROCESSOS_MPI=(1 4 8)

MPI_REPO_URL="${MPI_REPO_URL:-https://github.com/mariadMariae/seminario-monte-carlo-mpi.git}"
MPI_COMMIT="1ba49ce"   # main do seminário MPI usada nas medições Serial/MPI do Marcos

DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="$(cd "$DIR/.." && pwd)"

uso() {
  sed -n '2,28p' "$0" | sed 's/^# \{0,1\}//'
}

titulo() {
  echo ""
  echo "================================================================================"
  echo "$1"
  echo "================================================================================"
}

# confirma "pergunta" S|N  -> 0 se a resposta for sim
confirma() {
  local pergunta="$1" padrao="$2" resp opcoes
  if [ "$AUTO_SIM" -eq 1 ]; then
    echo "$pergunta [sim, por -y]"
    return 0
  fi
  if [ "$padrao" = "S" ]; then opcoes="[S/n]"; else opcoes="[s/N]"; fi
  if [ ! -t 0 ]; then
    echo "$pergunta $opcoes (sem terminal: usando o padrão $padrao)"
    [ "$padrao" = "S" ]
    return
  fi
  read -r -p "$pergunta $opcoes " resp
  resp="${resp:-$padrao}"
  case "$resp" in
    [sS]*|[yY]*) return 0 ;;
    *) return 1 ;;
  esac
}

while [ $# -gt 0 ]; do
  case "$1" in
    -n|--nome)
      [ $# -ge 2 ] || { echo "Erro: falta valor para $1" >&2; exit 2; }
      NOME="$2"; shift 2 ;;
    -r|--reps)
      [ $# -ge 2 ] || { echo "Erro: falta valor para $1" >&2; exit 2; }
      REPS="$2"; shift 2 ;;
    -y|--sim) AUTO_SIM=1; shift ;;
    --pular-cuda) RODA_CUDA=0; shift ;;
    --pular-cpu) RODA_CPU=0; shift ;;
    -h|--help) uso; exit 0 ;;
    -*)
      echo "Erro: opção desconhecida: $1 (use --help)" >&2; exit 2 ;;
    *) CALLS_LIST+=("$1"); shift ;;
  esac
done

if [ ${#CALLS_LIST[@]} -eq 0 ]; then
  CALLS_LIST=("${DEFAULT_CALLS[@]}")
fi
if ! [[ "$REPS" =~ ^[1-9][0-9]*$ ]]; then
  echo "Erro: --reps deve ser um inteiro positivo (recebido: '$REPS')." >&2; exit 2
fi
for C in "${CALLS_LIST[@]}"; do
  if ! [[ "$C" =~ ^[1-9][0-9]*$ ]] || [ $((C % 8)) -ne 0 ]; then
    echo "Erro: calls deve ser um inteiro positivo divisível por 8 (recebido: '$C')." >&2; exit 2
  fi
done
if [ "$RODA_CUDA" -eq 0 ] && [ "$RODA_CPU" -eq 0 ]; then
  echo "Erro: --pular-cuda e --pular-cpu juntos não deixam nada para rodar." >&2; exit 2
fi

titulo "Testes Monte Carlo (Serial, MPI e CUDA) - Seminário de Programação Paralela"

if [ "$(uname -s)" != "Linux" ]; then
  echo "Erro: este script roda em Linux ou no WSL2 (sistema atual: $(uname -s))." >&2
  echo "No Windows, abra o Ubuntu do WSL2 (com o driver NVIDIA do Windows instalado) e rode lá." >&2
  exit 1
fi

# ---------------------------------------------------------------------------
# 1. Nome da máquina e pasta de saída
# ---------------------------------------------------------------------------
if [ -z "$NOME" ]; then
  SUGESTAO="$(hostname 2>/dev/null || echo maquina)"
  if [ -t 0 ] && [ "$AUTO_SIM" -eq 0 ]; then
    read -r -p "Nome desta máquina (ex.: arthur) [$SUGESTAO]: " NOME
  fi
  NOME="${NOME:-$SUGESTAO}"
fi
NOME="$(echo "$NOME" | tr '[:upper:]' '[:lower:]' | tr -c 'a-z0-9_\n-' '_' )"
if [ -z "$NOME" ]; then
  echo "Erro: nome da máquina vazio." >&2; exit 2
fi

OUT_DIR="$REPO_DIR/testes/dados/$NOME"
if [ -d "$OUT_DIR" ] && [ -n "$(ls -A "$OUT_DIR" 2>/dev/null)" ]; then
  if confirma "A pasta testes/dados/$NOME já tem arquivos. Apagar e rodar de novo?" N; then
    rm -rf "$OUT_DIR"
  else
    echo "Nada foi alterado. Rode de novo com outro nome (-n)."; exit 1
  fi
fi
mkdir -p "$OUT_DIR"

# ---------------------------------------------------------------------------
# 2. Dependências (oferece instalar pelo apt o que faltar)
# ---------------------------------------------------------------------------
titulo "Conferindo dependências"

TEM_APT=0
command -v apt-get > /dev/null 2>&1 && TEM_APT=1
APT_ATUALIZADO=0
SUDO=""
if [ "$(id -u)" -ne 0 ]; then SUDO="sudo"; fi

instala() {
  # instala "descrição" pacote1 pacote2 ...
  local desc="$1"; shift
  if [ "$TEM_APT" -eq 0 ]; then
    echo "  -> Instale manualmente: $* (sistema sem apt-get)"
    return 1
  fi
  if ! confirma "  Instalar $desc agora? (sudo apt-get install $*)" S; then
    return 1
  fi
  if [ "$APT_ATUALIZADO" -eq 0 ]; then
    $SUDO apt-get update || return 1
    APT_ATUALIZADO=1
  fi
  $SUDO apt-get install -y "$@"
}

acha_nvcc() {
  command -v nvcc > /dev/null 2>&1 && return 0
  local d
  for d in /usr/local/cuda /usr/local/cuda-*; do
    if [ -x "$d/bin/nvcc" ]; then
      export PATH="$d/bin:$PATH"
      [ -d "$d/lib64" ] && export LD_LIBRARY_PATH="$d/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
      return 0
    fi
  done
  return 1
}

tem_gsl() {
  command -v gsl-config > /dev/null 2>&1 || [ -f /usr/include/gsl/gsl_monte_plain.h ]
}

EH_WSL=0
grep -qi microsoft /proc/version 2>/dev/null && EH_WSL=1

# Ferramentas básicas (compilador, git e tar)
for item in "gcc:build-essential" "git:git" "tar:tar"; do
  cmd="${item%%:*}"; pkg="${item##*:}"
  if command -v "$cmd" > /dev/null 2>&1; then
    echo "[ok] $cmd"
  else
    echo "[falta] $cmd"
    instala "$cmd" "$pkg" || { echo "Erro: $cmd é obrigatório." >&2; exit 1; }
  fi
done

if [ "$RODA_CUDA" -eq 1 ]; then
  if command -v nvidia-smi > /dev/null 2>&1 && nvidia-smi -L > /dev/null 2>&1; then
    echo "[ok] GPU NVIDIA: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
  else
    echo "[falta] GPU NVIDIA acessível (nvidia-smi não funcionou)"
    if [ "$EH_WSL" -eq 1 ]; then
      echo "  No WSL2 o driver vem do Windows: instale/atualize o driver NVIDIA no Windows"
      echo "  e reinicie o WSL (wsl --shutdown). Não instale driver NVIDIA dentro do Linux."
    else
      echo "  Instale o driver NVIDIA da sua distribuição (ex.: 'sudo ubuntu-drivers install')"
      echo "  e reinicie. O script não instala driver de vídeo."
    fi
    echo "Sem a GPU a parte CUDA não roda. Para rodar só Serial e MPI use --pular-cuda." >&2
    exit 1
  fi

  if acha_nvcc; then
    echo "[ok] nvcc: $(nvcc --version | tail -1)"
  else
    echo "[falta] nvcc (CUDA Toolkit)"
    echo "  O pacote nvidia-cuda-toolkit tem cerca de 3 GB e não mexe no driver."
    if instala "o CUDA Toolkit" nvidia-cuda-toolkit && acha_nvcc; then
      echo "[ok] nvcc: $(nvcc --version | tail -1)"
    else
      echo "Erro: sem nvcc não dá para compilar a versão CUDA." >&2; exit 1
    fi
  fi
fi

if [ "$RODA_CPU" -eq 1 ]; then
  if tem_gsl; then
    echo "[ok] GSL $(gsl-config --version 2>/dev/null || true)"
  else
    echo "[falta] GSL (GNU Scientific Library), usada pelo Serial e pelo MPI"
    instala "a GSL" libgsl-dev && tem_gsl || { echo "Erro: sem GSL não dá para compilar Serial/MPI." >&2; exit 1; }
  fi

  if command -v mpicc > /dev/null 2>&1 && command -v mpirun > /dev/null 2>&1; then
    echo "[ok] mpicc e mpirun"
  else
    echo "[falta] Open MPI (mpicc e mpirun)"
    instala "o Open MPI" openmpi-bin libopenmpi-dev \
      && command -v mpicc > /dev/null 2>&1 \
      || { echo "Erro: sem Open MPI não dá para rodar a versão MPI." >&2; exit 1; }
  fi
fi

# MPI também com P = número de núcleos lógicos, se ainda não estiver na lista e
# dividir todas as cargas (o programa MPI exige calls divisível por P).
NPROC="$(nproc 2>/dev/null || echo 0)"
if [ "$NPROC" -gt 1 ] && [[ " ${PROCESSOS_MPI[*]} " != *" $NPROC "* ]]; then
  DIVIDE=1
  for C in "${CALLS_LIST[@]}"; do
    [ $((C % NPROC)) -eq 0 ] || DIVIDE=0
  done
  if [ "$DIVIDE" -eq 1 ]; then
    PROCESSOS_MPI+=("$NPROC")
  else
    echo "Aviso: MPI com P=$NPROC (núcleos desta máquina) não roda porque nem toda carga é divisível por $NPROC."
  fi
fi

# Estimativa grosseira: ~16 ns por call somando Serial e MPI (P=1, 4, 8) num
# i5-13420H; a parte CUDA leva poucos segundos.
SOMA_CALLS=0
for C in "${CALLS_LIST[@]}"; do SOMA_CALLS=$((SOMA_CALLS + C)); done
EST_MIN=$(awk -v c="$SOMA_CALLS" -v r="$REPS" -v cpu="$RODA_CPU" 'BEGIN { printf "%d", (cpu ? c * r * 16e-9 : 0) / 60 + 1 }')

# A partir daqui tudo também vai para o log (fechado antes de empacotar)
LOG="$OUT_DIR/execucao.log"
exec 3>&1 4>&2
exec > >(tee -a "$LOG") 2>&1
TEE_PID=$!

echo ""
echo "Máquina        : $NOME"
echo "Saída          : testes/dados/$NOME/"
echo "Cargas (calls) : ${CALLS_LIST[*]}"
echo "Repetições     : $REPS"
echo "MPI (P)        : ${PROCESSOS_MPI[*]} (núcleos lógicos: $NPROC)"
echo "Tempo estimado : cerca de $EST_MIN min (varia com a máquina)"
echo "Dica: deixe o notebook na tomada e feche programas pesados enquanto roda."

FALHAS=0
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# ---------------------------------------------------------------------------
# 3. CUDA (script do Marcos, gravando na pasta da máquina)
# ---------------------------------------------------------------------------
if [ "$RODA_CUDA" -eq 1 ]; then
  titulo "CUDA (cuda/verifica.sh)"
  if ! bash "$REPO_DIR/cuda/verifica.sh" -r "$REPS" -o "$OUT_DIR" "${CALLS_LIST[@]}"; then
    echo "AVISO: cuda/verifica.sh terminou com falha (detalhes acima)."
    FALHAS=$((FALHAS + 1))
  fi
fi

# ---------------------------------------------------------------------------
# 4. Serial e MPI (código do seminário MPI, commit fixo)
# ---------------------------------------------------------------------------
# roda_cpu VERSAO PROCESSOS EXEC_CSV RESUMO_CSV comando...
roda_cpu() {
  local versao="$1" procs="$2" csv_exec="$3" csv_resumo="$4"; shift 4
  local calls rep saida res sigma tempo aval runs st falhas_cfg stats
  local erro_abs erro_sigma vazao n_ok media dp cv vazao_m

  for calls in "${CALLS_LIST[@]}"; do
    runs="$TMP/runs_${versao}_${procs}_${calls}.txt"
    : > "$runs"
    falhas_cfg=0
    res=""; sigma=""
    for rep in $(seq 1 "$REPS"); do
      if ! saida=$("$@" "$calls" 2>&1); then
        echo "[$versao P=$procs] calls=$calls rep $rep/$REPS  FALHA: execução terminou com erro"
        echo "$saida" | sed 's/^/    /' | tail -5
        FALHAS=$((FALHAS + 1)); falhas_cfg=$((falhas_cfg + 1))
        continue
      fi
      res=$(echo "$saida" | awk '/^result[[:space:]]*=/ {print $3; exit}')
      sigma=$(echo "$saida" | awk '/^sigma[[:space:]]*=/ {print $3; exit}')
      tempo=$(echo "$saida" | awk '/^tempo[[:space:]]*=/ {print $3; exit}')
      if [ -z "$res" ] || [ -z "$sigma" ] || [ -z "$tempo" ]; then
        echo "[$versao P=$procs] calls=$calls rep $rep/$REPS  FALHA: saída inesperada"
        FALHAS=$((FALHAS + 1)); falhas_cfg=$((falhas_cfg + 1))
        continue
      fi

      # Mesmo critério de cuda/verifica.sh: |result - PI/4| < 3 sigma e sigma a até 5%
      # do valor teórico sqrt(Var[f]/n). Se mudar lá, mude aqui também.
      aval=$(awk -v n="$calls" -v r="$res" -v s="$sigma" -v t="$tempo" 'BEGIN {
        exato = atan2(1, 1)
        d = r - exato; if (d < 0) d = -d
        esig = (s > 0) ? d / s : 0
        var_teo = (0.25 + exato / 2.0) - (exato * exato)
        s_teo = sqrt(var_teo / n)
        d_teo = s - s_teo; if (d_teo < 0) d_teo = -d_teo
        tol_teo = 0.05 * s_teo; if (tol_teo < 1e-6) tol_teo = 1e-6
        vazao = (t > 0) ? (n / 1e6) / t : 0
        if (s <= 0 || d >= 3 * s) st = "FALHA: resultado a mais de 3 sigma"
        else if (d_teo > tol_teo) st = "FALHA: sigma fora do esperado teorico"
        else st = sprintf("OK (%.2f sigma)", esig)
        printf "%.6f\t%.4f\t%.3f\t%s\n", d, esig, vazao, st
      }')
      IFS=$'\t' read -r erro_abs erro_sigma vazao st <<< "$aval"

      printf "[%-6s P=%s] calls=%-10s rep %d/%d  result = %s  sigma = %s  tempo = %s s  %s\n" \
        "$versao" "$procs" "$calls" "$rep" "$REPS" "$res" "$sigma" "$tempo" "$st"
      case "$st" in FALHA*) FALHAS=$((FALHAS + 1)); falhas_cfg=$((falhas_cfg + 1)) ;; esac

      echo "$tempo" >> "$runs"
      printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,"%s"\n' \
        "$versao" "$procs" "$calls" "$rep" "$res" "$sigma" "$erro_abs" "$erro_sigma" "$tempo" "$vazao" "$st" >> "$csv_exec"
    done

    if [ -s "$runs" ]; then
      stats=$(awk -v n="$calls" '
        { k++; t[k] = $1; s += $1 }
        END {
          m = s / k; ss = 0
          for (i = 1; i <= k; i++) ss += (t[i] - m) ^ 2
          dp = (k > 1) ? sqrt(ss / (k - 1)) : 0
          printf "%d\t%.6f\t%.6f\t%.2f\t%.3f\n", k, m, dp, (m > 0) ? dp / m * 100 : 0, (m > 0) ? (n / 1e6) / m : 0
        }' "$runs")
      IFS=$'\t' read -r n_ok media dp cv vazao_m <<< "$stats"
      if [ "$falhas_cfg" -eq 0 ]; then st="OK"; else st="FALHA ($falhas_cfg/$REPS)"; fi
      printf "  -> Resumo %s P=%s calls=%s (n=%s): %s +/- %s s (CV=%s%%) | vazao = %s M calls/s [%s]\n" \
        "$versao" "$procs" "$calls" "$n_ok" "$media" "$dp" "$cv" "$vazao_m" "$st"
      printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,"%s"\n' \
        "$versao" "$procs" "$calls" "$n_ok" "$res" "$sigma" "$media" "$dp" "$cv" "$vazao_m" "$st" >> "$csv_resumo"
    fi
  done
}

if [ "$RODA_CPU" -eq 1 ]; then
  titulo "Serial e MPI (seminario-monte-carlo-mpi @ $MPI_COMMIT)"
  MPI_SRC="$TMP/seminario-monte-carlo-mpi"
  if ! git clone -q "$MPI_REPO_URL" "$MPI_SRC" || ! git -C "$MPI_SRC" checkout -q "$MPI_COMMIT"; then
    echo "Erro: não consegui baixar o repositório do seminário MPI ($MPI_REPO_URL)."
    echo "Confira a internet e rode de novo com --pular-cuda para refazer só esta parte."
    FALHAS=$((FALHAS + 1))
  else
    # O serial.c original tem calls fixo (10M) e imprime o tempo com 3 casas. Usamos
    # uma cópia que lê calls do argumento e imprime 6 casas; o cálculo não muda.
    SERIAL_C="$TMP/serial.c"
    sed -e 's|#include <stdio.h>|#include <stdio.h>\n#include <stdlib.h>|' \
        -e 's|^main (void)|main (int argc, char **argv)|' \
        -e 's|size_t calls = 10000000;|size_t calls = (argc > 1) ? strtoull (argv[1], NULL, 10) : 10000000;|' \
        -e 's|printf ("tempo  = %.3f s\\n"|printf ("tempo  = %.6f s\\n"|' \
        "$MPI_SRC/serial/serial.c" > "$SERIAL_C"
    if ! grep -q 'main (int argc' "$SERIAL_C" || ! grep -q 'strtoull (argv\[1\]' "$SERIAL_C" \
       || ! grep -q 'tempo  = %.6f' "$SERIAL_C"; then
      echo "Erro: não consegui adaptar serial/serial.c (o arquivo mudou?)."
      FALHAS=$((FALHAS + 1))
    else
      CMD_SERIAL="gcc -O2 serial/serial.c -o serial -lgsl -lgslcblas -lm  (cópia com calls por argumento)"
      CMD_MPI="mpicc -O2 -Wall -Wextra mpi/monte_carlo_mpi.c -o monte_carlo_mpi -lgsl -lgslcblas -lm"
      echo "Compilando serial: $CMD_SERIAL"
      echo "Compilando MPI   : $CMD_MPI"
      if ! gcc -O2 "$SERIAL_C" -o "$TMP/serial" -lgsl -lgslcblas -lm \
         || ! mpicc -O2 -Wall -Wextra "$MPI_SRC/mpi/monte_carlo_mpi.c" -o "$TMP/monte_carlo_mpi" -lgsl -lgslcblas -lm; then
        echo "Erro: falha ao compilar Serial ou MPI."
        FALHAS=$((FALHAS + 1))
      else
        CAB_EXEC="versao,processos,calls,repeticao,result,sigma,erro_abs,erro_sigma,tempo_s,vazao_mcalls_s,status"
        CAB_RES="versao,processos,calls,repeticoes,result,sigma,media_s,dp_s,cv_pct,vazao_mcalls_s,status"
        echo "$CAB_EXEC" > "$OUT_DIR/serial_execucoes.csv"
        echo "$CAB_RES"  > "$OUT_DIR/serial_resumo.csv"
        echo "$CAB_EXEC" > "$OUT_DIR/mpi_execucoes.csv"
        echo "$CAB_RES"  > "$OUT_DIR/mpi_resumo.csv"

        echo ""
        echo "--- Serial ---"
        roda_cpu serial 1 "$OUT_DIR/serial_execucoes.csv" "$OUT_DIR/serial_resumo.csv" "$TMP/serial"

        # Open MPI recusa mais processos que núcleos (e rodar como root) sem estas flags.
        MPI_EXTRA=()
        if command -v ompi_info > /dev/null 2>&1; then
          MPI_EXTRA+=(--oversubscribe)
          [ "$(id -u)" -eq 0 ] && MPI_EXTRA+=(--allow-run-as-root)
        fi
        for P in "${PROCESSOS_MPI[@]}"; do
          echo ""
          echo "--- MPI P=$P ---"
          if [ "$NPROC" -gt 0 ] && [ "$P" -gt "$NPROC" ]; then
            echo "Aviso: P=$P é maior que os $NPROC núcleos lógicos (--oversubscribe); o tempo não mede ganho real."
          fi
          roda_cpu mpi "$P" "$OUT_DIR/mpi_execucoes.csv" "$OUT_DIR/mpi_resumo.csv" \
            mpirun "${MPI_EXTRA[@]}" -np "$P" "$TMP/monte_carlo_mpi"
        done
      fi
    fi
  fi
fi

# ---------------------------------------------------------------------------
# 5. Ambiente
# ---------------------------------------------------------------------------
{
  echo "=== Ambiente da máquina '$NOME' ==="
  echo "Data/Hora  : $(date -Iseconds 2>/dev/null || date)"
  echo "Repositório: $(git -C "$REPO_DIR" rev-parse --abbrev-ref HEAD 2>/dev/null) @ $(git -C "$REPO_DIR" rev-parse HEAD 2>/dev/null)"
  echo "Arquivos modificados no repositório: $(git -C "$REPO_DIR" status --short -- . ":(exclude)testes/dados/$NOME" 2>/dev/null | wc -l | tr -d ' ')"
  echo "Serial/MPI : $MPI_REPO_URL @ $MPI_COMMIT"
  echo "Cargas     : ${CALLS_LIST[*]}"
  echo "Repetições : $REPS"
  echo "MPI (P)    : ${PROCESSOS_MPI[*]} ${MPI_EXTRA:+(flags: ${MPI_EXTRA[*]})}"
  echo "Núcleos    : $NPROC lógicos (P maior que isso roda com --oversubscribe)"
  echo "WSL        : $([ "$EH_WSL" -eq 1 ] && echo sim || echo não)"
  echo ""
  echo "--- Compilação ---"
  echo "serial: ${CMD_SERIAL:-não rodou}"
  echo "mpi   : ${CMD_MPI:-não rodou}"
  echo "cuda  : ver cuda_ambiente.txt"
  echo ""
  echo "--- CPU e memória ---"
  echo "nproc: $(nproc 2>/dev/null)"
  lscpu 2>/dev/null | grep -E 'Model name|Architecture|CPU\(s\):|Thread|Core|Socket|MHz|cache' || true
  free -h 2>/dev/null || true
  echo ""
  echo "--- GPU ---"
  nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap,power.limit --format=csv 2>/dev/null || echo "nvidia-smi indisponível"
  echo ""
  echo "--- Versões ---"
  echo "gcc   : $(gcc --version 2>/dev/null | head -1)"
  echo "mpicc : $(mpicc --version 2>/dev/null | head -1)"
  echo "mpirun: $( (ompi_info --version 2>/dev/null || mpirun --version 2>/dev/null) | grep -m1 -iE 'mpi|version')"
  echo "gsl   : $(gsl-config --version 2>/dev/null || echo '?')"
  echo "nvcc  : $(nvcc --version 2>/dev/null | tail -1)"
  echo ""
  echo "--- Sistema operacional ---"
  uname -a
  grep -E '^(PRETTY_NAME|VERSION)=' /etc/os-release 2>/dev/null || true
  echo ""
  echo "--- Sementes ---"
  echo "GSL_RNG_TYPE no ambiente: ${GSL_RNG_TYPE:-não definido (gerador padrão da GSL, mt19937)}"
  echo "GSL_RNG_SEED no ambiente: ${GSL_RNG_SEED:-não definido}"
  echo "serial: semente padrão da GSL (0, ou GSL_RNG_SEED se definido); igual em todas as repetições"
  echo "mpi   : 42 + rank (ou GSL_RNG_SEED + rank se definido); igual em todas as repetições"
  echo "cuda  : SEMENTE do monte_carlo_cuda.cu (ver cuda_ambiente.txt)"
  echo ""
  echo "--- Regiões cronometradas ---"
  echo "serial: só gsl_monte_plain_integrate (clock_gettime CLOCK_MONOTONIC)"
  echo "mpi   : MPI_Wtime entre a barreira inicial e o MPI_Reduce"
  echo "cuda  : ver cuda_ambiente.txt (aquecimento, preparação e cálculo)"
} > "$OUT_DIR/ambiente.txt"

# ---------------------------------------------------------------------------
# 6. Pacote para enviar
# ---------------------------------------------------------------------------
PACOTE="resultados_${NOME}_$(date +%Y%m%d-%H%M).tar.gz"
titulo "Resultado"
ls -1 "$OUT_DIR" | sed 's/^/  testes\/dados\/'"$NOME"'\//'
echo ""
if [ "$FALHAS" -gt 0 ]; then
  echo "ATENÇÃO: $FALHAS verificação(ões) falharam. Mande o pacote mesmo assim para analisarmos."
else
  echo "Todas as verificações passaram."
fi

# Fecha o log (o tee termina ao receber EOF) antes de empacotar, para o pacote
# levar o log completo.
exec 1>&3 2>&4 3>&- 4>&-
wait "$TEE_PID" 2> /dev/null || sleep 1
tar -czf "$REPO_DIR/$PACOTE" -C "$REPO_DIR/testes/dados" "$NOME"
echo "Pronto! Mande este arquivo para o Giuliano:"
echo "  $REPO_DIR/$PACOTE"
[ "$FALHAS" -eq 0 ]
