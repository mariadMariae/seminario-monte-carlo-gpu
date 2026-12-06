#!/usr/bin/env bash
# Verifica e executa a bateria comparativa de desempenho da versão CUDA
# (espelhando a metodologia de mpi/verifica.sh e dos testes Serial/MPI).
#
# Para cada carga (calls) e precisão (double e mista):
#   1. compila cuda/monte_carlo_cuda.cu com -O2 (mesma otimização do Serial e MPI);
#   2. executa R repetições (padrão: 5) capturando as 3 fases de tempo:
#      aquecimento, preparação e cálculo (fase comparada com Serial e MPI);
#   3. confere se o resultado fica a menos de 3 sigma de PI/4;
#   4. confere se sigma é consistente com o valor teórico esperado para N pontos
#      e (na versão mista) com o sigma da versão double (tolerância de 5%);
#   5. calcula média, desvio-padrão amostral, CV (%) e vazão (M calls/s) e
#      salva os resultados em testes/dados/ para comparação com Serial e MPI.
#
# Uso:
#   bash cuda/verifica.sh [opções] [calls1 calls2 ...]
#
# Opções:
#   -r, --reps N         Número de repetições por configuração (padrão: 5)
#   -p, --precisao MODO  Precisão: double, mista ou ambas (padrão: ambas)
#   -o, --out DIR        Diretório de saída dos CSVs/log (padrão: testes/dados)
#   --no-save            Executa apenas no terminal, sem salvar arquivos
#   --nvcc-flags FLAGS   Flags extras para o nvcc (ex.: "-arch=sm_75")
#   -h, --help           Exibe esta ajuda
#
# Exemplos:
#   bash cuda/verifica.sh                       # Bateria completa: 1M..1B, 5 reps, double e mista
#   bash cuda/verifica.sh 10000000              # Apenas 10M calls (5 reps, double e mista)
#   bash cuda/verifica.sh -r 1 --no-save 10000000  # Verificação rápida (equivalente ao mpi/verifica.sh)
#   bash cuda/verifica.sh -p double             # Bateria completa apenas em double
#
# Sai com código 1 se alguma verificação falhar.

set -euo pipefail
export LC_ALL=C

REPS=5
PRECISAO_MODO="ambas"
DEFAULT_CALLS=(1000000 10000000 100000000 500000000 1000000000)
CALLS_LIST=()
DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="$(cd "$DIR/.." && pwd)"
OUT_DIR="$REPO_DIR/testes/dados"
SALVAR=1
NVCC_EXTRA="${NVCC_FLAGS:-}"
FONTE="$DIR/monte_carlo_cuda.cu"

uso() {
  sed -n '2,33p' "$0" | sed 's/^# \{0,1\}//'
}

while [ $# -gt 0 ]; do
  case "$1" in
    -r|--reps)
      [ $# -ge 2 ] || { echo "Erro: falta valor para $1" >&2; exit 2; }
      REPS="$2"
      shift 2
      ;;
    -p|--precisao)
      [ $# -ge 2 ] || { echo "Erro: falta valor para $1" >&2; exit 2; }
      PRECISAO_MODO="$2"
      shift 2
      ;;
    -o|--out)
      [ $# -ge 2 ] || { echo "Erro: falta valor para $1" >&2; exit 2; }
      OUT_DIR="$2"
      shift 2
      ;;
    --no-save)
      SALVAR=0
      shift
      ;;
    --nvcc-flags)
      [ $# -ge 2 ] || { echo "Erro: falta valor para $1" >&2; exit 2; }
      NVCC_EXTRA="$2"
      shift 2
      ;;
    -h|--help)
      uso
      exit 0
      ;;
    -*)
      echo "Erro: opção desconhecida: $1" >&2
      echo "Use --help para ver as opções disponíveis." >&2
      exit 2
      ;;
    *)
      CALLS_LIST+=("$1")
      shift
      ;;
  esac
done

if [ ${#CALLS_LIST[@]} -eq 0 ]; then
  CALLS_LIST=("${DEFAULT_CALLS[@]}")
fi

if ! [[ "$REPS" =~ ^[1-9][0-9]*$ ]]; then
  echo "Erro: --reps deve ser um inteiro positivo (recebido: '$REPS')." >&2
  exit 2
fi

for C in "${CALLS_LIST[@]}"; do
  if ! [[ "$C" =~ ^[1-9][0-9]*$ ]]; then
    echo "Erro: calls deve ser um inteiro positivo (recebido: '$C')." >&2
    exit 2
  fi
done

case "$PRECISAO_MODO" in
  double) PRECISOES=(double) ;;
  mista)  PRECISOES=(mista) ;;
  ambas)  PRECISOES=(double mista) ;;
  *)
    echo "Erro: --precisao deve ser 'double', 'mista' ou 'ambas' (recebido: '$PRECISAO_MODO')." >&2
    exit 2
    ;;
esac

if [ ! -f "$FONTE" ]; then
  echo "Erro: arquivo-fonte não encontrado em '$FONTE'." >&2
  exit 1
fi

if ! command -v nvcc > /dev/null 2>&1; then
  for CUDA_DIR in /usr/local/cuda /usr/local/cuda-*; do
    if [ -x "$CUDA_DIR/bin/nvcc" ]; then
      export PATH="$CUDA_DIR/bin:$PATH"
      if [ -d "$CUDA_DIR/lib64" ]; then
        export LD_LIBRARY_PATH="$CUDA_DIR/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
      fi
      break
    fi
  done
fi

if ! command -v nvcc > /dev/null 2>&1; then
  echo "Erro: compilador 'nvcc' não encontrado no PATH nem em /usr/local/cuda*/bin." >&2
  echo "Dica: verifique se a GPU está acessível ('nvidia-smi') e se o CUDA Toolkit está instalado." >&2
  echo "      No Ubuntu/WSL2: instale o 'nvidia-cuda-toolkit' ou o pacote 'cuda-toolkit' da NVIDIA (sem driver Linux no WSL2)." >&2
  exit 1
fi

TMPDIR_BIN="$(mktemp -d)"
trap 'rm -rf "$TMPDIR_BIN"' EXIT

NVCC_ARGS=(-O2)
if [ -n "$NVCC_EXTRA" ]; then
  # shellcheck disable=SC2206
  EXTRA_ARR=($NVCC_EXTRA)
  NVCC_ARGS+=("${EXTRA_ARR[@]}")
fi

BIN_DOUBLE="$TMPDIR_BIN/monte_carlo_cuda_double"
BIN_MISTA="$TMPDIR_BIN/monte_carlo_cuda_mista"

CMD_COMP_DOUBLE="nvcc ${NVCC_ARGS[*]} cuda/monte_carlo_cuda.cu -o monte_carlo_cuda -lm"
CMD_COMP_MISTA="nvcc ${NVCC_ARGS[*]} -DUSE_FLOAT cuda/monte_carlo_cuda.cu -o monte_carlo_cuda_float -lm"

echo "================================================================================"
echo "Verificação e Benchmark CUDA - Monte Carlo PLAIN (f(x) = 1/(1+x^2), [0,1])"
echo "================================================================================"
echo "Cargas (calls) : ${CALLS_LIST[*]}"
echo "Precisões      : ${PRECISOES[*]}"
echo "Repetições     : $REPS"

for PREC in "${PRECISOES[@]}"; do
  if [ "$PREC" = "double" ]; then
    echo "Compilando versão double: nvcc ${NVCC_ARGS[*]} monte_carlo_cuda.cu -lm"
    nvcc "${NVCC_ARGS[@]}" "$FONTE" -o "$BIN_DOUBLE" -lm
  else
    echo "Compilando versão mista : nvcc ${NVCC_ARGS[*]} -DUSE_FLOAT monte_carlo_cuda.cu -lm"
    nvcc "${NVCC_ARGS[@]}" -DUSE_FLOAT "$FONTE" -o "$BIN_MISTA" -lm
  fi
done

CSV_EXEC=""
CSV_RESUMO=""
LOG_AMB=""
RESUMO_TXT="$TMPDIR_BIN/resumo_tabela.tsv"
: > "$RESUMO_TXT"

if [ "$SALVAR" -eq 1 ]; then
  mkdir -p "$OUT_DIR"
  CSV_EXEC="$OUT_DIR/cuda_execucoes.csv"
  CSV_RESUMO="$OUT_DIR/cuda_resumo.csv"
  LOG_AMB="$OUT_DIR/cuda_ambiente.txt"

  echo "precisao,calls,threads,repeticao,result,sigma,erro_abs,erro_sigma,tempo_aquecimento_s,tempo_preparacao_s,tempo_calculo_s,tempo_prep_calc_s,tempo_total_s,vazao_calculo_mcalls_s,status" > "$CSV_EXEC"
  echo "precisao,calls,threads,repeticoes,result,sigma,erro_abs,erro_sigma,media_calculo_s,dp_calculo_s,cv_calculo_pct,media_preparacao_s,dp_preparacao_s,media_aquecimento_s,dp_aquecimento_s,media_prep_calc_s,dp_prep_calc_s,media_total_s,dp_total_s,vazao_calculo_mcalls_s,status" > "$CSV_RESUMO"

  {
    echo "=== Registro do Ambiente de Execução (CUDA) ==="
    echo "Data/Hora : $(date -Iseconds 2>/dev/null || date)"
    echo "Repositório: $REPO_DIR"
    if command -v git > /dev/null 2>&1 && git -C "$REPO_DIR" rev-parse --is-inside-work-tree > /dev/null 2>&1; then
      echo "Branch    : $(git -C "$REPO_DIR" rev-parse --abbrev-ref HEAD 2>/dev/null || echo 'N/A')"
      echo "Commit    : $(git -C "$REPO_DIR" rev-parse HEAD 2>/dev/null || echo 'N/A')"
      echo "Status git: $(git -C "$REPO_DIR" status --short | wc -l | tr -d ' ') arquivo(s) modificado(s)"
    fi
    echo ""
    echo "--- Parâmetros do código-fonte (cuda/monte_carlo_cuda.cu) ---"
    (grep -E '^#define[[:space:]]+(SEMENTE|THREADS_POR_BLOCO|BLOCOS)' "$FONTE" || true) | tr -d '\r'
    echo "Cargas (calls) : ${CALLS_LIST[*]}"
    echo "Precisões      : ${PRECISOES[*]}"
    echo "Repetições     : $REPS"
    echo ""
    echo "--- Comandos de compilação ---"
    echo "double: $CMD_COMP_DOUBLE"
    echo "mista : $CMD_COMP_MISTA"
    echo ""
    echo "--- Versão do NVCC ---"
    nvcc --version
    echo ""
    echo "--- GPU (nvidia-smi) ---"
    if command -v nvidia-smi > /dev/null 2>&1; then
      nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv 2>/dev/null || nvidia-smi 2>/dev/null || echo "nvidia-smi falhou ao consultar GPU"
    else
      echo "nvidia-smi não disponível"
    fi
    echo ""
    echo "--- CPU e Memória ---"
    if command -v lscpu > /dev/null 2>&1; then
      lscpu | grep -E 'Model name|Architecture|CPU\(s\):|Thread|Core|Socket|cache' || lscpu || true
    fi
    if command -v free > /dev/null 2>&1; then
      free -h
    fi
    echo ""
    echo "--- Sistema Operacional ---"
    uname -a
    if [ -f /etc/os-release ]; then
      grep -E '^(PRETTY_NAME|VERSION)=' /etc/os-release || true
    fi
    echo ""
    echo "--- Regiões cronometradas (clock_gettime CLOCK_MONOTONIC) ---"
    echo "1. tempo_aquecimento : cudaFree(0) (criação do contexto da GPU; fora da comparação principal)"
    echo "2. tempo_preparacao  : cudaMalloc + kernel_init (curand_init Philox)"
    echo "3. tempo_calculo     : kernel_calculo + cudaDeviceSynchronize + cudaMemcpy D->H + soma na CPU + média/sigma (comparado com Serial e MPI)"
    echo "4. tempo_prep_calc   : tempo_preparacao + tempo_calculo"
    echo "5. tempo_total       : tempo_aquecimento + tempo_preparacao + tempo_calculo"
  } > "$LOG_AMB"
fi

FALHAS=0

for CALLS in "${CALLS_LIST[@]}"; do
  echo ""
  echo "--------------------------------------------------------------------------------"
  echo "Carga: calls = $CALLS"
  echo "--------------------------------------------------------------------------------"
  SIGMA_REF=""

  for PREC in "${PRECISOES[@]}"; do
    if [ "$PREC" = "double" ]; then
      BIN="$BIN_DOUBLE"
    else
      BIN="$BIN_MISTA"
    fi

    RUNS_FILE="$TMPDIR_BIN/runs_${PREC}_${CALLS}.tsv"
    : > "$RUNS_FILE"

    ULTIMO_THREADS=""
    ULTIMO_RES=""
    ULTIMO_SIGMA=""
    ULTIMO_ERRO_ABS=""
    ULTIMO_ERRO_SIGMA=""
    FALHAS_CFG=0

    for REP in $(seq 1 "$REPS"); do
      if ! SAIDA=$("$BIN" "$CALLS"); then
        echo "[$PREC] rep $REP/$REPS  FALHA: executável CUDA terminou com erro"
        FALHAS=$((FALHAS + 1))
        FALHAS_CFG=$((FALHAS_CFG + 1))
        continue
      fi

      THREADS=$(echo "$SAIDA" | awk -F'threads = ' '/threads = / {print $2; exit}')
      RES=$(echo "$SAIDA" | awk '/^result[[:space:]]*=/ {print $3; exit}')
      SIGMA=$(echo "$SAIDA" | awk '/^sigma[[:space:]]*=/ {print $3; exit}')
      T_AQ=$(echo "$SAIDA" | awk '/^tempo aquecimento/ {print $4; exit}')
      T_PREP=$(echo "$SAIDA" | awk '/^tempo preparacao/ {print $4; exit}')
      T_CALC=$(echo "$SAIDA" | awk '/^tempo calculo/ {print $4; exit}')

      if [ -z "$RES" ] || [ -z "$SIGMA" ] || [ -z "$T_AQ" ] || [ -z "$T_PREP" ] || [ -z "$T_CALC" ]; then
        echo "[$PREC] rep $REP/$REPS  FALHA: saída inesperada do binário CUDA"
        FALHAS=$((FALHAS + 1))
        FALHAS_CFG=$((FALHAS_CFG + 1))
        continue
      fi
      THREADS="${THREADS:-0}"

      if [ -z "$SIGMA_REF" ] && [ "$PREC" = "double" ]; then
        SIGMA_REF="$SIGMA"
      fi

      AVAL=$(awk -v n="$CALLS" -v r="$RES" -v s="$SIGMA" -v sref="${SIGMA_REF:-0}" \
                 -v taq="$T_AQ" -v tprep="$T_PREP" -v tcalc="$T_CALC" 'BEGIN {
        exato = atan2(1, 1)
        d = r - exato; if (d < 0) d = -d
        esig = (s > 0) ? d / s : 0

        # Variância teórica exata de f(x) = 1/(1+x^2) em [0,1]: E[f^2] - (E[f])^2
        var_teo = (0.25 + exato / 2.0) - (exato * exato)
        s_teo = sqrt(var_teo / n)
        d_teo = s - s_teo; if (d_teo < 0) d_teo = -d_teo
        tol_teo = 0.05 * s_teo; if (tol_teo < 1e-6) tol_teo = 1e-6

        t_pc  = tprep + tcalc
        t_tot = taq + tprep + tcalc
        vazao = (tcalc > 0) ? (n / 1e6) / tcalc : 0

        status = ""
        if (s <= 0 || d >= 3 * s) {
          status = "FALHA: resultado a mais de 3 sigma"
        } else if (d_teo > tol_teo) {
          status = "FALHA: sigma fora do esperado teorico"
        } else if (sref > 0) {
          ds = s - sref; if (ds < 0) ds = -ds
          tol_ref = 0.05 * sref; if (tol_ref < 1e-6) tol_ref = 1e-6
          if (ds > tol_ref) {
            status = "FALHA: sigma diferente da versao double"
          }
        }
        if (status == "") {
          status = sprintf("OK (%.2f sigma)", esig)
        }

        printf "%.6f\t%.4f\t%.6f\t%.6f\t%.3f\t%s\n", d, esig, t_pc, t_tot, vazao, status
      }')

      IFS=$'\t' read -r ERRO_ABS ERRO_SIGMA T_PREP_CALC T_TOT VAZAO STATUS <<< "$AVAL"

      printf "[%-6s] rep %d/%d  result = %s  sigma = %s  calc = %s s  prep = %s s  aq = %s s  total = %s s  %s\n" \
        "$PREC" "$REP" "$REPS" "$RES" "$SIGMA" "$T_CALC" "$T_PREP" "$T_AQ" "$T_TOT" "$STATUS"

      case "$STATUS" in
        FALHA*)
          FALHAS=$((FALHAS + 1))
          FALHAS_CFG=$((FALHAS_CFG + 1))
          ;;
      esac

      printf "%s\t%s\t%s\t%s\t%s\n" "$T_AQ" "$T_PREP" "$T_CALC" "$T_PREP_CALC" "$T_TOT" >> "$RUNS_FILE"

      if [ "$SALVAR" -eq 1 ]; then
        printf "%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,\"%s\"\n" \
          "$PREC" "$CALLS" "$THREADS" "$REP" "$RES" "$SIGMA" "$ERRO_ABS" "$ERRO_SIGMA" \
          "$T_AQ" "$T_PREP" "$T_CALC" "$T_PREP_CALC" "$T_TOT" "$VAZAO" "$STATUS" >> "$CSV_EXEC"
      fi

      ULTIMO_THREADS="$THREADS"
      ULTIMO_RES="$RES"
      ULTIMO_SIGMA="$SIGMA"
      ULTIMO_ERRO_ABS="$ERRO_ABS"
      ULTIMO_ERRO_SIGMA="$ERRO_SIGMA"
    done

    if [ -s "$RUNS_FILE" ]; then
      STATS=$(awk -v ncalls="$CALLS" '
        {
          k++
          aq[k] = $1; pr[k] = $2; ca[k] = $3; pc[k] = $4; to[k] = $5
          saq += $1; spr += $2; sca += $3; spc += $4; sto += $5
        }
        function stdev(arr, mean, cnt,   i, ss) {
          if (cnt <= 1) return 0.0
          ss = 0.0
          for (i = 1; i <= cnt; i++) ss += (arr[i] - mean) * (arr[i] - mean)
          return sqrt(ss / (cnt - 1))
        }
        END {
          maq = saq / k; mpr = spr / k; mca = sca / k; mpc = spc / k; mto = sto / k
          daq = stdev(aq, maq, k)
          dpr = stdev(pr, mpr, k)
          dca = stdev(ca, mca, k)
          dpc = stdev(pc, mpc, k)
          dto = stdev(to, mto, k)
          cv_ca = (mca > 0) ? (dca / mca) * 100.0 : 0.0
          vazao = (mca > 0) ? (ncalls / 1e6) / mca : 0.0
          printf "%d\t%.6f\t%.6f\t%.2f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.2f\n", \
            k, mca, dca, cv_ca, mpr, dpr, maq, daq, mpc, dpc, mto, dto, vazao
        }
      ' "$RUNS_FILE")

      IFS=$'\t' read -r N_OK M_CA D_CA CV_CA M_PR D_PR M_AQ D_AQ M_PC D_PC M_TO D_TO VAZAO_MED <<< "$STATS"

      if [ "$FALHAS_CFG" -eq 0 ]; then
        STATUS_CFG="OK"
      else
        STATUS_CFG="FALHA ($FALHAS_CFG/$REPS)"
      fi

      printf "  -> Resumo %-6s (n=%s): calc = %s +/- %s s (CV=%s%%) | prep = %s s | aq = %s s | total = %s s | vazao = %s M calls/s [%s]\n" \
        "$PREC" "$N_OK" "$M_CA" "$D_CA" "$CV_CA" "$M_PR" "$M_AQ" "$M_TO" "$VAZAO_MED" "$STATUS_CFG"

      printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
        "$PREC" "$CALLS" "$M_CA" "$D_CA" "$CV_CA" "$M_PR" "$M_AQ" "$M_TO" "$VAZAO_MED" "$ULTIMO_RES" "$ULTIMO_SIGMA" "$STATUS_CFG" >> "$RESUMO_TXT"

      if [ "$SALVAR" -eq 1 ]; then
        printf "%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,\"%s\"\n" \
          "$PREC" "$CALLS" "$ULTIMO_THREADS" "$N_OK" "$ULTIMO_RES" "$ULTIMO_SIGMA" "$ULTIMO_ERRO_ABS" "$ULTIMO_ERRO_SIGMA" \
          "$M_CA" "$D_CA" "$CV_CA" "$M_PR" "$D_PR" "$M_AQ" "$D_AQ" "$M_PC" "$D_PC" "$M_TO" "$D_TO" "$VAZAO_MED" "$STATUS_CFG" >> "$CSV_RESUMO"
      fi
    fi
  done
done

echo ""
echo "================================================================================"
echo "Tabela Consolidada - Versão CUDA (tempo de cálculo comparado com Serial e MPI)"
echo "================================================================================"
printf "%-7s %12s %11s %10s %7s %10s %10s %10s %12s %10s %9s %s\n" \
  "Prec" "Calls" "Calc(s)" "DP(s)" "CV(%)" "Prep(s)" "Aquec(s)" "Total(s)" "Vazao(M/s)" "Result" "Sigma" "Status"
while IFS=$'\t' read -r P C MCA DCA CV MPR MAQ MTO VAZ R S ST; do
  printf "%-7s %12s %11s %10s %7s %10s %10s %10s %12s %10s %9s %s\n" \
    "$P" "$C" "$MCA" "$DCA" "$CV" "$MPR" "$MAQ" "$MTO" "$VAZ" "$R" "$S" "$ST"
done < "$RESUMO_TXT"

if [ "$SALVAR" -eq 1 ]; then
  echo ""
  echo "Arquivos salvos em: $OUT_DIR"
  echo "  - $CSV_EXEC"
  echo "  - $CSV_RESUMO"
  echo "  - $LOG_AMB"
fi

echo ""
if [ "$FALHAS" -gt 0 ]; then
  echo "$FALHAS verificação(ões) falharam"
  exit 1
fi
echo "Todas as verificações passaram"
