# Análise de Desempenho — Integração de Monte Carlo em CUDA (`double` e `mista`) vs. Serial e MPI

Análise experimental detalhada a partir das 50 execuções registradas em [testes/dados/cuda_execucoes.csv](../testes/dados/cuda_execucoes.csv) e do ambiente documentado em [testes/dados/cuda_ambiente.txt](../testes/dados/cuda_ambiente.txt), confrontando a implementação CUDA ([cuda/monte_carlo_cuda.cu](../cuda/monte_carlo_cuda.cu)) com as versões **Serial** e **MPI** medidas na **mesma máquina** (`Intel Core i5-13420H`, `15 GiB RAM`, `Ubuntu 24.04.5 LTS` sob `WSL2`).

Todos os valores médios, desvios-padrão amostrais (`DP`, com $n-1$), coeficientes de variação (`CV`), vazões e speedups foram recalculados diretamente a partir dos tempos individuais de `cuda_execucoes.csv` pelo script [testes/gerar_graficos.py](../testes/gerar_graficos.py), que gera todos os gráficos em [testes/graficos/](../testes/graficos/).

---

## 1. Resumo Executivo e Veredito sobre a Hipótese

> **Hipótese investigada** ([docs/plano-cuda.md](plano-cuda.md)): *esse tipo de código tende a ter desempenho pior na GPU devido à lentidão de GPUs de consumo em `double` e aos custos fixos de inicialização, preparação e cópia de memória.*

**Veredito dos experimentos:** a hipótese é **refutada para cargas médias e grandes** e **confirmada apenas para cargas pequenas** (ou quando se inclui o aquecimento de contexto CUDA em execuções curtas):

1. **Na janela de cálculo (Fase 3 — comparação equivalente ao Serial e MPI):**
   - A GPU **supera o Serial em todas as cargas** (`2,78×` em `1M` até **`61,63×`** em `1B` com `double`, e **`120,91×`** em `1B` com `mista`).
   - Frente ao **MPI com 8 processos**, a GPU perde apenas em **`1M`** (`2,26 ms` vs. `1,58 ms`, ou `0,70×`), mas já vence em **`10M`** (`3,11×` em `double`; `3,77×` em `mista`) e atinge **`12,26×` (`double`)** e **`24,06×` (`mista`)** em `1B`.
2. **No tempo total de ponta a ponta (incluindo aquecimento ~115–150 ms e preparação ~4–7 ms):**
   - Em **`1M` e `10M`**, os custos fixos dominam (mais de 97% do tempo) e a GPU é **muito mais lenta** que a CPU (`21×–23×` mais lenta que o Serial em `1M`; `84×–91×` mais lenta que o MPI `P=8`).
   - O **ponto de virada (crossover)** ocorre em torno de **`25M–30M` calls** contra o Serial e **`~100M` calls** contra o MPI `P=8`.
   - Em **`1B`**, mesmo pagando todo o aquecimento e preparação, a GPU ainda é **`24,78×` (`double`)** e **`37,06×` (`mista`)** mais rápida que o Serial, e **`4,93×` (`double`)** a **`7,38×` (`mista`)** mais rápida que o MPI `P=8`.
3. **Precisão `double` vs. `mista` (`float` + somas em `double`):**
   - A versão `mista` entrega os **mesmos resultados numéricos em 6 casas decimais** (todos dentro de `1,11σ` de $\pi/4$), sendo **`1,96×` a `2,25×` mais rápida** que `double` em cargas `≥ 100M` (vazão de até **18,84 bilhões de `calls/s`** contra **9,60 bilhões de `calls/s`** em `double`).

---

## 2. Configuração Experimental e Ambiente de Execução

### 2.1 Hardware e Software (mesma máquina do estudo Serial/MPI)

| Componente | Especificação |
| --- | --- |
| **GPU** | NVIDIA GeForce **RTX 4050 Laptop GPU** (6141 MiB VRAM, Compute Capability `8.9` — Ada Lovelace) |
| **Driver NVIDIA / CUDA** | Driver `595.79` · `nvcc` Release `12.0` (`V12.0.140`) |
| **CPU** | 13th Gen Intel Core i5-13420H (`x86_64`, 6 cores / 12 threads reportados no WSL2, L3 12 MiB) |
| **Memória RAM** | 15 GiB RAM + 4 GiB swap |
| **Sistema Operacional** | Ubuntu 24.04.5 LTS (Noble Numbat) sobre WSL2 (kernel `6.6.87.2-microsoft-standard-WSL2`) |
| **Compilação CUDA (`double`)** | `nvcc -O2 cuda/monte_carlo_cuda.cu -o monte_carlo_cuda -lm` |
| **Compilação CUDA (`mista`)** | `nvcc -O2 -DUSE_FLOAT cuda/monte_carlo_cuda.cu -o monte_carlo_cuda_float -lm` |
| **Commit Git** | `68122350d9c0298b6bc373924c85d06c0aff598d` (branch `main`) |

### 2.2 Parâmetros do Algoritmo e Regiões Cronometradas

- **Integral avaliada:** $\int_0^1 \frac{1}{1+x^2}\,dx = \frac{\pi}{4} \approx 0{,}7853981634$.
- **Grid CUDA:** `BLOCOS = 1024`, `THREADS_POR_BLOCO = 256` (**`262.144` threads** simultâneas).
- **Gerador aleatório:** `curandStatePhilox4_32_10_t` (Philox) com `SEMENTE = 42` e sequência por `id` da thread (`curand_init(42, id, 0, ...)`).
- **Cargas (`calls`):** `1M`, `10M`, `100M`, `500M` e `1B`, com **5 repetições** por configuração (`n = 5`).
- **Relógio:** `clock_gettime(CLOCK_MONOTONIC)` medindo três fases sequenciais:
  1. **Fase 1 — Aquecimento:** `cudaFree(0)` (criação do contexto CUDA; análogo ao `MPI_Init`).
  2. **Fase 2 — Preparação:** `cudaMalloc` + `kernel_init` (`curand_init`; análogo à preparação do gerador/sementes).
  3. **Fase 3 — Cálculo:** `kernel_calculo` + `cudaDeviceSynchronize` + `cudaMemcpy` (GPU→CPU de `2 × 262.144` `double`s ≈ `4 MiB`) + soma final, média e $\sigma$ na CPU. **Janela comparada diretamente com Serial e MPI.**

---

## 3. Tempo Médio de Cálculo (Fase 3) e Erro das Medições (`±1 DP`)

Nas tabelas abaixo, **todo tempo médio é acompanhado pelo desvio-padrão amostral (`± DP`, com $n = 5$ repetições)**, além do coeficiente de variação (`CV`), mediana e amplitude (`Mín..Máx`), evidenciando a dispersão real das medições.

### 3.1 CUDA `double` (comparação principal)

| Calls | Tempo de Cálculo — Média ± DP (s) | CV (%) | Mediana (s) | Mín .. Máx (s) | Vazão (M calls/s) |
| ---: | ---: | ---: | ---: | :---: | ---: |
| 1.000.000 | **0,002256 ± 0,000070** | 3,09 % | 0,002279 | 0,002150 .. 0,002338 | 443,2 |
| 10.000.000 | **0,004285 ± 0,001438** | 33,57 % | 0,003700 | 0,003261 .. 0,006819 | 2.333,6 |
| 100.000.000 | **0,015516 ± 0,001386** | 8,93 % | 0,014842 | 0,014670 .. 0,017938 | 6.444,9 |
| 500.000.000 | **0,063255 ± 0,002092** | 3,31 % | 0,064049 | 0,059585 .. 0,064844 | 7.904,6 |
| 1.000.000.000 | **0,104169 ± 0,005908** | 5,67 % | 0,102258 | 0,100645 .. 0,114616 | 9.599,8 |

### 3.2 CUDA `mista` (`float` no sorteio e em `f(x)`, somas em `double`)

| Calls | Tempo de Cálculo — Média ± DP (s) | CV (%) | Mediana (s) | Mín .. Máx (s) | Vazão (M calls/s) | Ganho vs. `double` |
| ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| 1.000.000 | **0,002365 ± 0,000496** | 20,95 % | 0,002205 | 0,001927 .. 0,003219 | 422,8 | 0,95× |
| 10.000.000 | **0,003536 ± 0,000945** | 26,73 % | 0,003144 | 0,002771 .. 0,005132 | 2.828,2 | 1,21× |
| 100.000.000 | **0,007272 ± 0,000124** | 1,70 % | 0,007264 | 0,007107 .. 0,007397 | 13.750,6 | **2,13×** |
| 500.000.000 | **0,028053 ± 0,000208** | 0,74 % | 0,028070 | 0,027709 .. 0,028230 | 17.823,3 | **2,25×** |
| 1.000.000.000 | **0,053093 ± 0,000568** | 1,07 % | 0,052948 | 0,052584 .. 0,054071 | 18.835,0 | **1,96×** |

![Tempo médio de cálculo CUDA com barras de erro](../testes/graficos/1_tempo_calculo_cuda_erro.png)

### 3.3 O que os dados revelam sobre o cálculo na GPU

1. **Dois regimes claros de comportamento (`T_calc(N) ≈ T_fixo + a·N`):**
   - Entre **`1M` e `10M`**, multiplicar `calls` por `10×` aumenta o tempo em apenas **`1,90×` (`double`)** e **`1,49×` (`mista`)**. Isso mostra que, com `262.144` threads, cada thread processa apenas `~4` pontos em `1M` e `~38` pontos em `10M`; o tempo da Fase 3 é dominado pelo **custo fixo interno** de lançamento do kernel, transferência `cudaMemcpy` (`4 MiB` GPU→CPU) e soma sequencial na CPU (`~2,2–2,4 ms`).
   - Entre **`100M` e `1B`**, o tempo passa a escalar quase linearmente com $N$ (`100M→500M`: `4,08×` em `double`, `3,86×` em `mista`; `500M→1B`: `1,65×` e `1,89×`), aproximando-se da taxa assintótica de **~10,2 bi `calls/s`** (`0,098 ns/call`) em `double` e **~19,7 bi `calls/s`** (`0,051 ns/call`) em `mista`.
2. **Por que `mista` é ~2× mais rápida que `double` (e não 64×)?**
   - Embora a RTX 4050 (Ada Lovelace) tenha razão teórica FP64:FP32 de `1:64`, na versão `mista` as acumulações `s_f += y` e `s_f2 += y * y` **continuam sendo feitas em `double`** dentro do laço (2 instruções FP64 por ponto para evitar perda de precisão na soma de bilhões de termos).
   - Além disso, o gerador Philox executa aritmética inteira pesada (`INT32`) em ambas as versões e há o custo fixo de cópia/soma na CPU. Assim, trocar o sorteio e a divisão `1 / (1 + x²)` de `double` para `float` elimina a custosa divisão FP64 (`ddiv`), cortando o tempo de cálculo praticamente pela metade (`1,96×–2,25×`), sem degradar a precisão da estimativa.

---

## 4. Decomposição do Tempo por Fase (`Aquecimento`, `Preparação` e `Cálculo`)

Todas as fases são apresentadas com **média ± DP (`n = 5`)**:

| Precisão | Calls | Aquecimento (s) | Preparação (s) | Cálculo (s) | Prep + Calc (s) | **Total — Média ± DP (s)** | % Cálculo no Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `double` | 1M | 0,137122 ± 0,027302 | 0,005323 ± 0,002653 | 0,002256 ± 0,000070 | 0,007579 ± 0,002646 | **0,144701 ± 0,029698** | 1,6 % |
| `double` | 10M | 0,139684 ± 0,010829 | 0,005317 ± 0,001588 | 0,004285 ± 0,001438 | 0,009603 ± 0,002111 | **0,149287 ± 0,010318** | 2,9 % |
| `double` | 100M | 0,129853 ± 0,013218 | 0,004780 ± 0,001244 | 0,015516 ± 0,001386 | 0,020296 ± 0,001890 | **0,150150 ± 0,013983** | 10,3 % |
| `double` | 500M | 0,145025 ± 0,014814 | 0,006733 ± 0,003360 | 0,063255 ± 0,002092 | 0,069988 ± 0,003200 | **0,215013 ± 0,016093** | 29,4 % |
| `double` | 1B | 0,150015 ± 0,012499 | 0,004921 ± 0,001319 | 0,104169 ± 0,005908 | 0,109090 ± 0,007211 | **0,259104 ± 0,018563** | 40,2 % |
| `mista` | 1M | 0,126642 ± 0,013331 | 0,004496 ± 0,000580 | 0,002365 ± 0,000496 | 0,006861 ± 0,000766 | **0,133503 ± 0,013461** | 1,8 % |
| `mista` | 10M | 0,116853 ± 0,004542 | 0,004934 ± 0,001295 | 0,003536 ± 0,000945 | 0,008469 ± 0,002070 | **0,125323 ± 0,004954** | 2,8 % |
| `mista` | 100M | 0,116270 ± 0,007190 | 0,004094 ± 0,000403 | 0,007272 ± 0,000124 | 0,011366 ± 0,000362 | **0,127637 ± 0,007121** | 5,7 % |
| `mista` | 500M | 0,122245 ± 0,011851 | 0,003878 ± 0,000112 | 0,028053 ± 0,000208 | 0,031931 ± 0,000248 | **0,154176 ± 0,011668** | 18,2 % |
| `mista` | 1B | 0,114893 ± 0,003882 | 0,005212 ± 0,002028 | 0,053093 ± 0,000568 | 0,058305 ± 0,001754 | **0,173198 ± 0,004461** | 30,7 % |

![Decomposição do tempo total por fase na GPU](../testes/graficos/2_decomposicao_fases_cuda.png)

### Principais achados da decomposição por fase

- **O aquecimento (`cudaFree(0)`) é o grande custo fixo da GPU:** consome entre **115 ms e 150 ms** independentemente de `calls` (com `DP` de `4–27 ms`), representando **94,8%–95,0%** do tempo total em `1M` e ainda **57,9% (`double`)** a **66,3% (`mista`)** em `1B`. Em aplicações reais de longa duração (múltiplos lançamentos no mesmo processo), esse custo é pago **uma única vez**.
- **A escolha do gerador Philox funcionou muito bem:** a Fase 2 (`cudaMalloc` + `curand_init` para `262.144` threads) custou apenas **`3,9–6,7 ms`** em todas as cargas — confirmando a decisão arquitetural registrada em [cuda/monte_carlo_cuda.cu](../cuda/monte_carlo_cuda.cu#L20-L25) (evitando o salto $2^{67}\cdot\text{id}$ do XORWOW).
- **Diferença de aquecimento entre `double` (~130–150 ms) e `mista` (~115–127 ms):** como as duas precisões foram executadas em invocações separadas (com `double` rodando antes ou em estado térmico/driver distinto), o aquecimento variou ~15–20 ms entre baterias — fator externo ao kernel.

---

## 5. Comparativo Direto: Serial vs. MPI vs. CUDA

Como as medições de Serial e MPI (do seminário anterior) e as de CUDA rodaram no **mesmo hardware e sistema operacional** (`i5-13420H` + `Ubuntu 24.04.5 LTS / WSL2`), comparamos as três abordagens lado a lado.

### 5.1 Tempo Médio ± DP (s) — Janela de Cálculo Equivalente

| Calls | Serial (CPU, GSL) | MPI `P=1` | MPI `P=4` | MPI `P=8` | **CUDA `double` (Cálc)** | **CUDA `mista` (Cálc)** |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1M | 0,006280 ± 0,000059 | 0,006645 ± 0,000385 | 0,002904 ± 0,001587 | **0,001582 ± 0,000591** | 0,002256 ± 0,000070 | 0,002365 ± 0,000496 |
| 10M | 0,064521 ± 0,001303 | 0,063533 ± 0,000952 | 0,020197 ± 0,000952 | 0,013320 ± 0,001365 | 0,004285 ± 0,001438 | **0,003536 ± 0,000945** |
| 100M | 0,663115 ± 0,008195 | 0,653425 ± 0,001529 | 0,178565 ± 0,009790 | 0,128375 ± 0,009408 | 0,015516 ± 0,001386 | **0,007272 ± 0,000124** |
| 500M | 3,207982 ± 0,030371 | 3,277815 ± 0,017237 | 0,904262 ± 0,033418 | 0,642362 ± 0,017514 | 0,063255 ± 0,002092 | **0,028053 ± 0,000208** |
| 1B | 6,419437 ± 0,066981 | 6,544050 ± 0,079136 | 1,844999 ± 0,048156 | 1,277570 ± 0,020678 | 0,104169 ± 0,005908 | **0,053093 ± 0,000568** |

### 5.2 Speedup da Versão CUDA (Cálculo e Tempo Total)

| Calls | `double` (Cálc) vs. Serial | `mista` (Cálc) vs. Serial | `double` (Cálc) vs. MPI `P=8` | `mista` (Cálc) vs. MPI `P=8` | `double` (**Total**) vs. Serial | `mista` (**Total**) vs. Serial | `double` (**Total**) vs. MPI `P=8` | `mista` (**Total**) vs. MPI `P=8` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1M | 2,78× | 2,66× | **0,70×** | **0,67×** | **0,04×** | **0,05×** | **0,01×** | **0,01×** |
| 10M | 15,06× | 18,25× | 3,11× | 3,77× | **0,43×** | **0,51×** | **0,09×** | **0,11×** |
| 100M | 42,74× | 91,18× | 8,27× | 17,65× | 4,42× | 5,20× | **0,85×** | 1,01× |
| 500M | 50,72× | 114,35× | 10,16× | 22,90× | 14,92× | 20,81× | 2,99× | 4,17× |
| 1B | **61,63×** | **120,91×** | **12,26×** | **24,06×** | **24,78×** | **37,06×** | **4,93×** | **7,38×** |

*(Valores em negrito abaixo de `1,00×` indicam onde a CPU venceu a GPU.)*

![Comparativo Serial vs MPI vs CUDA com barras de erro](../testes/graficos/3_comparativo_serial_mpi_cuda.png)

![Speedup e Vazão CPU vs GPU](../testes/graficos/4_speedup_vazao_comparativo.png)

### Síntese da comparação CPU vs. GPU

- **Por que a GPU vence com folga em cargas grandes:** a integração Monte Carlo PLAIN é *embarrassingly parallel* (sem dependência entre pontos nem divergência de fluxo dentro dos warps). Mesmo usando `double`, a RTX 4050 com `262.144` threads sustenta **9,6 bilhões de `calls/s`** (contra `783 M calls/s` no MPI `P=8` e `156 M calls/s` no Serial), reduzindo `1B` de **6,42 s (Serial)** e **1,28 s (MPI P=8)** para **0,104 s (`double`)** e **0,053 s (`mista`)**.
- **Quando a CPU ainda é melhor:** em execuções únicas e pequenas (`1M` a `10M`), inicializar o contexto CUDA (`~130 ms`) custa ordens de grandeza a mais do que o próprio cálculo na CPU (`6 ms` a `65 ms` no Serial; `1,6 ms` a `13 ms` no MPI `P=8`). Mesmo considerando apenas a Fase 3, em `1M` o MPI `P=8` (`1,58 ms`) supera a GPU (`2,26 ms`) por não precisar copiar `4 MiB` via PCIe e somar `262.144` parciais na CPU.
- **Vazão e saturação:** enquanto Serial (~156 M/s) e MPI `P=8` (~783 M/s) mantêm vazão quase plana em todas as cargas, a GPU sobe continuamente de ~430 M/s (`1M`) até saturar perto de **9,6 G/s (`double`)** e **18,8 G/s (`mista`)** em `1B`, confirmando que a placa precisa de centenas de milhões de pontos para amortizar custos fixos e atingir sua eficiência máxima.

---

## 6. Variabilidade das Medições, Jitter (WSL2) e Outliers

![Variabilidade CV e dispersão das 5 repetições](../testes/graficos/5_variabilidade_cv_repeticoes.png)

A inspeção das 50 execuções individuais mostra onde ocorreu maior dispersão e explica os picos de `DP` e `CV`:

- **Cargas pequenas (`1M` e `10M`) sofrem com jitter do ambiente (WSL2 + escalonador Windows + GPU de notebook):**
  - Em **`double 10M`** (`CV = 33,57 %`), quatro repetições ficaram entre `3,26 ms` e `3,96 ms` (mediana `3,70 ms`), mas a **repetição 3** saltou para **`6,819 ms`** (`+84 %` acima da mediana). Sem esse outlier, a média cairia para `3,65 ms ± 0,29 ms` (`CV = 7,9 %`).
  - Em **`mista 10M`** (`CV = 26,73 %`), a **repetição 4** saltou para **`5,132 ms`** (`+63 %` acima da mediana de `3,144 ms`).
  - Em **`mista 1M`** (`CV = 20,95 %`), a **repetição 5** foi para **`3,219 ms`** (`+46 %` acima da mediana de `2,205 ms`).
- **Cargas grandes (`100M` a `1B`) são muito estáveis, especialmente em `mista`:**
  - `CUDA mista` manteve **`CV ≤ 1,70 %`** em `100M` (`1,70 %`), `500M` (`0,74 %`) e `1B` (`1,07 %`) — barras de erro quase imperceptíveis.
  - `CUDA double` teve ligeira elevação de `CV` em `100M` (`8,93 %`, puxado pela rep 2: `17,938 ms` vs. mediana `14,842 ms`) e em `1B` (`5,67 %`, puxado pela **rep 1: `114,616 ms`** vs. `100,6–102,6 ms` nas reps 2–5, comportamento compatível com ajuste inicial de *boost clock* / gerenciamento de energia da GPU de notebook).

---

## 7. Correção Numérica e Convergência Estatística ($\sigma$ vs. `DP`)

> **Distinção metodológica importante:** `DP(s)` (barras de erro nos gráficos de tempo) mede a **variação do tempo de execução** entre as 5 repetições; já $\sigma$ (`sigma`) mede o **erro-padrão estatístico da integral de Monte Carlo**, que cai como $1/\sqrt{N}$.

| Calls | `result` (`double` e `mista`) | `sigma` (CUDA) | `sigma` (Serial/MPI) | Erro absoluto ($|\text{result}-\pi/4|$) | Erro / $\sigma$ | Status |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1.000.000 | 0,785314 | 0,000161 | 0,000161 | 0,000084 | **0,52 σ** | OK |
| 10.000.000 | 0,785413 | 0,000051 | 0,000051 | 0,000015 | **0,29 σ** | OK |
| 100.000.000 | 0,785416 | 0,000016 | 0,000016 | 0,000018 | **1,11 σ** | OK |
| 500.000.000 | 0,785392 | 0,000007 | 0,000007 | 0,000006 | **0,88 σ** | OK |
| 1.000.000.000 | 0,785394 | 0,000005 | 0,000005 | 0,000004 | **0,83 σ** | OK |

![Precisão numérica e convergência de sigma](../testes/graficos/6_precisao_numerica_sigma.png)

### Observações numéricas

1. **100 % das 50 execuções passaram na validação:** todas as estimativas ficaram abaixo de **`1,12σ`** do valor exato $\pi/4$ (muito abaixo do limite de `3σ`), e os resultados são perfeitamente reprodutíveis entre as 5 repetições (semente fixa `42`).
2. **Aderência exata à teoria ($\sigma \propto 1/\sqrt{N}$):** os valores de $\sigma$ da GPU coincidem exatamente com os da GSL (Serial e MPI) e com a curva teórica $\sigma_{\text{teo}} = \sqrt{\operatorname{Var}(f)/N} \approx 0{,}16078 / \sqrt{N}$.
3. **Por que `double` e `mista` produziram exatamente os mesmos 6 dígitos em `result` e `sigma`?**
   - Na biblioteca cuRAND para `curandStatePhilox4_32_10_t`, tanto `curand_uniform` quanto `curand_uniform_double` consomem a mesma sequência de inteiros de 32 bits do Philox, diferenciando-se na precisão da representação em ponto flutuante. Como as somas acumuladas `s_f` e `s_f2` em [cuda/monte_carlo_cuda.cu](../cuda/monte_carlo_cuda.cu#L72-L77) usam **`double`** em ambas as variantes, não há perda catastrófica de precisão na acumulação de até 1 bilhão de pontos — validando a escolha da arquitetura mista!

---

## 8. Qualidade dos Dados e Ressalvas Metodológicas

Para transparência científica na apresentação do seminário, registram-se quatro ressalvas identificadas na auditoria de [testes/dados/cuda_execucoes.csv](../testes/dados/cuda_execucoes.csv):

1. **Coluna `vazao_calculo_mcalls_s` distorcida no CSV bruto:** ao editar/concatenar `cuda_execucoes.csv` no Excel em localidade `pt-BR`, números com 3 casas decimais separados por ponto (ex.: `453.515`) foram interpretados como separador de milhar (`453515`). Todas as demais colunas de tempo (`6` casas decimais) e resultados permaneceram íntegras (verificado: `|prep_calc - (prep+calc)| ≤ 1,4×10⁻¹⁷ s` e `|total - (aq+prep+calc)| ≤ 5,6×10⁻¹⁷ s`). Nesta análise e nos gráficos, a vazão foi **recalculada diretamente** como `(calls / 1e6) / tempo_calculo_s`.
2. **Concatenação de duas execuções separadas (`mista` e `double`):** o arquivo reúne os dois blocos (`mista` nas linhas 2–26 e `double` nas linhas 29–53, separados por uma linha em branco e cabeçalho repetido), enquanto `cuda_resumo.csv` e `cuda_ambiente.txt` preservam apenas a última rodada (`mista`). O script [testes/gerar_graficos.py](../testes/gerar_graficos.py) trata essa estrutura automaticamente e recalcula o resumo completo das duas precisões.
3. **Sessões temporais distintas entre CPU (Serial/MPI) e GPU (CUDA):** embora o hardware e o SO sejam idênticos (`i5-13420H`, `15 GiB`, `Ubuntu 24.04.5 LTS / WSL2`), os dados de Serial/MPI vieram da sessão do seminário anterior. As diferenças de ordem de grandeza observadas (`12×–121×`) estão muito além de qualquer variação entre sessões; ainda assim, comparações finas em `1M` devem ser interpretadas com cautela.
4. **Efeito de redução na CPU e arquitetura de notebook:** `monte_carlo_cuda.cu` copia `262.144` pares de `double` para a CPU e faz a soma final sequencialmente. Uma redução parcial por bloco em memória compartilhada na GPU reduziria ainda mais o custo fixo de `~2 ms` em cargas pequenas. Além disso, o uso de `n = 5` repetições em notebook sobre WSL2 está sujeito a variações ocasionais de *boost* e escalonamento (como visto em `10M`).

---

## 9. Conclusões Principais

1. **A GPU acelerou drasticamente a integração de Monte Carlo para cargas médias e grandes**, refutando a hipótese inicial na janela de cálculo: na RTX 4050, `CUDA double` atingiu **`61,6×` sobre o Serial** e **`12,3×` sobre o MPI `P=8`** em `1B` calls (`0,104 s` vs. `6,42 s` e `1,28 s`).
2. **A hipótese só se sustenta em cargas pequenas (`1M`–`10M`)**, sobretudo quando o **tempo de aquecimento do contexto CUDA (`~120–150 ms`)** entra na conta: abaixo de `~25M–30M` calls o Serial vence o tempo total da GPU, e abaixo de `~100M` calls o MPI `P=8` vence o tempo total da GPU.
3. **A estratégia de precisão mista (`float` + somas em `double`) mostrou excelente custo-benefício:** dobrou o desempenho em cargas grandes (**`120,9×` sobre o Serial**, **`24,1×` sobre MPI `P=8`** e **18,84 bilhões de `calls/s`** em `1B`) mantendo **exatamente a mesma precisão numérica** (`< 1,12σ`) da versão totalmente em `double`.
4. **Todos os critérios de validação numérica foram atendidos**, com convergência exata de $\sigma \propto 1/\sqrt{N}$ idêntica às implementações em CPU (GSL).
