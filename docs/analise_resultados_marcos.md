# Análise Comparativa dos Resultados — Serial, MPI, OpenMP (GSL) e CUDA

Análise consolidada da bateria experimental executada em **07/12/2026** na **mesma máquina e na mesma sessão**, a partir dos arquivos em [testes/dados/marcos/](../testes/dados/marcos/) (`ambiente.txt`, `cuda_ambiente.txt`, `serial_execucoes.csv`, `mpi_execucoes.csv`, `openmp_execucoes.csv` e `cuda_execucoes.csv`).

Todas as quatro versões resolvem a integração de Monte Carlo simples (**PLAIN**) de $f(x) = \frac{1}{1+x^2}$ em $[0, 1]$ (valor exato $\pi/4 \approx 0{,}7853981634$), com **$5$ repetições** por configuração para $n \in \{1\text{M},\, 10\text{M},\, 100\text{M},\, 500\text{M},\, 1\text{B}\}$, totalizando **350 execuções individuais**.

---

## 1. Ambiente Experimental e Padronização do Gerador

| Componente | Especificação registrada ([ambiente.txt](../testes/dados/marcos/ambiente.txt)) |
| --- | --- |
| **CPU** | `Intel Core i5-13420H` (`x86_64`, 6 cores / 12 threads lógicos no WSL2, L3 `12 MiB`) |
| **GPU** | `NVIDIA GeForce RTX 4050 Laptop GPU` (`6141 MiB` VRAM, Ada Lovelace `sm_89`, Driver `595.79`) |
| **Memória / SO** | `15 GiB RAM` · `Ubuntu 24.04.5 LTS` sobre WSL2 (`6.6.87.2-microsoft-standard-WSL2`) |
| **Compiladores / Libs** | `gcc 13.3.0` (`-O2`), `Open MPI 4.1.6`, `GSL 2.7.1`, `nvcc 12.0` (`-O2`) |
| **Geradores aleatórios** | **Serial, MPI e OpenMP:** `gsl_rng_default` (`mt19937` da GSL) · **CUDA:** `cuRAND Philox4_32_10` |
| **Sementes** | Serial: `0` (padrão GSL) · MPI: `42 + rank` · OpenMP: `42 + id` · CUDA: `SEMENTE = 42` + `id` |

> **Avanço metodológico importante desta coleta:** diferentemente de comparações com geradores distintos na CPU, **OpenMP agora utiliza o mesmo `mt19937` da GSL e a mesma regra de sementes (`42 + id`) do MPI (`42 + rank`)**, avaliando exatamente os **mesmos pontos aleatórios** para $T = P \in \{1, 4, 8\}$ (e alocando cada `gsl_rng` dentro da própria thread na fase de preparação para evitar *false sharing*).

---

## 2. Síntese Geral — Comparando Todos os Resultados Obtidos

### 2.1 Tabela consolidada — Janela de cálculo equivalente (Média ± DP em segundos, $n = 5$)

| $n$ (`calls`) | Serial (`GSL`) | MPI `P=8` (`GSL`) | OpenMP `T=1` (`double`, GSL) | OpenMP `T=8` (`double`, GSL) | OpenMP `T=12` (`double`, GSL) | CUDA `double` (Fase 3) | CUDA `mista` (Fase 3) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1M** | `0,007274 ± 0,001439` | `0,001419 ± 0,000605` | `0,002761 ± 0,000020` | **`0,000901 ± 0,000058`** | `0,004489 ± 0,002638` | `0,003063 ± 0,000436` | `0,002531 ± 0,000077` |
| **10M** | `0,063251 ± 0,000605` | `0,015121 ± 0,003161` | `0,027899 ± 0,000450` | `0,009685 ± 0,001420` | `0,013579 ± 0,004482` | `0,004262 ± 0,000387` | **`0,003257 ± 0,000102`** |
| **100M** | `0,859634 ± 0,516121`\* | `0,121557 ± 0,007119` | `0,280424 ± 0,007548` | `0,072747 ± 0,002614` | `0,072642 ± 0,003688` | `0,017363 ± 0,000234` | **`0,008162 ± 0,000254`** |
| **500M** | `3,146004 ± 0,012686` | `0,550711 ± 0,012341` | `1,380057 ± 0,017333` | `0,341860 ± 0,020003` | `0,326827 ± 0,013189` | `0,071157 ± 0,003034` | **`0,030218 ± 0,000754`** |
| **1B** | `6,526595 ± 0,626172`\* | `1,107458 ± 0,013138` | `2,739774 ± 0,028424` | `0,684235 ± 0,010281` | `0,640818 ± 0,030268` | `0,114766 ± 0,012505` | **`0,047367 ± 0,002056`** |

*\*Nota sobre outliers do Serial:* em `100M` (rep 3 = `1,783 s`, mediana = `0,628 s`, `CV = 60,0%`) e `1B` (rep 5 = `7,647 s`, mediana = `6,256 s`, `CV = 9,6%`), houve picos pontuais de preempção do SO/WSL2. Mesmo usando a mediana (`6,256 s`), todos os padrões comparativos permanecem idênticos.

![Visão Geral — Serial, MPI, OpenMP e CUDA](../testes/graficos/marcos/4_visao_geral_todas_versoes.png)

### 2.2 O que foi possível observar ao comparar todas as versões

1. **Validação estatística unânime (`350/350 OK`):**
   - **Serial (`25/25`):** erros entre `0,09σ` e `1,45σ`.
   - **MPI (`75/75`):** erros entre `0,16σ` e `1,74σ`.
   - **OpenMP (`200/200`):** erros entre `0,14σ` e `2,08σ`.
   - **CUDA (`50/50`):** erros entre `0,28σ` e `1,11σ`.
   - Para o mesmo número de fluxos (`1`, `4` e `8`), **OpenMP e MPI produziram exatamente a mesma estimativa numérica** (ex.: em `1B`, `P/T = 8` → `0,785402`; `P/T = 4` → `0,785405`; `P/T = 1` → `0,785403`), confirmando equivalência matemática estrita entre ambas.
2. **Por que OpenMP (com GSL) ainda é `1,6×` a `2,3×` mais rápido que MPI/Serial usando o mesmo `mt19937`:**
   - Em `1B`, `OpenMP T=1` (`2,740 s`) é **`2,28×` mais rápido** que `MPI P=1` (`6,259 s`) e **`2,38×`** que `Serial` (`6,527 s`); `OpenMP T=8` (`0,684 s`) supera `MPI P=8` (`1,107 s`) em **`1,62×`**, e `OpenMP T=12` (`0,641 s`) supera `MPI P=8` em **`1,73×`** e o `Serial` em **`10,18×`**.
   - **Explicação técnica:** embora os três usem `gsl_rng_uniform` (`mt19937`), `Serial` e `MPI` chamam `gsl_monte_plain_integrate`, que introduz indireção por ponteiro de função a cada ponto, laço genérico de dimensão e atualização *online* da variância (Welford, com divisão por amostra). O OpenMP mantém o mesmo `gsl_rng_uniform`, mas avalia `f(x)` *inline* e acumula `s_f` e `s_f2` diretamente, reduzindo o custo por amostra em mais da metade.
3. **Escalabilidade em CPU (`MPI` e `OpenMP`):**
   - **MPI (`1B`):** `P=1` (`6,259 s`) → `P=4` (`1,642 s`, **`3,81×`**) → `P=8` (`1,107 s`, **`5,65×`** vs. `P=1`, **`5,89×`** vs. `Serial`).
   - **OpenMP `double` (`1B`):** `T=1` (`2,740 s`) → `T=4` (`0,723 s`, **`3,79×`**) → `T=8` (`0,684 s`, **`4,00×`**) → `T=12` (`0,641 s`, **`4,28×`** vs. `T=1`). A curva satura após `T=4` pela arquitetura híbrida do `i5-13420H` (núcleos de desempenho + eficiência/SMT), e em cargas pequenas (`1M` e `10M`) o uso de `12` threads adiciona custo de criação/sincronização do *pool* (`aquecimento ≈ 13–17 ms`), tornando `T=4` e `T=8` melhores até `10M`.
4. **Efeito oposto da precisão `mista` (`-DUSE_FLOAT`) na CPU vs. na GPU:**
   - Na **GPU (CUDA)**, `mista` acelera o cálculo em **`2,42×`** em `1B` (`114,8 ms → 47,4 ms`, alcançando **`21.112 M calls/s`** e **`137,8×`** vs. Serial), pois substitui a divisão FP64 (`ddiv`) — gargalo das GPUs de consumo — por FP32, mantendo as somas em `double`.
   - Na **CPU (OpenMP)**, `mista` é **`4,9%` a `12,3%` mais lenta** que `double` em `1B` (`T=1`: `2,955 s` vs. `2,740 s`; `T=12`: `0,672 s` vs. `0,641 s`), pois `gsl_rng_uniform()` continua gerando `double` e a conversão explícita para `float` (e de volta para `double` nas somas) só acrescenta instruções extras sem aliviar o custo do `mt19937`.

---

## 3. Comparação Dedicada: OpenMP × CUDA ($T \times n$)

Nesta seção, todos os gráficos exibem **exclusivamente OpenMP e CUDA**, permitindo leitura limpa dos pontos de virada (*crossovers*), da dispersão temporal (`±1 DP`) e da precisão numérica ($\sigma$ e $|I - \pi/4|/\sigma$).

### 3.1 Tabela comparativa direta — OpenMP (melhor $T$) × CUDA (`double` e `mista`)

| $n$ (`calls`) | Melhor OpenMP — Cálculo (s) | CUDA `double` — Cálculo (s) | Ganho CUDA `double` | CUDA `mista` — Cálculo (s) | Ganho CUDA `mista` | Melhor OpenMP — Total (s) | CUDA `double` — Total (s) | CUDA `mista` — Total (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1M** | `0,000901 ± 0,000058` (`T=8`) | `0,003063 ± 0,000436` | `0,29×` *(OpenMP 3,4×)* | `0,002531 ± 0,000077` | `0,36×` *(OpenMP 2,8×)* | `0,002295 ± 0,002856` (`T=4`) | `0,158285 ± 0,022479` (`0,01×`) | `0,144188 ± 0,004244` (`0,02×`) |
| **10M** | `0,007500 ± 0,000682` (`T=4`) | `0,004262 ± 0,000387` | **`1,76×`** | `0,003257 ± 0,000102` | **`2,30×`** | `0,007774 ± 0,000668` (`T=4`) | `0,157068 ± 0,007773` (`0,05×`) | `0,163968 ± 0,012169` (`0,05×`) |
| **100M** | `0,072642 ± 0,003688` (`T=12`) | `0,017363 ± 0,000234` | **`4,18×`** | `0,008162 ± 0,000254` | **`8,90×`** | `0,074148 ± 0,003595` (`T=8`) | `0,178469 ± 0,028321` (`0,42×`) | `0,166122 ± 0,022716` (`0,45×`) |
| **500M** | `0,326827 ± 0,013189` (`T=12`) | `0,071157 ± 0,003034` | **`4,59×`** | `0,030218 ± 0,000754` | **`10,82×`** | `0,343588 ± 0,020565` (`T=8`) | `0,211457 ± 0,018230` (**`1,62×`**) | `0,164477 ± 0,014446` (**`2,09×`**) |
| **1B** | `0,640818 ± 0,030268` (`T=12`) | `0,114766 ± 0,012505` | **`5,58×`** | `0,047367 ± 0,002056` | **`13,53×`** | `0,658138 ± 0,032004` (`T=12`) | `0,272025 ± 0,015773` (**`2,42×`**) | `0,174124 ± 0,008454` (**`3,78×`**) |

### 3.2 Gráfico $T \times n$ — Janela de Cálculo (Fase 3, apenas OpenMP × CUDA)

![OpenMP vs CUDA — Cálculo T x n](../testes/graficos/marcos/1_openmp_vs_cuda_calculo_Txn.png)

- **Regime de carga pequena (`1M`):** o OpenMP (`T=4` e `T=8` em `~0,9 ms`) vence a GPU por **`2,8×` a `3,4×`**. Na GPU, `262.144` threads avaliam apenas `~4` pontos cada, de modo que o tempo da Fase 3 é dominado pelo custo fixo interno (`cudaMemcpy` de `4 MiB` + soma final na CPU ≈ `2,5–3,0 ms`).
- **Ponto de virada (*crossover*) rápido (`~4M–5M`):** entre `1M` e `10M` (`~3,6M` em `mista` e `~4,8M` em `double`), a GPU ultrapassa o melhor OpenMP; já em `10M`, CUDA é **`1,76×` (`double`)** e **`2,30×` (`mista`)** mais rápido.
- **Regime assintótico (`100M` a `1B`):** o tempo passa a escalar linearmente com $n$, e a diferença se amplia até **`5,58×` (`double`: `8.713 M/s` vs. `1.561 M/s`)** e **`13,53×` (`mista`: `21.112 M/s` vs. `1.561 M/s`)** em `1B`.

### 3.3 Gráfico $T \times n$ — Tempo Total Ponta a Ponta (apenas OpenMP × CUDA)

![OpenMP vs CUDA — Tempo Total T x n](../testes/graficos/marcos/2_openmp_vs_cuda_total_Txn.png)

- **Peso do aquecimento da GPU:** enquanto o OpenMP tem custo fixo baixo (`aquecimento` de `0,16 ms` em `T=4` a `~15 ms` em `T=12`; `preparação` de `0,1–6 ms`), o CUDA paga **`121–156 ms`** na criação do contexto (`cudaFree(0)`) + **`4,8–5,7 ms`** na alocação/inicialização do Philox.
- **Domínio do OpenMP até `100M`:** em execuções avulsas ponta a ponta, OpenMP vence amplamente em `1M` (`~69×`), `10M` (`~20×`) e `100M` (`~2,4×`).
- **Crossovers ponta a ponta (`~232M` e `~282M`):** a GPU ultrapassa o melhor OpenMP em torno de **`~232M`** (`mista`) e **`~282M`** (`double`). A partir de `500M`, mesmo pagando toda a criação de contexto, **CUDA vence claramente**: em `1B`, **`2,42×` (`double`: `0,272 s` vs. `0,658 s`)** e **`3,78×` (`mista`: `0,174 s` vs. `0,658 s`)**, com barras de erro completamente separadas.

---

## 4.  Conclusão Geral sobre a Hipótese do Seminário

Considerando a medição unificada na mesma máquina (`i5-13420H` + `RTX 4050`) e com o mesmo gerador GSL (`mt19937`) padronizado em todas as versões de CPU:

1. **A hipótese de desempenho pior na GPU é confirmada apenas em cargas pequenas (ou em execuções curtas ponta a ponta):** até `~4M–5M` amostras na janela de cálculo — e até `~230M–280M` quando se inclui a criação de contexto CUDA (`~121–156 ms`) — o **OpenMP vence a GPU**, chegando a ser `69×` mais rápido em `1M` total.
2. **Para cargas grandes, a hipótese é refutada mesmo frente ao OpenMP de 12 threads e mesmo em `double`:** em `1B` de amostras ($\sigma \approx 5{,}1 \times 10^{-6}$), **CUDA `double`** supera o melhor OpenMP em **`5,58×`** no cálculo (`2,42×` no tempo total), supera **MPI `P=8`** em **`9,65×`** e o **Serial** em **`56,87×`**.
3. **O impacto do FP64 limitado em GPU de consumo aparece claramente na comparação `double` vs. `mista`:** manter apenas as acumulações em `double` e mover sorteio/`f(x)` para `float` (`CUDA mista`) entrega mais **`2,42×`** sobre `CUDA double`, atingindo **`13,53×`** sobre OpenMP `T=12` (`3,78×` ponta a ponta) e **`137,79×`** sobre o Serial, com resultados numéricos idênticos até a 9ª casa decimal.
