# Análise Comparativa dos Resultados — Máquina Lucas (Serial, MPI, OpenMP e CUDA)

Análise consolidada da bateria experimental executada em **06/12/2026** na **mesma máquina e na mesma sessão** (`lucas`), a partir dos dados em [testes/dados/lucas/](../testes/dados/lucas/) (`ambiente.txt`, `cuda_ambiente.txt`, `serial_execucoes.csv`, `mpi_execucoes.csv`, `openmp_execucoes.csv` e `cuda_execucoes.csv`).

Todas as quatro versões resolvem a integração de Monte Carlo simples (**PLAIN**) de $f(x) = \frac{1}{1+x^2}$ em $[0, 1]$ (valor exato $\pi/4 \approx 0{,}7853981634$), com **$5$ repetições** por configuração para $n \in \{1\text{M},\, 10\text{M},\, 100\text{M},\, 500\text{M},\, 1\text{B}\}$, totalizando **350 execuções individuais**. Seguindo a regra metodológica do seminário ([docs/plano-cuda.md](plano-cuda.md)), todas as comparações desta análise são feitas exclusivamente entre medições obtidas dentro desta mesma máquina.

---

## 1. Ambiente Experimental (`lucas`)

| Componente | Especificação registrada ([ambiente.txt](../testes/dados/lucas/ambiente.txt)) |
| --- | --- |
| **CPU** | `Intel Core i7-8700 @ 3.20GHz` (`x86_64`, **6 cores físicos homogêneos** / 12 threads com Hyper-Threading, L3 `12 MiB`) |
| **GPU** | `NVIDIA GeForce GTX 1660` (`6144 MiB` VRAM, arquitetura **Turing `sm_75`**, `120 W`, Driver `610.88`) |
| **Memória / SO** | `7,7 GiB RAM` · `Ubuntu 26.04 LTS` sobre WSL2 (`6.18.33.2-microsoft-standard-WSL2`) |
| **Compiladores / Libs** | `gcc 15.2.0` (`-O2`), `Open MPI 5.0.10`, `GSL 2.8`, `nvcc 12.4` (`-O2`) |
| **Geradores aleatórios** | **Serial, MPI e OpenMP:** `gsl_rng_default` (`mt19937` da GSL) · **CUDA:** `cuRAND Philox4_32_10` |
| **Sementes** | Serial: `0` (padrão GSL) · MPI: `42 + rank` · OpenMP: `42 + id` · CUDA: `SEMENTE = 42` + `id` |

---

## 2. Síntese Geral — Comparando Todos os Resultados Obtidos

### 2.1 Tabela consolidada — Janela de cálculo equivalente (Média ± DP em segundos, $n = 5$)

| $n$ (`calls`) | Serial (`GSL`) | MPI `P=8` (`GSL`) | OpenMP `T=1` (`double`, GSL) | OpenMP `T=8` (`double`, GSL) | OpenMP `T=12` (`double`, GSL) | CUDA `double` (Fase 3) | CUDA `mista` (Fase 3) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1M** | `0,008931 ± 0,000106` | `0,002113 ± 0,000220` | `0,005515 ± 0,000085` | **`0,001376 ± 0,000043`** | `0,002420 ± 0,001735` | `0,002520 ± 0,000066` | `0,002468 ± 0,000077` |
| **10M** | `0,092335 ± 0,005392` | `0,020319 ± 0,002314` | `0,054327 ± 0,000292` | `0,013611 ± 0,001338` | `0,010032 ± 0,001183` | `0,004007 ± 0,000072` | **`0,003050 ± 0,000130`** |
| **100M** | `0,879967 ± 0,005177` | `0,185237 ± 0,015431` | `0,555031 ± 0,008919` | `0,118663 ± 0,006755` | `0,098833 ± 0,011338` | `0,020332 ± 0,001445` | **`0,009847 ± 0,000791`** |
| **500M** | `4,414601 ± 0,017833` | `0,874214 ± 0,026240` | `2,739463 ± 0,045394` | `0,534509 ± 0,016798` | `0,452240 ± 0,013351` | `0,080759 ± 0,003677` | **`0,033049 ± 0,000177`** |
| **1B** | `8,846264 ± 0,044182` | `1,652279 ± 0,024862` | `5,441670 ± 0,027010` | `1,051441 ± 0,038094` | `0,956144 ± 0,094239`\* | `0,142679 ± 0,005498` | **`0,058336 ± 0,000070`** |

*\*Nota sobre variabilidade:* os tempos desta máquina desktop são notavelmente estáveis (`Serial 1B` com `CV = 0,50%`; `CUDA mista 1B` com **`CV = 0,12%`**). Em `OpenMP T=12 1B`, a repetição 5 (`1,113 s`) elevou a média frente à mediana (`0,950 s`, `CV = 9,86%`), sem alterar nenhuma conclusão comparativa.

![Visão Geral — Máquina Lucas](../testes/graficos/lucas/4_visao_geral_todas_versoes.png)

### 2.2 Principais observações ao comparar todas as versões

1. **Validação estatística total (`350/350 OK`) e determinismo exato:**
   - **Serial (`25/25`):** erros entre `0,09σ` e `1,45σ`.
   - **MPI (`75/75`):** erros entre `0,16σ` e `1,74σ`.
   - **OpenMP (`200/200`):** erros entre `0,14σ` e `2,08σ`.
   - **CUDA (`50/50`):** erros entre `0,28σ` e `1,11σ`.
   - Para `1`, `4` e `8` fluxos, **OpenMP e MPI produzem exatamente as mesmas estimativas numéricas** por compartilharem o mesmo gerador `mt19937` da GSL com sementes `42 + id/rank`.
2. **Ganho do OpenMP sobre MPI e Serial com o mesmo `mt19937`:**
   - Em `1B`, `OpenMP T=1` (`5,442 s`, `184 M/s`) é **`1,63×` mais rápido** que `Serial` (`8,846 s`, `113 M/s`) e `MPI P=1` (`8,867 s`, `113 M/s`).
   - Em `8` fluxos, `OpenMP T=8` (`1,051 s`) supera `MPI P=8` (`1,652 s`) em **`1,57×`**; com `12` threads, `OpenMP T=12` (`0,956 s`) supera `MPI P=8` em **`1,73×`** e o `Serial` em **`9,25×`**.
   - A vantagem decorre de eliminar o overhead interno da rotina genérica `gsl_monte_plain_integrate` (chamada por ponteiro de função e atualização de variância online por amostra), mantendo o mesmo `gsl_rng_uniform`.
3. **Excelente escalabilidade da CPU homogênea (`i7-8700`, 6 cores / 12 threads):**
   - **MPI (`1B`):** `P=1` (`8,867 s`) → `P=4` (`2,649 s`, **`3,35×`**) → `P=8` (`1,652 s`, **`5,37×`** vs. `P=1`, **`5,35×`** vs. `Serial`).
   - **OpenMP `double` (`1B`):** `T=1` (`5,442 s`) → `T=4` (`1,636 s`, **`3,33×`**) → `T=8` (`1,051 s`, **`5,18×`**) → `T=12` (`0,956 s`, **`5,69×`** vs. `T=1`). Por ter **6 núcleos físicos homogêneos**, o `i7-8700` continua ganhando desempenho de `T=4 → T=8 → T=12` de forma muito limpa, com `T=12` já liderando o OpenMP no cálculo a partir de **`10M`** (`10,0 ms` vs. `13,6 ms` em `T=8`).
4. **Precisão `mista` (`-DUSE_FLOAT`) — ganho expressivo na GPU vs. leve perda na CPU:**
   - Na **GTX 1660 (CUDA)**, `mista` acelera o cálculo em **`2,45×`** em `1B` (`142,7 ms → 58,3 ms`, vazão de **`17.142 M calls/s`** e **`151,6×`** sobre o Serial), contornando a limitação de FP64 da arquitetura Turing (`1:32` FP64:FP32) enquanto preserva as somas em `double`.
   - No **OpenMP (CPU)**, `mista` é **`1,1%` a `11,6%` mais lenta** que `double` em `1B` (`T=1`: `5,974 s` vs. `5,442 s`; `T=8`: `1,173 s` vs. `1,051 s`), por converter `double → float → double` sem aliviar o custo do `gsl_rng_uniform()`.

---

## 3. Comparação Dedicada: OpenMP × CUDA ($T \times n$)

Todos os gráficos desta seção apresentam **exclusivamente OpenMP e CUDA**, garantindo leitura limpa dos pontos de virada (*crossovers*), da variabilidade temporal (`±1 DP`) e da precisão numérica ($\sigma$ e $|I - \pi/4|/\sigma$).

### 3.1 Tabela comparativa direta — OpenMP (melhor $T$) × CUDA (`double` e `mista`)

| $n$ (`calls`) | Melhor OpenMP — Cálculo (s) | CUDA `double` — Cálculo (s) | Ganho CUDA `double` | CUDA `mista` — Cálculo (s) | Ganho CUDA `mista` | Melhor OpenMP — Total (s) | CUDA `double` — Total (s) | CUDA `mista` — Total (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1M** | `0,001376 ± 0,000043` (`T=8`) | `0,002520 ± 0,000066` | `0,55×` *(OpenMP 1,8×)* | `0,002468 ± 0,000077` | `0,56×` *(OpenMP 1,8×)* | `0,002087 ± 0,000536` (`T=4`) | `0,180500 ± 0,019668` (`0,01×`) | `0,163229 ± 0,007118` (`0,01×`) |
| **10M** | `0,010032 ± 0,001183` (`T=12`) | `0,004007 ± 0,000072` | **`2,50×`** | `0,003050 ± 0,000130` | **`3,29×`** | `0,014377 ± 0,001416` (`T=8`) | `0,163513 ± 0,003428` (`0,09×`) | `0,159186 ± 0,003149` (`0,09×`) |
| **100M** | `0,098833 ± 0,011338` (`T=12`) | `0,020332 ± 0,001445` | **`4,86×`** | `0,009847 ± 0,000791` | **`10,04×`** | `0,105571 ± 0,013686` (`T=12`) | `0,181594 ± 0,009098` (`0,58×`) | `0,170260 ± 0,004210` (`0,62×`) |
| **500M** | `0,452240 ± 0,013351` (`T=12`) | `0,080759 ± 0,003677` | **`5,60×`** | `0,033049 ± 0,000177` | **`13,68×`** | `0,459536 ± 0,014442` (`T=12`) | `0,241872 ± 0,010546` (**`1,90×`**) | `0,192086 ± 0,007066` (**`2,39×`**) |
| **1B** | `0,956144 ± 0,094239` (`T=12`) | `0,142679 ± 0,005498` | **`6,70×`** | `0,058336 ± 0,000070` | **`16,39×`** | `0,962395 ± 0,093153` (`T=12`) | `0,298766 ± 0,005902` (**`3,22×`**) | `0,214022 ± 0,002208` (**`4,50×`**) |

### 3.2 Gráfico $T \times n$ — Janela de Cálculo (Fase 3, apenas OpenMP × CUDA)

![OpenMP vs CUDA — Cálculo T x n (Lucas)](../testes/graficos/lucas/1_openmp_vs_cuda_calculo_Txn.png)

- **Carga pequena (`1M`):** o OpenMP (`T=8`: `1,38 ms`) supera a GPU (`2,52 ms` `double`, `2,47 ms` `mista`) por **`1,8×`**, pois o custo fixo interno da Fase 3 na GPU (`cudaMemcpy` de `4 MiB` + soma final na CPU) domina quando cada thread processa apenas `~4` pontos.
- **Ponto de virada rápido (`~2,1M–2,5M`):** a GTX 1660 ultrapassa o melhor OpenMP logo após `2M` amostras; em `10M`, já entrega **`2,50×` (`double`)** e **`3,29×` (`mista`)**.
- **Regime de grandes cargas (`100M` a `1B`):** a vantagem da GPU cresce de forma estável até **`6,70×` (`double`: `7.009 M/s` vs. `1.046 M/s`)** e **`16,39×` (`mista`: `17.142 M/s` vs. `1.046 M/s`)** em `1B`, com dispersão mínima nas medições da GPU (`CV = 0,12%` em `mista`).

### 3.3 Gráfico $T \times n$ — Tempo Total Ponta a Ponta (apenas OpenMP × CUDA)

![OpenMP vs CUDA — Tempo Total T x n (Lucas)](../testes/graficos/lucas/2_openmp_vs_cuda_total_Txn.png)

- **Custo fixo da GPU (`~155–178 ms`):** a criação do contexto CUDA (`149–171 ms`) somada à preparação do Philox (`6,2–7,6 ms`) faz o **OpenMP vencer de ponta a ponta em `1M` (`86×`), `10M` (`11×`) e `100M` (`1,7×`)**, já que o aquecimento do OpenMP na CPU desktop é muito menor (`0,2 ms` em `T=4`, `0,5 ms` em `T=8` e `4–6 ms` em `T=12`).
- **Crossovers ponta a ponta (`~177M` e `~209M`):** a GPU ultrapassa o melhor OpenMP em **`~177M`** (`mista`) e **`~209M`** (`double`).
- **Vantagem clara em `500M` e `1B`:** mesmo arcando com todo o custo de inicialização em uma execução única, a GTX 1660 vence o OpenMP `T=12` em **`500M`** (`1,90×` `double`; `2,39×` `mista`) e em **`1B`** (**`3,22×` `double`** e **`4,50×` `mista`**), sem qualquer sobreposição das barras de erro `±1 DP`.

---

## 4.  Conclusão sobre a Hipótese na Máquina `lucas`

Mesmo em uma GPU intermediária de geração anterior (**GTX 1660**, arquitetura Turing, 2019) competindo contra uma CPU desktop de 6 núcleos homogêneos (**i7-8700**, 12 threads):

1. **A hipótese de desempenho pior na GPU só se confirma em cargas pequenas (ou em execuções curtas ponta a ponta):** o OpenMP vence na janela de cálculo em `1M` (`1,8×`) e no tempo total até `100M` (`86×` em `1M`, `11×` em `10M`, `1,7×` em `100M`) devido ao aquecimento de contexto CUDA (`~150 ms`).
2. **Para cargas médias e grandes, a GPU supera todas as versões de CPU — inclusive em `double`:** após o *crossover* de `~2,5M` no cálculo (`~209M` no total), a GTX 1660 em **`double`** atinge em `1B` **`6,70×`** sobre OpenMP `T=12` (`3,22×` ponta a ponta), **`11,58×`** sobre MPI `P=8` e **`62,00×`** sobre o Serial.
3. **A limitação de FP64 fica evidente no ganho da precisão `mista`:** transferir apenas o sorteio e `f(x)` para `float` (mantendo somas em `double`) gera **`2,45×`** extras sobre `CUDA double`, elevando o speedup em `1B` para **`16,39×`** frente ao OpenMP `T=12` (`4,50×` ponta a ponta) e **`151,64×`** frente ao Serial, preservando integralmente a precisão estatística da estimativa.
