# Síntese Comparativa Entre Máquinas — Marcos × Lucas (Validação Cruzada)

Este documento sintetiza e confronta os resultados obtidos de forma independente em **duas máquinas distintas** — [testes/dados/marcos/](../testes/dados/marcos/) (análise detalhada em [analise_resultados_marcos.md](analise_resultados_marcos.md)) e [testes/dados/lucas/](../testes/dados/lucas/) (análise detalhada em [analise_resultados_lucas.md](analise_resultados_lucas.md)) — somando **700 execuções individuais** (`350` em cada máquina), todas com o mesmo protocolo experimental (`1M..1B`, `5` repetições, `-O2`, GSL `mt19937` em Serial/MPI/OpenMP e `cuRAND Philox` em CUDA).

> **Nota metodológica:** conforme a regra do seminário ([docs/plano-cuda.md](plano-cuda.md)), não se comparam tempos absolutos de uma versão rodando numa máquina contra outra versão rodando na outra. O comparativo abaixo confronta **métricas internas de cada máquina** (speedups relativos, escalabilidade, *crossovers*, estabilidade e resultados numéricos), funcionando como **validação cruzada independente**.

---

## 1. Perfil das Duas Máquinas Testadas

| Característica | Máquina **Marcos** (Notebook) | Máquina **Lucas** (Desktop) |
| --- | --- | --- |
| **CPU** | `Intel Core i5-13420H` (13ª ger., **híbrida P+E**, 6 cores / 12 threads no WSL2) | `Intel Core i7-8700 @ 3.20GHz` (8ª ger., **6 cores homogêneos** / 12 threads) |
| **GPU** | `NVIDIA GeForce RTX 4050 Laptop` (`6141 MiB`, **Ada Lovelace `sm_89`**) | `NVIDIA GeForce GTX 1660` (`6144 MiB`, **Turing `sm_75`**, `120 W`) |
| **RAM / SO** | `15 GiB` · `Ubuntu 24.04.5 LTS` (WSL2) | `7,7 GiB` · `Ubuntu 26.04 LTS` (WSL2) |
| **Toolchain** | `gcc 13.3.0`, `Open MPI 4.1.6`, `GSL 2.7.1`, `nvcc 12.0` | `gcc 15.2.0`, `Open MPI 5.0.10`, `GSL 2.8`, `nvcc 12.4` |
| **Execuções `OK`** | **`350 / 350` (100%)** | **`350 / 350` (100%)** |

---

## 2. Os Resultados nas Duas Máquinas Estão Próximos?

**Sim — os resultados são altamente consistentes tanto em precisão numérica quanto em comportamento relativo de desempenho.** As diferenças numéricas observadas nos fatores de speedup (`~15%–20%`) têm explicação física clara na relação entre o poder de CPU e o poder de GPU de cada máquina.

### 2.1 Comparativo das métricas internas em `n = 1B` e pontos de virada (*crossovers*)

| Métrica comparada | **Marcos** (`i5-13420H` + `RTX 4050`) | **Lucas** (`i7-8700` + `GTX 1660`) | Grau de concordância |
| --- | ---: | ---: | --- |
| **Reprodutibilidade numérica (`result` e `sigma`)** | `70 / 70` configs | `70 / 70` configs | **100% idênticos** (até a última casa) |
| **Ganho `CUDA mista / CUDA double` (Cálculo)** | **`2,42×`** | **`2,45×`** | **Praticamente igual (`Δ = 1,2%`)** |
| **Ganho `OpenMP T=12 / MPI P=8` (Cálculo)** | **`1,73×`** | **`1,73×`** | **Exatamente igual (`Δ = 0,0%`)** |
| **Speedup `MPI P=8 / Serial` (Cálculo)** | `5,89×` (`5,65×` vs. `P=1`) | `5,35×` (`5,37×` vs. `P=1`) | Muito próximo |
| **Speedup `CUDA double / OpenMP T=12` (Cálculo)** | **`5,58×`** | **`6,70×`** | Mesmo patamar (`5,6×–6,7×`) |
| **Speedup `CUDA mista / OpenMP T=12` (Cálculo)** | **`13,53×`** | **`16,39×`** | Mesmo patamar (`13,5×–16,4×`) |
| **Speedup `CUDA double / OpenMP T=12` (Total)** | **`2,42×`** | **`3,22×`** | Mesmo padrão (`> 2,4×` ponta a ponta) |
| **Speedup `CUDA mista / OpenMP T=12` (Total)** | **`3,78×`** | **`4,50×`** | Mesmo padrão (`> 3,7×` ponta a ponta) |
| **Speedup `CUDA double / Serial` (Cálculo)** | `56,87×` | `62,00×` | Muito próximo (`~60×`) |
| **Speedup `CUDA mista / Serial` (Cálculo)** | `137,79×` | `151,64×` | Muito próximo (`~140×–150×`) |
| **Aquecimento médio do contexto CUDA (WSL2)** | `143,5 ms` | `154,1 ms` | Quase idêntico (`~145–155 ms`) |
| **Preparação média CUDA (`cudaMalloc + Philox`)** | `5,26 ms` | `6,74 ms` | Muito próximo (`~5–7 ms`) |
| **Crossover OpenMP × CUDA — Cálculo (`mista` / `double`)** | `~3,6M` / `~4,8M` | `~2,1M` / `~2,5M` | Em ambas: OpenMP vence em `1M`, CUDA vence já em `10M` |
| **Crossover OpenMP × CUDA — Total (`mista` / `double`)** | `~232M` / `~282M` | `~177M` / `~209M` | Em ambas: OpenMP vence até `100M`, CUDA vence em `500M` e `1B` |
| **Efeito de `-DUSE_FLOAT` no OpenMP (CPU)** | `+4,9%` a `+12,3%` mais lento | `+1,1%` a `+11,6%` mais lento | **Comportamento idêntico** (piora na CPU) |
| **Escalabilidade interna OpenMP (`T=1 → T=12`)** | `4,28×` (satura após `T=4`) | `5,69×` (escala até `T=12`) | Reflete CPU híbrida vs. homogênea |

![Validação Cruzada Marcos vs Lucas](../testes/graficos/comparativo_maquinas/comparativo_marcos_vs_lucas.png)

### 2.2 Tempos absolutos de referência em `n = 1B` (apenas para contextualizar o porte do hardware)

| Versão (`n = 1B`) | **Marcos** (`i5-13420H` + `RTX 4050`) | **Lucas** (`i7-8700` + `GTX 1660`) | Razão de velocidade (`Lucas / Marcos`) |
| --- | ---: | ---: | ---: |
| Serial (mediana / média) | `6,256 s` / `6,527 s` | `8,832 s` / `8,846 s` | Marcos `1,41×` mais rápido |
| MPI `P=8` | `1,107 s` | `1,652 s` | Marcos `1,49×` mais rápido |
| OpenMP `T=1` (`double`) | `2,740 s` | `5,442 s` | Marcos `1,99×` mais rápido |
| OpenMP `T=12` (`double`, cálculo) | `0,641 s` | `0,956 s` | Marcos `1,49×` mais rápido |
| CUDA `double` (cálculo) | `0,115 s` | `0,143 s` | Marcos `1,24×` mais rápido |
| CUDA `mista` (cálculo) | `0,047 s` | `0,058 s` | Marcos `1,23×` mais rápido |

---

## 3. O Que É Possível Tirar Dessa Análise (Conclusão)

Cruzar as duas máquinas permite extrair **6 conclusões muito mais sólidas** do que a medição em um único computador conseguiria sustentar:

1. **A conclusão sobre a hipótese do seminário não é artefato de uma única GPU:**
   - Tanto na **RTX 4050 Laptop (Ada Lovelace, 2023)** quanto na **GTX 1660 Desktop (Turing, 2019)**, o veredito é exatamente o mesmo:
     - **Abaixo dos *crossovers*** (`1M` no cálculo; `1M–100M` no tempo total ponta a ponta), a GPU perde para o OpenMP por causa dos custos fixos.
     - **Acima dos *crossovers*** (`≥ 10M` no cálculo; `≥ 500M` no tempo total), a GPU supera todas as versões de CPU — **inclusive em `double` (`5,6×–6,7×` sobre OpenMP `T=12` no cálculo; `2,4×–3,2×` ponta a ponta)** e de forma ainda mais ampla em `mista` (`13,5×–16,4×` no cálculo; `3,8×–4,5×` ponta a ponta).
2. **Reprodutibilidade determinística total entre ambientes heterogêneos (`70/70` idênticos):**
   - Rodar exatamente o mesmo código em dois SOs (`Ubuntu 24.04` vs. `26.04`), duas gerações de GCC (`13.3` vs. `15.2`), GSL (`2.7.1` vs. `2.8`), CUDA (`12.0` vs. `12.4`) e arquiteturas de GPU (`sm_89` vs. `sm_75`) gerou **os exatos mesmos valores de `result` e `sigma` em todas as 70 configurações**, comprovando ausência de condições de corrida (*data races*), divisão correta das amostras e determinismo estrito das sementes.
3. **O fator `~2,4×` da versão `mista` sobre `double` é estrutural do algoritmo, não específico de uma GPU:**
   - Apesar de `RTX 4050` (Ada, razão FP64:FP32 `1:64`) e `GTX 1660` (Turing, razão `1:32`) terem gerações e razões FP64 diferentes, o ganho de `CUDA mista / CUDA double` foi praticamente idêntico nas duas (**`2,42×` vs. `2,45×`**).
   - Isso comprova que o teto de ganho da versão mista vem da própria estrutura do laço: as somas `s_f` e `s_f2` continuam em `double`, e o gerador Philox realiza aritmética inteira (`INT32`) em ambas as variantes, limitando o ganho à eliminação da divisão FP64 (`ddiv`) em `f(x)`.
4. **Por que os speedups relativos da GPU são ~20% maiores na máquina do Lucas:**
   - A tabela de porte de hardware explica o motivo com precisão: em `12` threads de CPU (`OpenMP T=12`), a CPU moderna do Marcos (`i5-13420H`) é **`1,49×` mais rápida** que o `i7-8700` do Lucas, enquanto a GPU mobile `RTX 4050 Laptop` é apenas **`1,24×` mais rápida** que a `GTX 1660 Desktop (120 W)`.
   - Logo, o **equilíbrio relativo GPU/CPU** favorece ligeiramente mais a GPU no desktop do Lucas, deslocando os *crossovers* para cargas um pouco menores (`2,5M / 209M` vs. `4,8M / 282M`) e elevando os speedups (`6,70×` vs. `5,58×` em `double`).
5. **Arquitetura da CPU e estabilidade térmica (Notebook híbrido vs. Desktop homogêneo):**
   - No **Painel B** do gráfico acima, o `i5-13420H` (híbrido P+E) salta quase linearmente até `T=4` (`3,79×` nos P-cores), mas estagna em `T=8` (`4,00×`) e `T=12` (`4,28×`), apresentando ainda maior *jitter* térmico/SO (`Serial 1B CV = 9,59%`, `CUDA mista 1B CV = 4,34%`).
   - Já o `i7-8700` (desktop, 6 cores físicos homogêneos) mantém escalabilidade consistente até `T=12` (**`5,69×`**) e estabilidade temporal excepcional (`Serial 1B CV = 0,50%`, `CUDA mista 1B CV = 0,12%`), mostrando como a topologia dos núcleos e o envelope térmico afetam tanto a curva de speedup quanto as barras de erro `±1 DP`.
6. **O custo fixo de inicialização CUDA no WSL2 (~145–155 ms) é consistente entre drivers e GPUs:**
   - Nas duas máquinas (drivers `595.79` e `610.88`, CUDA `12.0` e `12.4`), `cudaFree(0)` levou em média **`143,5 ms`** (Marcos) e **`154,1 ms`** (Lucas). Isso mostra que o *crossover* ponta a ponta da ordem de **`~200M–280M` amostras** é uma característica estável do ambiente WSL2 + CUDA para esse algoritmo.
