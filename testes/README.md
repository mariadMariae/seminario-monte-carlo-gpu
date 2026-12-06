# Testes e desempenho

- Giuliano prepara o script de verificação CUDA e valida com alguém que tenha GPU NVIDIA.
- Marcos executa os experimentos, produz os gráficos com barras de erro e redige a conclusão.

## Registros necessários

- Versão testada: serial, OpenMP ou CUDA; MPI pode ser incluído como comparação adicional.
- Commit, comandos, compilador, bibliotecas e configuração de hardware.
- Quantidade total de amostras, sementes, threads e configuração CUDA.
- Tempos de cada repetição, média e medida de dispersão usada nas barras de erro.
- Resultado da integral e critério de validação numérica.
- Definição da região cronometrada, indicando se inclui preparação do gerador, alocações, cópias e cálculo.

O gráfico obrigatório compara tempo de execução por tamanho da entrada entre OpenMP e CUDA. Identificar a referência de cada speedup. Distinguir o erro estatístico da integral da variação dos tempos entre repetições.

Guardar as medições em `dados/` e os gráficos em `graficos/`. Não registrar resultados simulados como medições de execução.

## Rodar a bateria numa máquina nova

Em Linux ou WSL2, com GPU NVIDIA:

```bash
bash testes/roda_maquina.sh
```

O script pergunta o nome da máquina, oferece instalar pelo apt o que faltar (GSL, Open MPI, CUDA Toolkit; nunca o driver), roda CUDA (`cuda/verifica.sh`), Serial e MPI (código do seminário MPI no commit `1ba49ce`) com as mesmas cargas e repetições, grava tudo em `testes/dados/<nome>/` e gera `resultados_<nome>_<data>.tar.gz` para enviar. Teste rápido: `bash testes/roda_maquina.sh -r 1 10000000`.
