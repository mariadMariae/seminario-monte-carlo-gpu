#!/bin/bash

EXEC="./monte_carlo_cuda_float"

CALLS=(1000000 10000000 100000000)

for N in "${CALLS[@]}"; do
    echo "========================================"
    echo "Executando com $N calls"
    echo "========================================"

    "$EXEC" "$N"

    echo ""
done

echo "Todos os testes foram finalizados!"
