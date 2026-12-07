// Monte Carlo PLAIN em OpenMP: f(x) = 1/(1+x^2) em [0,1], valor exato pi/4.

#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <omp.h>
#include <gsl/gsl_rng.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// Gerador por thread: o mesmo da GSL usado no seminário MPI (gsl_rng_default,
// que é o mt19937). Cada thread tem o seu próprio gerador, com semente 42 + id,
// assim como cada processo do MPI usava 42 + rank. Como cada thread só usa o
// seu gerador, não há conflito entre threads durante o sorteio.
typedef gsl_rng *EstadoAleatorio;

// Sem -DUSE_FLOAT: tudo em double (comparação principal com Serial, MPI e CUDA).
// Com -DUSE_FLOAT: sorteio e f(x) em float, somas continuam em double (versão mista).
#ifdef USE_FLOAT
typedef float real;
#define SORTEIA(estado) ((float) gsl_rng_uniform(estado))
#else
typedef double real;
#define SORTEIA(estado) gsl_rng_uniform(estado)
#endif

#define SEMENTE 42

// Mesmo relógio das versões serial e CUDA (fallback para omp_get_wtime no Windows nativo).
static double agora(void)
{
#if defined(_WIN32) && !defined(__MINGW32__) && !defined(__MINGW64__)
    return omp_get_wtime();
#else
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
#endif
}

static inline real f(real x)
{
    return (real) 1.0 / ((real) 1.0 + x * x);
}

int main(int argc, char **argv)
{
    unsigned long long n = (argc > 1) ? strtoull(argv[1], NULL, 10) : 10000000ULL;
    if (n == 0) {
        fprintf(stderr, "Erro: numero de amostras (calls) deve ser maior que zero.\n");
        return 1;
    }

    // Opcional: 2o argumento define o numero de threads; caso contrario usa
    // OMP_NUM_THREADS ou o padrao do ambiente OpenMP.
    omp_set_dynamic(0);
    if (argc > 2) {
        int req_threads = atoi(argv[2]);
        if (req_threads <= 0) {
            fprintf(stderr, "Erro: numero de threads deve ser maior que zero.\n");
            return 1;
        }
        omp_set_num_threads(req_threads);
    }
    int total_threads = omp_get_max_threads();

    // ---------- Fase 1: aquecimento (fora da comparação) ----------
    // Cria o pool de threads OpenMP antes da medição da fase de cálculo.
    double t0 = agora();
    int threads_ativas = 0;
    #pragma omp parallel num_threads(total_threads)
    {
        #pragma omp single
        threads_ativas = omp_get_num_threads();
    }
    double t1 = agora();

    // ---------- Fase 2: preparação ----------
    // Cria um gerador da GSL para cada thread, com semente 42 + id (como no MPI).
    EstadoAleatorio *estados = (EstadoAleatorio *) malloc((size_t) threads_ativas * sizeof(EstadoAleatorio));
    if (!estados) {
        fprintf(stderr, "Erro: falha ao alocar estados aleatorios para %d threads.\n", threads_ativas);
        return 1;
    }

    gsl_rng_env_setup();

    // Cada thread cria o seu próprio gerador. Se a thread principal criasse
    // todos em sequência, o fim do gerador de uma thread (um contador escrito
    // a cada sorteio) ficaria na mesma linha de cache (64 bytes) do início do
    // gerador da thread seguinte, causando false sharing (aula 3).
    #pragma omp parallel num_threads(threads_ativas)
    {
        int id = omp_get_thread_num();
        estados[id] = gsl_rng_alloc(gsl_rng_default);
        gsl_rng_set(estados[id], SEMENTE + id);
    }
    double t2 = agora();

    // ---------- Fase 3: cálculo (comparada com Serial, MPI e CUDA) ----------
    double Sf = 0.0, Sf2 = 0.0;

    #pragma omp parallel num_threads(threads_ativas) reduction(+:Sf, Sf2)
    {
        int id = omp_get_thread_num();
        int nthreads = omp_get_num_threads();

        // As primeiras (n % nthreads) threads processam um ponto a mais.
        unsigned long long minha_fatia = n / (unsigned long long) nthreads;
        if ((unsigned long long) id < n % (unsigned long long) nthreads)
            minha_fatia++;

        // Cada thread usa só o seu próprio gerador.
        EstadoAleatorio estado = estados[id];

        double s_f = 0.0, s_f2 = 0.0;
        for (unsigned long long i = 0; i < minha_fatia; i++) {
            real y = f(SORTEIA(estado));
            s_f  += y;
            s_f2 += y * y;
        }

        // Contribuição da thread combinada automaticamente pela cláusula reduction.
        Sf  += s_f;
        Sf2 += s_f2;
    }

    // Volume do intervalo [0,1] = 1, então o resultado é a própria média.
    double media = Sf / (double) n;

    // Variância amostral (N-1). Com n <= 1 não há como estimá-la.
    double variacao = 0.0;
    if (n > 1)
        variacao = (Sf2 - (double) n * media * media) / ((double) n - 1.0);
    if (variacao < 0.0) variacao = 0.0;   // evita sqrt de negativo por arredondamento
    double sigma = sqrt(variacao / (double) n);

    double t3 = agora();

    // ---------- Saída ----------
    double exato = M_PI / 4.0;
    printf("precisao = %s, calls = %llu, threads = %d\n",
#ifdef USE_FLOAT
           "mista (float + somas double)",
#else
           "double",
#endif
           n, threads_ativas);
    printf("result = % .10f\n", media);
    printf("sigma  = % .10f\n", sigma);
    printf("exact  = % .6f\n", exato);
    printf("error  = % .10f = %.2g sigma\n", media - exato,
           sigma > 0 ? fabs(media - exato) / sigma : 0.0);
    printf("tempo aquecimento = %.6f s\n", t1 - t0);
    printf("tempo preparacao  = %.6f s\n", t2 - t1);
    printf("tempo calculo     = %.6f s\n", t3 - t2);

    for (int id = 0; id < threads_ativas; id++)
        gsl_rng_free(estados[id]);
    free(estados);
    return 0;
}
