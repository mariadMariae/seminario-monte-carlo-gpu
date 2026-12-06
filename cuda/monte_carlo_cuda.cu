// Monte Carlo PLAIN em CUDA: f(x) = 1/(1+x^2) em [0,1], valor exato pi/4.

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <cuda_runtime.h>
#include <curand_kernel.h>

// Sem -DUSE_FLOAT: tudo em double (comparação principal com o MPI).
// Com -DUSE_FLOAT: sorteio e f(x) em float, somas continuam em double (versão mista).
#ifdef USE_FLOAT
typedef float real;
#define SORTEIA(estado) curand_uniform(estado)
#else
typedef double real;
#define SORTEIA(estado) curand_uniform_double(estado)
#endif

// Philox em vez do XORWOW padrão (curandState): o curand_init do XORWOW
// precisa pular 2^67 * id posições na sequência, o que deixa a preparação
// lenta com centenas de milhares de threads. No Philox o trecho de cada
// thread é só um contador, então o curand_init é quase imediato.
// A ideia da semente continua a mesma: semente única e o id escolhe o trecho.
typedef curandStatePhilox4_32_10_t EstadoAleatorio;

#define SEMENTE 42
#define THREADS_POR_BLOCO 256
#define BLOCOS 1024   // total de threads = 1024 * 256 = 262.144

// Interrompe o programa se uma chamada CUDA falhar, mostrando onde e por quê.
#define CHECK(chamada) do { cudaError_t e = (chamada); if (e != cudaSuccess) { \
    fprintf(stderr, "Erro CUDA em %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
    exit(1); } } while (0)

// Mesmo relógio da versão serial.
static double agora(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

__device__ real f(real x)
{
    return (real) 1.0 / ((real) 1.0 + x * x);
}

// Fase 2: cada thread prepara o seu gerador.
__global__ void kernel_init(EstadoAleatorio *estados)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    curand_init(SEMENTE, id, 0, &estados[id]);
}

// Fase 3: cada thread sorteia a sua fatia de pontos e grava as suas somas.
__global__ void kernel_calculo(const EstadoAleatorio *estados, unsigned long long n,
                               double *soma_f, double *soma_f2)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    int total_threads = gridDim.x * blockDim.x;

    // As primeiras (n % total_threads) threads processam um ponto a mais.
    unsigned long long minha_fatia = n / total_threads;
    if ((unsigned long long) id < n % total_threads)
        minha_fatia++;

    // Cópia local: o estado fica em registradores durante o laço, em vez de
    // ser lido e escrito na memória global a cada sorteio.
    EstadoAleatorio estado = estados[id];

    double s_f = 0.0, s_f2 = 0.0;
    for (unsigned long long i = 0; i < minha_fatia; i++) {
        real y = f(SORTEIA(&estado));
        s_f  += y;
        s_f2 += y * y;
    }

    // Cada thread escreve na sua própria posição: não há conflito entre threads.
    // O estado não é gravado de volta porque o kernel é lançado uma única vez.
    soma_f[id]  = s_f;
    soma_f2[id] = s_f2;
}

int main(int argc, char **argv)
{
    unsigned long long n = (argc > 1) ? strtoull(argv[1], NULL, 10) : 10000000ULL;
    int total_threads = BLOCOS * THREADS_POR_BLOCO;

    // ---------- Fase 1: aquecimento (fora da comparação) ----------
    double t0 = agora();
    CHECK(cudaFree(0));                  // cria o contexto da GPU
    double t1 = agora();

    // ---------- Fase 2: preparação ----------
    EstadoAleatorio *d_estados;
    double *d_soma_f, *d_soma_f2;
    CHECK(cudaMalloc(&d_estados, total_threads * sizeof(EstadoAleatorio)));
    CHECK(cudaMalloc(&d_soma_f,  total_threads * sizeof(double)));
    CHECK(cudaMalloc(&d_soma_f2, total_threads * sizeof(double)));

    kernel_init<<<BLOCOS, THREADS_POR_BLOCO>>>(d_estados);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());      // sem isso, o cronômetro mede antes do fim
    double t2 = agora();

    // ---------- Fase 3: cálculo (comparada com o MPI) ----------
    kernel_calculo<<<BLOCOS, THREADS_POR_BLOCO>>>(d_estados, n, d_soma_f, d_soma_f2);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    double *h_soma_f  = (double *) malloc(total_threads * sizeof(double));
    double *h_soma_f2 = (double *) malloc(total_threads * sizeof(double));
    CHECK(cudaMemcpy(h_soma_f,  d_soma_f,  total_threads * sizeof(double), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(h_soma_f2, d_soma_f2, total_threads * sizeof(double), cudaMemcpyDeviceToHost));

    // Soma final na CPU: junta as parciais de todas as threads.
    double Sf = 0.0, Sf2 = 0.0;
    for (int i = 0; i < total_threads; i++) {
        Sf  += h_soma_f[i];
        Sf2 += h_soma_f2[i];
    }

    // Volume do intervalo [0,1] = 1, então o resultado é a própria média.
    double media    = Sf / (double) n;

    // Variância amostral (N-1). Com n <= 1 não há como estimá-la.
    double variacao = 0.0;
    if (n > 1)
        variacao = (Sf2 - (double) n * media * media) / ((double) n - 1.0);
    if (variacao < 0.0) variacao = 0.0;   // evita sqrt de negativo por arredondamento
    double sigma    = sqrt(variacao / (double) n);

    double t3 = agora();

    // ---------- Saída ----------
    double exato = M_PI / 4.0;
    printf("precisao = %s, calls = %llu, threads = %d\n",
#ifdef USE_FLOAT
           "mista (float + somas double)",
#else
           "double",
#endif
           n, total_threads);
    printf("result = % .10f\n", media);
    printf("sigma  = % .10f\n", sigma);
    printf("exact  = % .10f\n", exato);
    printf("error  = % .10f = %.2g sigma\n", media - exato,
           sigma > 0 ? fabs(media - exato) / sigma : 0.0);
    printf("tempo aquecimento = %.6f s\n", t1 - t0);
    printf("tempo preparacao  = %.6f s\n", t2 - t1);
    printf("tempo calculo     = %.6f s\n", t3 - t2);

    free(h_soma_f);
    free(h_soma_f2);
    CHECK(cudaFree(d_estados));
    CHECK(cudaFree(d_soma_f));
    CHECK(cudaFree(d_soma_f2));
    return 0;
}
