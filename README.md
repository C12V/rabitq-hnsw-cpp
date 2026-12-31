# rabitq-hnsw-cpp

[![CI](https://github.com/C12V/rabitq-hnsw-cpp/actions/workflows/ci.yml/badge.svg)](https://github.com/C12V/rabitq-hnsw-cpp/actions/workflows/ci.yml)

Implementação em C++20 (zero dependências externas) do quantizador **Extended RaBitQ** ($B \in \{1, 2, 4, 8\}$ bits, Gao et al., SIGMOD 2024 / 2025) com rotação pseudo-ortogonal **FWHT** em $O(D \log D)$, kernel **AVX2 FastScan** (`vpshufb`) com fallback escalar identico bit a bit, índice **IVF-RaBitQ** (k-means++), índice de grafo **HNSW** achatado no nível 0 e serialização binária `.rbtq` v2 endurecida.

## Arquitetura e recursos

- **Extended $B$-bit RaBitQ ($B \in \{1, 2, 4, 8\}$):**
  - Grade deslocada $\{c + 0.5 : c \in [-2^{B-1}, 2^{B-1} - 1]\}$ decomposta em plano de sinal (MSB, usado no estagio 1) e planos de magnitude de $B - 1$ bits (empacotados em bit-planes para $B \in \{2, 4\}$ e em blocos de 7 bits/coord para $B = 8$, mantendo compressão exata de 32x, 16x, 8x e 4x nos códigos).
  - Otimização do fator de reescala $t^*$ (`compute_best_rescale`) maximizando $\langle \bar{\mathbf{o}}(t), \mathbf{o} \rangle / \|\bar{\mathbf{o}}(t)\|_2$ por varredura exata de pontos criticos em $B \in \{2, 4\}$ e busca log-fina em $B = 8$.
  - Fatores pre-computados por vetor (`f_add`, `f_rescale_1`, `f_error_1`, `pop_b`, além de `f_rescale_ex`, `f_error_ex` e `sum_c` para $B > 1$), eliminando `std::popcount(bw)` e divisoes float no hot loop.
  - **2-stage adaptive pruning:** avalia candidatos no estagio 1 (1-bit FastScan com query 4-bit estocastica) e só refina com os bits extras e query float quando `est_1 - f_error_1 * r_q < kth_dist`.
  - Suporte a métricas **L2** e **Inner Product / Cosine**.

- **Rotação pseudo-ortogonal FWHT ($O(D \log D)$, $O(D)$ memória):**
  - Tres rodadas de random sign flipping seguidas de Fast Walsh-Hadamard Transform com zero-padding para $D_p = 2^{\lceil \log_2 D \rceil}$, preservando norma e produto interno com erro $< 10^{-5}$ para $D \in \{37, 128, 384, 768, 1536\}$.
  - Mantem Householder QR com correcao de sinal de Mezzadri como opcao para $D \le 256$.

- **IVF-RaBitQ (k-means++) e AVX2 FastScan:**
  - Particionamento por k-means++ em $C$ centroides locais (pre-rotacionados uma única vez para exigir apenas 1 FWHT por query), reduzindo drasticamente a variancia residual em relacao ao centroide global.
  - Listas invertidas em blocos de 32 vetores para lookup via `_mm256_shuffle_epi8` (`vpshufb`) com acumuladores `uint16_t` com flush periodico anti-overflow e fallback escalar identico bit a bit.

- **HNSW otimizado:**
  - `VisitedListPool` thread-safe com contador geracional `uint16_t` (zero alocação ou `memset` por query).
  - Layer-0 achatada em buffer contiguo com `__builtin_prefetch`, semente estocastica derivada por query e construcao/busca em lote paralelas via `std::jthread`.

- **Persistencia `.rbtq` v2 endurecida:**
  - Checagem de tamanho mínimo/máximo, overflow aritmetico, validação de `dim`, `padded_dim`, `bits`, `entry_point`, graus e IDs de vizinhos, além de verificação integral do checksum FNV-1a 64-bit antes de alocar vetores de payload.

## Estrutura

- `include/rabitq/linalg.hpp`, `src/linalg.cpp`: `Metric`, `RotationType`, `OrthogonalMatrix`, `FWHTRotation`, `RotationTransform`, funções métricas (AVX2 + escalar) e `kmeans_pp`.
- `include/rabitq/quantizer.hpp`, `src/quantizer.cpp`: codificacao Extended $B$-bit, `compute_best_rescale`, empacotamento `u7`, estimadores 1-bit/2-stage/$B$-bit e kernel FastScan (`vpshufb` + escalar).
- `include/rabitq/ivf.hpp`, `src/ivf.cpp`: índice `IVFRaBitQIndex` com k-means++, centroides pre-rotacionados e scan em blocos de 32 vetores.
- `include/rabitq/hnsw.hpp`, `src/hnsw.cpp`: índice `HNSWIndex` com `VisitedListPool`, layer-0 achatada e paralelismo `std::jthread`.
- `include/rabitq/storage.hpp`, `src/storage.cpp`: serialização `.rbtq` v2, leitura/escrita `.fbin` e leitura `.csv`.
- `src/main.cpp`: CLI com `bench` (incluindo `--pareto`), `index` e `search`.
- `tests/test_rabitq.cpp`: 33 testes unitários, de precisão, equivalência SIMD/escalar e fuzzing.

## Compilação e testes

Requer `g++` com suporte a C++20 e `make`. O `Makefile` ativa `-mavx2 -mbmi2 -mpopcnt` automaticamente quando suportado pelo host.

```bash
make
make test
```

Para forcar o caminho escalar portável:

```bash
make clean
make ARCH_FLAGS=""
make ARCH_FLAGS="" test
```

## Uso da CLI

Benchmark Pareto comparativo (`N=10000 x 128D`, 200 queries, mesmos centros de cluster para base e queries):

```bash
./build/rabitq bench --pareto
```

Benchmark HNSW ou IVF configurável:

```bash
./build/rabitq bench --n 10000 --dim 128 --queries 200 --bits 4 --metric l2 --rotation fwht
./build/rabitq bench --ivf --n 10000 --dim 128 --queries 200 --bits 4 --nlist 64 --nprobe 16
```

Construcao, persistencia e busca (`.fbin` ou `.csv`):

```bash
./build/rabitq index --input vetores.fbin --output indice.rbtq --bits 4 --metric l2 --rotation fwht
./build/rabitq index --input vetores.fbin --output indice_compacto.rbtq --bits 4 --no-raw
./build/rabitq search --index indice.rbtq --query query.csv --k 10 --efs 128 --rerank 50
```

## Resultados do benchmark Pareto

Saída reproduzivel de `./build/rabitq bench --pareto` (GCC 14.2.0, `-std=c++20 -O3 -mavx2 -mbmi2 -mpopcnt`, Ryzen 5 5600, `N=10000 x 128D`, `200` queries dos mesmos 32 clusters, `k=10`, `M=16`, `efC=120`, `efS=128`, FP32 bruto = `4.88 MiB`):

| Method | Recall@10 | QPS | RAM (MiB) | Compression | RMSE |
| :--- | ---: | ---: | ---: | ---: | ---: |
| FP32-HNSW | 1.0000 | 28322.1 | 6.22 | 1.00x | 0.0000 |
| SQ8-HNSW | 0.9780 | 15986.1 | 2.56 | 4.00x | 0.0006 |
| BQ-naive | 0.1080 | 60249.3 | 0.15 | 32.00x | 0.0801 |
| RaBitQ-1bit (no rerank) | 0.1175 | 26538.3 | 1.62 | 17.07x | 0.0688 |
| ExtRaBitQ-2bit (no rerank) | 0.2625 | 10450.6 | 1.85 | 9.48x | 0.0317 |
| ExtRaBitQ-2bit (2-stage) | 0.2625 | 11491.2 | 1.85 | 9.48x | 0.0317 |
| ExtRaBitQ-4bit (no rerank) | 0.6690 | 8299.2 | 2.16 | 5.95x | 0.0088 |
| ExtRaBitQ-4bit (2-stage) | 0.6705 | 8057.4 | 2.16 | 5.95x | 0.0088 |
| IVF-RaBitQ-4bit (no rerank) | 0.9195 | 2313.3 | 0.94 | 5.84x | 0.0088 |
| IVF-RaBitQ-4bit (2-stage) | 0.9195 | 10275.0 | 0.94 | 5.84x | 0.0088 |
| IVF-RaBitQ-8bit (2-stage) | 0.9945 | 6354.9 | 1.55 | 3.37x | 0.0005 |

A coluna `RAM (MiB)` inclui códigos, fatores pre-computados, centroides, rotação e grafo/listas invertidas (sem vetores FP32 brutos nos índices quantizados); a coluna `Compression` reporta a razão FP32 bruto sobre códigos + fatores de quantização (para `SQ8-HNSW`, `codes + min/scale`).

Com centroides locais k-means++, `IVF-RaBitQ-4bit (2-stage)` atinge `recall@10 = 0.9195` sem reranking FP32, usando `0.94 MiB` no total (6.6x menos RAM que `FP32-HNSW` e 2.7x menos que `SQ8-HNSW`), com speedup de 4.4x sobre o scan completo 4-bit sem perda de recall. `IVF-RaBitQ-8bit (2-stage)` atinge `recall@10 = 0.9945` e `RMSE = 0.0005` com `1.55 MiB`.

## Licença

Apache License 2.0 — Copyright (c) 2026 Carlos (C12V). Consulte [LICENSE](LICENSE) e [NOTICE](NOTICE).
