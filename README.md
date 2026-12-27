# rabitq-hnsw-cpp

Implementacao em C++20 (zero dependencias externas) do quantizador 1-bit nao-viesado **RaBitQ** (Gao & Long, SIGMOD 2024 / 2025) integrado a um indice de grafo multicamadas **HNSW**, com avaliacao bitwise via `std::popcount` sobre bit-planes da query e serializacao binaria com verificacao de integridade.

## Fundamento matematico

Dado um conjunto de vetores em $\mathbb{R}^D$, um centroide $\mathbf{c}$ e uma matriz ortogonal aleatoria $P \in O(D)$ gerada por fatoracao QR de Householder com correcao de sinal de Mezzadri:

1. **Quantizacao 1-bit e empacotamento:** cada vetor $\mathbf{o}_r$ e centralizado e normalizado em $\mathbf{o} = (\mathbf{o}_r - \mathbf{c}) / \|\mathbf{o}_r - \mathbf{c}\|_2$, rotacionado em $\mathbf{x} = P^T \mathbf{o}$ e quantizado bit a bit:

   $$b_i = \mathbb{1}[x_i \ge 0], \qquad \bar{x}_i = \frac{2 b_i - 1}{\sqrt{D}}$$

   Os $D$ bits sao empacotados em $\lceil D / 64 \rceil$ palavras `uint64_t` (compressao de **32x** sobre FP32 para $D$ multiplo de 64). Bits de padding permanecem zerados. Como o sinal de $\bar{x}_i$ coincide com o sinal de $x_i$, o fator de correcao reduz exatamente a:

   $$\langle \bar{\mathbf{o}}, \mathbf{o} \rangle = \frac{1}{\sqrt{D}} \sum_{i=0}^{D-1} |x_i|$$

2. **Estimador nao-viesado (Teorema 3.2):** para uma query centralizada e normalizada $\mathbf{q}$, rotacionada em $\mathbf{q}' = P^T \mathbf{q}$:

   $$\widehat{\langle \mathbf{o}, \mathbf{q} \rangle} = \frac{\langle \bar{\mathbf{o}}, \mathbf{q} \rangle}{\langle \bar{\mathbf{o}}, \mathbf{o} \rangle}$$

   $$\widehat{\|\mathbf{o}_r - \mathbf{q}_r\|_2^2} = \|\mathbf{o}_r - \mathbf{c}\|_2^2 + \|\mathbf{q}_r - \mathbf{c}\|_2^2 - 2 \|\mathbf{o}_r - \mathbf{c}\|_2 \|\mathbf{q}_r - \mathbf{c}\|_2 \, \widehat{\langle \mathbf{o}, \mathbf{q} \rangle}$$

3. **Avaliacao bitwise com query 4-bit:** cada coordenada $q'_i$ e mapeada para $u_i \in \{0, \dots, 15\}$ por arredondamento estocastico entre $[v_l, v_u]$ com passo $\Delta = (v_u - v_l)/15$, preservando a ausencia de vies. Decompondo $u_i$ em 4 bit-planes $Q^{(k)} \in \{0,1\}^D$:

   $$\sum_{i=0}^{D-1} b_i u_i = \sum_{k=0}^{3} 2^k \cdot \mathrm{popcount}(B \mathbin{\&} Q^{(k)})$$

   Combinando os escalares pre-calculados da query ($v_l$, $\Delta$, $\sum u_i$), o produto interno $\langle \bar{\mathbf{o}}, \mathbf{q} \rangle$ e avaliado diretamente por operacoes logicas `AND` e `std::popcount`.

## Arquitetura

- `include/rabitq/linalg.hpp`, `src/linalg.cpp`: matriz ortogonal deterministica via Householder QR, produtos internos, normas e centroide.
- `include/rabitq/quantizer.hpp`, `src/quantizer.cpp`: codificacao 1-bit empacotada em `uint64_t`, preparacao 4-bit estocastica da query, estimadores de produto interno e distancia L2 ao quadrado.
- `include/rabitq/hnsw.hpp`, `src/hnsw.cpp`: indice HNSW multicamadas (`M`, `efConstruction`, `efSearch`, nivel exponencial, heuristica de diversidade de vizinhos), travessia usando RaBitQ e reranking exato opcional.
- `include/rabitq/storage.hpp`, `src/storage.cpp`: serializacao binaria `.rbtq` com checksum FNV-1a 64-bit, alem de leitura `.fbin` e `.csv`.
- `src/main.cpp`: CLI com subcomandos `bench`, `index` e `search`.
- `tests/test_rabitq.cpp`: 20 testes unitarios e de integracao.

## Compilacao e testes

Requer `g++` com suporte a C++20 e `make`.

```bash
make
make test
```

## Uso da CLI

Benchmark sintetico clusterizado (1500 vetores x 128D, 100 queries):

```bash
./build/rabitq bench --n 1500 --dim 128 --queries 100 --m 16 --efc 100 --efs 180 --rerank 180 --seed 42
```

Construcao e persistencia de indice (`.fbin` ou `.csv`):

```bash
./build/rabitq index --input vetores.csv --output indice.rbtq --m 16 --efc 100 --seed 42
./build/rabitq index --input vetores.fbin --output indice_compacto.rbtq --no-raw
```

Busca k-NN:

```bash
./build/rabitq search --index indice.rbtq --query "0.9,0.1,0.0,0.0" --k 10 --efs 180 --rerank 180
./build/rabitq search --index indice.rbtq --query query.csv --k 10 --efs 180 --rerank 180
```

Formato `.fbin`: cabecalho de 2 inteiros `uint32_t` little-endian (`count`, `dim`), seguido de `count * dim` valores `float`.

## Resultados observados

Saida reproduzivel de `./build/rabitq bench` (GCC 14.2.0, `-std=c++20 -O2`, single-thread):

```text
RaBitQ-HNSW benchmark
  dataset:             1500 x 128D (100 queries)
  hnsw params:         M=16 efC=100 efS=180 rerank=180
  build time:          594.3938 ms
  fp32 raw vectors:    750.0000 KiB
  1-bit packed codes:  23.4375 KiB (32.0000x vs FP32)
  codes + factors:     35.1562 KiB (21.3333x vs FP32)
  ip bias (float q):   mean=-0.0061 rmse=0.0640
  ip bias (4-bit q):   mean=-0.0057 rmse=0.0655
  recall@10 (no rerank): 0.2360  qps=16518.2475
  recall@10 (rerank 180): 0.9330  qps=11697.3156
```

Nota de comportamento: com um unico centroide global sobre clusters gaussianos 128D de alta densidade (~94 vetores/cluster), a variancia natural de 1-bit RaBitQ ($\mathrm{RMSE} \approx 0.065$) domina a diferenca entre vizinhos do mesmo cluster quando nao ha reranking; por isso a variante original combina RaBitQ com centroides IVF locais ou lista de candidatos para reranking exato. No benchmark acima, reranquear 180 candidatos (12% da base) atinge `recall@10 = 0.9330` a `11697 QPS`.

## Licenca

MIT - 2026 Carlos.
