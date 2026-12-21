# Cabe-asA-reas

# CODEC — Compressão e Descompressão Não Destrutiva (Imagens Aerials)

Trabalho Prático nº 2 de **Teoria da Informação (2026–2027)** — Fase de Implementação.\
Este repositório contém o codec *lossless* **TIC3** (com seleção automática da melhor pipeline por imagem e modos manuais/ablação), o *baseline* anterior **TIC2**, a API e programas CLI `encode`/`decode`, e os scripts de avaliação estatística com *overhead* real, aplicados ao dataset **USC-SIPI Volume 2: Aerials** (38 imagens `.tiff`, `uint8`, RGB / tons de cinza).

---

## Estrutura do Repositório

Os scripts principais, o dataset e os resultados do **TIC3** encontram-se na pasta `Fase 2/`:

| Ficheiro / Pasta (`Fase 2/`) | Descrição |
| :--- | :--- |
| `codec_core.py` | **Núcleo do codec TIC3** (formato atual, cabeçalho de 13 bytes). Implementa transformadas de cor reversíveis (`RGB`, `SG`, `RCT`), preditores espaciais causais (`GAP`, `AVERAGE`, `MED`, `PAETH`, `SUB`), mapeamento ZigZag e codificação Golomb-Rice (`GR_GLOBAL`, `GR_BLOCOS`, `GR_CONTEXTO`, `GR_CONTEXTO_OPT`) com código de escape (`ESCAPE_Q = 31`). Expõe `encode()`, `decode()`, `codificar_tic3()`, `codificar_tic3_auto()`, `comprimir_array_auto_para_bytes()`, `obter_candidatas_auto()` e `inspecionar_cabecalho_tic3()`. |
| `encode.py` | **Programa CLI de compressão** (Ponto 10a). Invoca `codec_core.encode()`. Usa `--pipeline AUTO` por omissão (suportando `--auto-espaco {suite,todos}` e `--mostrar-candidatas`), pipelines fixas nomeadas via `--pipeline` ou seleção manual via `--transformada`, `--preditor`, `--codificador` e `--bloco`. |
| `decode.py` | **Programa CLI de descompressão** (Ponto 10b). Lê apenas os primeiros 13 bytes (`TIC3_HEADER_SIZE`) para validar o cabeçalho via `inspecionar_cabecalho_tic3()` e delega a reconstrução *lossless* (e o bloqueio de extensões com perdas) a `codec_core.decode()`. |
| `avaliar_test_final.py` | **Avaliação final (`TIC3` + `AUTO`)** — importa diretamente de `codec_core.py` (fonte única de verdade). Avalia as 9 pipelines fixas (`RCT_AVG_BLK`, ablações e *baselines* `P4`), deriva `AUTO_TIC3` (e opcionalmente `AUTO_EXAUSTIVO` sobre 60 combinações) e compara com `PNG`, `JPEG 2000` e `WebP`. Exporta CSVs, aplica Friedman (apenas nas pipelines fixas) e Wilcoxon (Holm-Bonferroni) contra a fixa e contra `AUTO`, e gera 2 boxplots a 300 DPI em `resultados_test_final/`. |
| `codec_core_tic2.py` | **Núcleo do codec TIC2** (versão preliminar anterior, cabeçalho de 12 bytes `>4sBHHBBB`) sobre planos nativos (R, G, B / grayscale), com `GR_GLOBAL`, `GR_BLOCOS`, `LZ77` (`zlib`) e `GR_CONTEXTO`. Mantido apenas para arquivo e compatibilidade com a Fase 2. |
| `avaliar_fase2.py` | **Avaliação experimental da Fase 2 (`TIC2`)** — compara as 4 pipelines sobre planos nativos (`P1` a `P4`) e realiza o estudo de ablação da `P4` com validação bit-a-bit (`MSE = 0`), testes estatísticos e geração de 2 gráficos IEEE (`fase2_fig1_*.png`, `fase2_fig2_*.png`). |
| `divisao_dataset.json` | Partição aleatória **50% desenvolvimento (`dev`, 19 imagens) / 50% teste (`test`, 19 imagens)** com `seed = 42` (inclui `3.2.25.tiff` `1024×1024×1` e `wash-ir.tiff` `2250×2250×3`), evitando *data leakage*. |
| `Folder das imagens/` | Imagens do dataset **USC-SIPI Aerials**. |
| `resultados_test_final/` | CSVs detalhado/resumo e gráficos PNG gerados por `avaliar_test_final.py`. |
| `resultados_combos/` | Saídas da exploração de combinações. |

> Na raiz do repositório encontram-se ainda este `README.md`, ficheiros de apoio (`DICAS.txt`, `Resultados_Finais.txt`), `explorar_combos.py`, gráficos da fase exploratória e uma cópia de `divisao_dataset.json`. Por omissão, `Fase 2/avaliar_test_final.py` dá prioridade a `Fase 2/divisao_dataset.json`.

---

## Arquitetura do Codec TIC3

O formato binário **TIC3** (`.ticodec`) utiliza um cabeçalho fixo de **13 bytes** em *big-endian* (`>4sBHHBBBB`), **inalterado** mesmo com seleção automática por imagem:

```text
MAGIC (4 B: b"TIC3") | VERSION (1 B: 3) | H (2 B) | W (2 B) | C (1 B) | COLOR_ID (1 B) | PRED_ID (1 B) | ENT_ID (1 B)
```

Como `COLOR_ID`, `PRED_ID` e `ENT_ID` já ficam gravados no cabeçalho (e o tamanho de bloco `B` ocupa 1 byte no início do *payload* de `GR_BLOCOS`), o descodificador reconstrói qualquer combinação automaticamente em tempo **1×**.

### 1. Transformadas de Cor Reversíveis (aritmética inteira exata)

- **`RGB`** (`id = 0`): planos nativos (sem transformada).
- **`SG`** (`id = 1`, *Subtract Green*): $(R - G,\; G,\; B - G)$.
- **`RCT`** (`id = 2`, *Reversible Color Transform*, JPEG 2000): $Y = \lfloor (R + 2G + B) / 4 \rfloor$, $C_b = B - G$, $C_r = R - G$.
- **Imagens de 1 canal (`C = 1`):** são normalizadas automaticamente para `COLOR_ID = RGB (0)` na codificação e no cabeçalho, evitando duplicados e inconsistências.

### 2. Preditores Espaciais Causais 2D

- **`GAP`** (`id = 0`): *Gradient-Adjusted Prediction* (CALIC, 7 píxeis causais, aritmética inteira e truncamento a `[lo, hi]`).
- **`AVERAGE`** (`id = 1`): média inteira 2D ($\lfloor (W + N) / 2 \rfloor$).
- **`MED`** (`id = 2`): *Median Edge Detector* (JPEG-LS / LOCO-I).
- **`PAETH`** (`id = 3`): preditor não linear Paeth (PNG).
- **`SUB`** (`id = 4`): preditor 1D horizontal ($W$).

### 3. Codificação Entrópica (ZigZag + Golomb-Rice com Escape)

Todos os modos utilizam mapeamento bijetivo ZigZag, `K_MAX = 10` e código de escape `ESCAPE_Q = 31`:

- **`GR_GLOBAL`** (`id = 0`): parâmetro $k$ ótimo global por plano (8 bits de *overhead*/plano).
- **`GR_BLOCOS`** (`id = 1`): $k$ ótimo por blocos $B \times B$ (por omissão $32 \times 32$, empacotado a 4 bits/bloco; 1 byte global para `tam_bloco`, com escrita em ordem *raster*).
- **`GR_CONTEXTO`** (`id = 2`): adaptativo causal píxel a píxel com 4 contextos de atividade `act = |r_W| + |r_N| + |r_NW|` (limiares `0`, `<= 12`, `<= 48`, `> 48`), inicialização `A = [2, 8, 24, 64]`, `N = [1, 1, 1, 1]`, acumulação do valor ZigZag `u`, esquecimento exponencial (`CTX_RESET = 64`) e limiar $0.75\mu$ (`4*N*2^k < 3*A`). Zero *overhead* de $k$.
- **`GR_CONTEXTO_OPT`** (`id = 3`): variante otimizada com limiar $0.50\mu$ (`2*N*2^k < A`), alinhada com JPEG-LS.

### 4. Seleção Automática por Imagem (`AUTO`, modo por omissão)

Para evitar *data leakage*, o `encode` avalia o conjunto *a priori* de candidatas **apenas sobre a própria imagem de entrada** e grava o *bitstream* TIC3 de **menor tamanho real em bytes** (incluindo os 13 bytes de cabeçalho, metadados de bloco e *padding* de byte). Em empate exato, vence a primeira candidata na ordem canónica.

- **`--auto-espaco suite` (omissão):** avalia as **9 pipelines TIC3** da suite experimental (**7 únicas** se `C = 1`, pois `RCT`, `RGB` e `SG` com `AVERAGE + GR_BLOCOS` colapsam em `RGB`).
- **`--auto-espaco todos`:** avalia a grelha cartesiana completa `3 × 5 × 4 = 60` combinações (**20 únicas** se `C = 1`).
- **Compromisso tempo/memória:** `codificar_tic3_auto()` agrupa as candidatas por `(transformada_efetiva, preditor)` para reutilizar planos e resíduos em memória (descartando logo cada *bitstream* perdedor). O tempo de `encode` cresce aproximadamente com o número de candidatas avaliadas; o tempo de `decode` mantém-se **1×**.

### Pipelines Predefinidas (`codec_core.py`)

| Nome | Transformada | Preditor | Codificador | Notas |
| :--- | :--- | :--- | :--- | :--- |
| **`AUTO`** *(omissão)* | Dinâmica | Dinâmico | Dinâmico | Seleciona o menor ficheiro TIC3 por imagem (`suite` ou `todos`) |
| `RCT_AVG_BLK` | `RCT` | `AVERAGE` | `GR_BLOCOS` ($32\times 32$) | Pipeline fixa de referência (`dev #1`, `Fixa` na avaliação) |
| `RGB_AVG_BLK` | `RGB` | `AVERAGE` | `GR_BLOCOS` | Ablação de cor |
| `SG_AVG_BLK` | `SG` | `AVERAGE` | `GR_BLOCOS` | Ablação de cor |
| `RCT_GAP_BLK` | `RCT` | `GAP` | `GR_BLOCOS` | Ablação de preditor |
| `RCT_AVG_GLB` | `RCT` | `AVERAGE` | `GR_GLOBAL` | Ablação de codificador |
| `RCT_AVG_CTX` | `RCT` | `AVERAGE` | `GR_CONTEXTO` | Ablação de codificador ($0.75\mu$) |
| `RCT_AVG_CTXOPT` | `RCT` | `AVERAGE` | `GR_CONTEXTO_OPT` | Ablação de codificador ($0.50\mu$) |
| `P1` | `RGB` | `GAP` | `GR_GLOBAL` | *Baseline* da Fase 2 |
| `P2` | `RGB` | `AVERAGE` | `GR_BLOCOS` | *Baseline* da Fase 2 |
| `P3` | `RGB` | `GAP` | `GR_BLOCOS` | *Baseline* da Fase 2 |
| `P4` | `RGB` | `GAP` | `GR_CONTEXTO` | *Baseline* da Fase 2 ($0.75\mu$) |
| `P4_OPT` | `RGB` | `GAP` | `GR_CONTEXTO_OPT` | *Baseline* P4 otimizada ($0.50\mu$) |

---

## Requisitos e Instalação

Requer **Python 3.10+** (testado em Python 3.11) e as seguintes bibliotecas:

```bash
pip install numpy pillow scipy matplotlib
```

*(Nota: em `avaliar_test_final.py`, `codec_core.py` tem de estar na mesma pasta; `scipy` e `matplotlib` são opcionais — se estiverem ausentes, os testes estatísticos e os gráficos são ignorados automaticamente.)*

---

## 💻 Utilização da API CLI (`encode` / `decode`)

Executa os comandos dentro da pasta `Fase 2/`:

```bash
cd "Fase 2"
```

### 1. Comprimir (`encode.py`)

```bash
# Modo por omissão: seleção automática ('AUTO', espaço 'suite' = 9 candidatas / 7 se C=1)
python encode.py "Folder das imagens/2.1.03.tiff" "saida_auto.ticodec" --mostrar-candidatas

# Imagem em tons de cinza (C = 1): normaliza para RGB no cabeçalho (7 candidatas únicas)
python encode.py "Folder das imagens/3.2.25.tiff" "cinza_auto.ticodec" --mostrar-candidatas

# Seleção automática exaustiva (60 combinações se C=3; 20 se C=1)
python encode.py "Folder das imagens/wash-ir.tiff" "wash_auto.ticodec" --auto-espaco todos --mostrar-candidatas

# Selecionar uma pipeline fixa predefinida
python encode.py "Folder das imagens/2.1.03.tiff" "saida_fixa.ticodec" --pipeline RCT_AVG_BLK
python encode.py "Folder das imagens/2.1.03.tiff" "saida_p4.ticodec" --pipeline P4_OPT

# Especificar componentes manualmente (requer os 3 argumentos; sobrepõe --pipeline)
python encode.py "Folder das imagens/2.1.03.tiff" "saida_manual.ticodec" \
    --transformada RCT --preditor AVERAGE --codificador GR_BLOCOS --bloco 32
```

### 2. Descomprimir (`decode.py`)

```bash
python decode.py "saida_auto.ticodec" "reconstruida.tiff"
```

> **Nota:** Para garantir reconstrução estritamente *lossless*, `codec_core.decode()` bloqueia extensões com perdas (`.jpg`, `.jpeg`, `.jpe`, `.jfif`, `.webp`, `.avif`, `.heic`, `.heif`). Usa `.tiff`, `.tif`, `.png` ou `.bmp`.

---

## Reproduzir as Avaliações e Gráficos

A partir da pasta `Fase 2/`:

### 1. Avaliação Final no Conjunto `test` (`TIC3` + `AUTO`)

```bash
# Suite completa (9 fixas + AUTO_TIC3 + PNG/JPEG2000/WebP) em 1 thread (tempos limpos)
python avaliar_test_final.py

# Guardar numa pasta nova para não sobrescrever resultados anteriores
python avaliar_test_final.py --saida resultados_test_auto

# Paralelizar por imagem para maior rapidez (tempos sujeitos a contenção de CPU)
python avaliar_test_final.py --workers 4

# Incluir também seleção automática exaustiva (AUTO_EXAUSTIVO: 60 combos / 20 se C=1)
python avaliar_test_final.py --incluir-auto-todos --workers 4

# Outras opções úteis
python avaliar_test_final.py --modo rapido          # 6 fixas + AUTO_RAPIDO + codecs padrão
python avaliar_test_final.py --modo minimo          # fixa + P4 (0.75 e 0.50) + AUTO_MINIMO + codecs padrão
python avaliar_test_final.py --sem-auto             # apenas pipelines fixas + codecs padrão
python avaliar_test_final.py --conjunto dev         # avaliar no conjunto de desenvolvimento
python avaliar_test_final.py --limite 1             # teste rápido de caminhos (1 imagem)
python avaliar_test_final.py --sem-codecs-std       # ignorar PNG, JPEG 2000 e WebP
python avaliar_test_final.py --sem-graficos         # não gerar os PNGs a 300 DPI
```

No terminal, `Fixa` corresponde à taxa (bpc) da pipeline global congelada `RCT+AVERAGE+GR_BLOCOS` (`32×32`), e `AUTO` corresponde à menor taxa obtida entre as candidatas avaliadas para essa imagem.

**Saídas geradas em `resultados_test_final/` (ou na pasta indicada em `--saida`):**

- `avaliacao_final_detalhado_<conjunto>_<modo>.csv` — métricas por imagem e por pipeline (`pipeline_escolhida`, `n_candidatas`, `bpc`, rácio, `MSE`, *overhead*, `delta_vs_vencedora`, `delta_vs_p4_orig`, `delta_vs_auto`, tempos). No conjunto `test` (19 imagens) em modo `completo`: **247 linhas** por omissão (`19 × 10` TIC3 + `19 × 3` padrão), **266 linhas** com `--incluir-auto-todos` ou **228 linhas** com `--sem-auto`.
- `avaliacao_final_resumo_<conjunto>_<modo>.csv` — `Q1`, mediana, `Q3`, `IQR`, média ± DP, rácio global, bytes totais, comparações de Wilcoxon/Holm-Bonferroni contra a fixa (`*_vs_venc`) e contra `AUTO` (`*_vs_auto`), vitórias (`venc_ganha_n`, `auto_ganha_n`) e tempos medianos.
- `fig_test_vencedora_vs_codecs_<conjunto>.png` (300 DPI) — `AUTO` vs. pipeline fixa, *baselines* `P4` e codecs padrão.
- `fig_test_estudo_ablacao_<conjunto>.png` (300 DPI) — ablação em torno de `RCT+AVERAGE+GR_BLOCOS` com linha de referência da mediana `AUTO`.

> **Nota sobre `tempo_enc_s`:** em `AUTO_TIC3`, o script reaproveita as execuções das pipelines fixas e soma apenas os tempos das candidatas únicas (limite superior conservador face ao *cache* interno de `codificar_tic3_auto()`). Quando `--incluir-auto-todos` está ativo, `AUTO_EXAUSTIVO` mede diretamente `codificar_tic3_auto()`. Durante a execução existe um `avaliacao_final_parcial_<conjunto>_<modo>.csv`, removido automaticamente no final se não houver erros.

### 2. Avaliação da Fase 2 sobre Planos Nativos (`TIC2`)

```bash
python avaliar_fase2.py                  # avalia no conjunto 'test' (por omissão)
python avaliar_fase2.py --conjunto dev   # avalia no conjunto 'dev'
```

Gera os gráficos `fase2_fig1_pipelines_vs_codecs*.png` e `fase2_fig2_estudo_ablacao*.png` a 300 DPI.

---

## Validação Lossless e Estatística

- **Reconstrução bit-a-bit (`MSE = 0`):** todas as pipelines `TIC3` (fixas e `AUTO`), `TIC2` e codecs padrão (`PNG` com `optimize=True`, `JPEG 2000` com `irreversible=False`, e `WebP` com `lossless=True, quality=100`, tratando a expansão `L → RGB` exata do VP8L) são validados píxel a píxel contra a imagem original.
- **Testes não-paramétricos emparelhados** (*du Prel et al., 2010*):
  - **Teste global de Friedman** aplicado **apenas às pipelines fixas TIC3** (`k = 9, n = 19` no `completo`), sem misturar o mínimo por imagem (`AUTO_TIC3`).
  - **Testes pareados de Wilcoxon *signed-rank*** com correção **Holm-Bonferroni** contra a pipeline fixa (`RCT_AVG_BLK`) e contra `AUTO_TIC3`.

---

## Autores

- **Cristiano Pereira** — *2025229838*
- **André Pires** — *2025221349*
- **Nayara de Oliveira** — *2025237068*

## Referências

- Enunciado TP2 — Teoria da Informação (2026–2027).