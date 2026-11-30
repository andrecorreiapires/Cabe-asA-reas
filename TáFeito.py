import io
import json
import random
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ==============================================================================
# 1. CONFIGURAÇÃO E DIVISÃO 50% DESENVOLVIMENTO / 50% TESTE
# ==============================================================================
PASTA_IMAGENS = Path(r"Folder das imagens")
FICHEIRO_DIVISAO = Path("divisao_dataset.json")
SEED = 100  # Garante reprodutibilidade científica para o artigo IEEE


def obter_divisao_dataset(pasta: Path, ficheiro_json: Path, seed: int = 100):
    if not pasta.exists():
        raise FileNotFoundError(f"A pasta não foi encontrada: {pasta}")

    if ficheiro_json.exists():
        with open(ficheiro_json, "r", encoding="utf-8") as f:
            dados = json.load(f)
        print(f"[INFO] Divisão carregada de '{ficheiro_json}' ({len(dados['dev'])} dev / {len(dados['test'])} test).")
        return dados["dev"], dados["test"]

    ficheiros = sorted([
        f.name for f in pasta.iterdir()
        if f.is_file() and f.suffix.lower() in {".tiff", ".tif"}
    ])

    if len(ficheiros) == 0:
        raise ValueError("Nenhum ficheiro .tiff encontrado na pasta especificada.")

    random.seed(seed)
    baralhados = ficheiros.copy()
    random.shuffle(baralhados)

    meio = len(baralhados) // 2
    dev_files = sorted(baralhados[:meio])
    test_files = sorted(baralhados[meio:])

    divisao = {
        "seed": seed,
        "total_ficheiros": len(ficheiros),
        "dev": dev_files,
        "test": test_files
    }

    with open(ficheiro_json, "w", encoding="utf-8") as f:
        json.dump(divisao, f, indent=4, ensure_ascii=False)

    print(f"[INFO] Nova divisão 50/50 criada e guardada em '{ficheiro_json}':")
    print(f"       -> Desenvolvimento: {len(dev_files)} imagens")
    print(f"       -> Teste (INTACTO): {len(test_files)} imagens")
    return dev_files, test_files


# ==============================================================================
# 2. ENTROPIA, AGRUPAMENTO, PREDITORES, TRANSFORMADAS E CODIFICADORES
# ==============================================================================
def calcular_entropia(dados: np.ndarray) -> float:
    """Calcula a entropia de 1ª ordem H(X) em bits/símbolo."""
    _, contagens = np.unique(dados, return_counts=True)
    probs = contagens / contagens.sum()
    return float(-np.sum(probs * np.log2(probs)))


def calcular_metricas_agrupamento_espacial(canal: np.ndarray) -> tuple:
    """
    Agrupa pares de píxeis horizontais adjacentes (X1, X2) num símbolo conjunto:
    - Devolve (H(X1, X2)/2, H(X2 | X1)) em bits/amostra.
    """
    c = canal.astype(np.int32)
    h_1 = calcular_entropia(c)

    p1 = c[:, 0::2]
    p2 = c[:, 1::2]
    pares = (p1 << 8) | p2

    h_conjunta = calcular_entropia(pares)
    h_agrup_por_amostra = h_conjunta / 2.0
    h_condicionada = h_conjunta - h_1
    return h_agrup_por_amostra, h_condicionada


def preditor_2d_media(canal: np.ndarray) -> np.ndarray:
    """Preditor Linear 2D Média: (W + N) // 2 (JPEG Lossless Modo 7)."""
    c = canal.astype(np.int32)
    a = c[1:, :-1]   # Esquerda (W)
    b = c[:-1, 1:]   # Cima (N)
    pred = (a + b) >> 1
    return c[1:, 1:] - pred


def preditor_2d_med(canal: np.ndarray) -> np.ndarray:
    """Median Edge Detector (MED - base do padrão JPEG-LS / LOCO-I)."""
    c = canal.astype(np.int32)
    a = c[1:, :-1]   # Esquerda (W)
    b = c[:-1, 1:]   # Cima (N)
    d = c[:-1, :-1]  # Diagonal superior esquerda (NW)

    max_ab = np.maximum(a, b)
    min_ab = np.minimum(a, b)

    pred = np.where(d >= max_ab, min_ab,
           np.where(d <= min_ab, max_ab, a + b - d))
    return c[1:, 1:] - pred


def preditor_2d_gap(canal: np.ndarray) -> np.ndarray:
    """Gradient-Adjusted Prediction (GAP - base do algoritmo CALIC)."""
    c = canal.astype(np.int32)
    alvo = c[2:, 2:-1]
    W = c[2:, 1:-2]
    N = c[1:-1, 2:-1]
    NW = c[1:-1, 1:-2]
    NE = c[1:-1, 3:]
    WW = c[2:, :-3]
    NN = c[:-2, 2:-1]
    NNE = c[:-2, 3:]

    dh = np.abs(W - WW) + np.abs(N - NW) + np.abs(NE - N)
    dv = np.abs(W - NW) + np.abs(N - NN) + np.abs(NE - NNE)
    diff = dv - dh

    pred = (W + N) / 2.0 + (NE - NW) / 4.0

    pred = np.where(diff > 32, (pred + W) / 2.0,
           np.where(diff > 8, (3.0 * pred + W) / 4.0,
           np.where(diff < -32, (pred + N) / 2.0,
           np.where(diff < -8, (3.0 * pred + N) / 4.0, pred))))

    pred = np.where(diff > 80, W,
           np.where(diff < -80, N, pred))

    return alvo - np.round(pred).astype(np.int32)


def mapear_zigzag(residuos: np.ndarray) -> np.ndarray:
    """Mapeamento bijetivo de Rice: converte resíduos com sinal para [0, 510]."""
    r = residuos.astype(np.int32)
    return np.where(r >= 0, 2 * r, -2 * r - 1)


def transformada_bwt(dados_1d: np.ndarray, tamanho_bloco: int = 1024) -> np.ndarray:
    """Burrows-Wheeler Transform (BWT) aplicada por blocos de tamanho fixo."""
    seq = dados_1d.ravel().astype(np.int32)
    saida = np.empty_like(seq)

    for inicio in range(0, len(seq), tamanho_bloco):
        bloco = seq[inicio:inicio + tamanho_bloco]
        n = len(bloco)
        s = bloco.astype(">u2").tobytes()
        ss = s + s
        ordem = sorted(range(0, 2 * n, 2), key=lambda i: ss[i:i + 2 * n])
        ultimos_bytes = b"".join(ss[i + 2 * n - 2 : i + 2 * n] for i in ordem)
        saida[inicio:inicio + n] = np.frombuffer(ultimos_bytes, dtype=">u2").astype(np.int32)

    return saida


def transformada_mtf(dados_1d: np.ndarray) -> np.ndarray:
    """Move-to-Front (MTF): converte localidade contextual em índices pequenos."""
    seq = dados_1d.ravel().tolist()
    if not seq:
        return np.array([], dtype=np.int32)

    max_val = max(max(seq), 255)
    alfabeto = list(range(max_val + 1))
    saida = []

    append = saida.append
    index = alfabeto.index
    pop = alfabeto.pop
    insert = alfabeto.insert

    for s in seq:
        idx = index(s)
        append(idx)
        if idx > 0:
            pop(idx)
            insert(0, s)

    return np.array(saida, dtype=np.int32)


def analisar_rle(dados_1d: np.ndarray, bits_por_simbolo: int = 8) -> tuple:
    """
    Avalia Run-Length Encoding (RLE) em duas variantes:
    1. Bitrate efetivo (bits/amostra) do RLE PackBits (padrão TIFF).
    2. Entropia normalizada (bits/amostra) após Zero-Run RLE (estilo bzip2).
    """
    seq = dados_1d.ravel()
    n = len(seq)
    if n == 0:
        return 0.0, 0.0

    # 1) RLE PackBits (corridas >= 3 usam 2 tokens; literais até 128 usam L+1 tokens)
    mudancas = np.nonzero(seq[1:] != seq[:-1])[0] + 1
    inicios = np.concatenate(([0], mudancas))
    comprimentos = np.diff(np.concatenate((inicios, [n])))

    total_tokens = 0
    lit_acum = 0
    for comp in comprimentos:
        if comp >= 3:
            if lit_acum > 0:
                total_tokens += lit_acum + (lit_acum + 127) // 128
                lit_acum = 0
            total_tokens += 2 * ((comp + 129) // 130)
        else:
            lit_acum += comp
    if lit_acum > 0:
        total_tokens += lit_acum + (lit_acum + 127) // 128

    bitrate_packbits = float((total_tokens * bits_por_simbolo) / n)

    # 2) Zero-Run RLE (substitui sequências de zeros por tokens de corrida)
    tokens_zrle = []
    append = tokens_zrle.append
    zeros = 0
    for v in seq:
        if v == 0:
            zeros += 1
        else:
            if zeros > 0:
                append(-zeros)
                zeros = 0
            append(int(v))
    if zeros > 0:
        append(-zeros)

    arr_zrle = np.array(tokens_zrle, dtype=np.int32)
    h_zrle_norm = float((len(arr_zrle) / n) * calcular_entropia(arr_zrle))

    return bitrate_packbits, h_zrle_norm


def medir_bitrate_golomb_rice(residuos: np.ndarray) -> float:
    """
    Calcula o bitrate efetivo (bits/canal) da codificação Golomb-Rice ótima
    com parâmetro M = 2^k (k em 0..7) sobre resíduos mapeados por ZigZag.
    """
    u = mapear_zigzag(residuos).ravel().astype(np.int64)
    n = u.size
    melhor_bits = float("inf")

    for k in range(8):
        # Comprimento de cada símbolo: quociente em unário (u >> k) + 1 bit stop + k bits resto
        bits_k = int(np.sum((u >> k) + 1 + k)) + 3  # +3 bits overhead para guardar k
        if bits_k < melhor_bits:
            melhor_bits = bits_k

    return float(melhor_bits / n)


def medir_bitrate_codec_pil(img_pil: Image.Image, formato: str, **kwargs) -> float:
    """Comprime a imagem em memória e devolve o bitrate efetivo em bits/canal."""
    arr = np.array(img_pil)
    total_amostras = arr.size
    buf = io.BytesIO()
    img_pil.save(buf, format=formato, **kwargs)
    bits_totais = len(buf.getvalue()) * 8.0
    return bits_totais / total_amostras


# ==============================================================================
# 3. EXECUÇÃO DA ANÁLISE (EXCLUSIVAMENTE NOS DADOS DE DESENVOLVIMENTO)
# ==============================================================================
def analisar_conjunto_desenvolvimento(pasta: Path, dev_files: list):
    metricas = {
        "H_1a_Ordem": [],
        "H_Agrup_Pares": [],
        "H_Condicionada": [],
        "H_Pred_Media2D": [],
        "H_Pred_MED": [],
        "H_Pred_GAP": [],
        "Bitrate_Orig_RLE": [],
        "H_Orig_BWT_MTF": [],
        "H_GAP_BWT_MTF": [],
        "H_GAP_BWT_MTF_RLE": [],
        "Bitrate_GAP_GolombRice": [],
        "Codec_PNG": [],
        "Codec_JPEG2000": [],
        "Codec_WebP": [],
    }

    print(f"\nA analisar {len(dev_files)} imagens do conjunto de DESENVOLVIMENTO...\n")

    for idx, nome in enumerate(dev_files, start=1):
        print(f"  [{idx:02d}/{len(dev_files):02d}] A processar {nome}...")
        caminho = pasta / nome
        img_pil = Image.open(caminho)
        if img_pil.mode == "RGBA":
            img_pil = img_pil.convert("RGB")
        img = np.array(img_pil)

        # 1. Baseline sem processamento
        metricas["H_1a_Ordem"].append(calcular_entropia(img))

        canais = [img] if img.ndim == 2 else [img[:, :, c] for c in range(img.shape[2])]

        # 2. Agrupamento Espacial (Pares) e Entropia Condicionada
        agrup_vals, cond_vals = zip(*[calcular_metricas_agrupamento_espacial(c) for c in canais])
        metricas["H_Agrup_Pares"].append(float(np.mean(agrup_vals)))
        metricas["H_Condicionada"].append(float(np.mean(cond_vals)))

        # 3. Preditores Espaciais 2D (Média 2D, MED e GAP)
        res_m2d = [preditor_2d_media(c) for c in canais]
        res_med = [preditor_2d_med(c) for c in canais]
        res_gap = [preditor_2d_gap(c) for c in canais]

        metricas["H_Pred_Media2D"].append(float(np.mean([calcular_entropia(r) for r in res_m2d])))
        metricas["H_Pred_MED"].append(float(np.mean([calcular_entropia(r) for r in res_med])))
        metricas["H_Pred_GAP"].append(float(np.mean([calcular_entropia(r) for r in res_gap])))

        # 4. Transformadas de Contexto: BWT, MTF e RLE
        rle_orig_canais = []
        h_orig_bwt_mtf_canais = []
        h_gap_bwt_mtf_canais = []
        h_gap_bwt_mtf_rle_canais = []

        for c, r_gap in zip(canais, res_gap):
            # RLE direto nos píxeis originais
            br_rle_orig, _ = analisar_rle(c, bits_por_simbolo=8)
            rle_orig_canais.append(br_rle_orig)

            # BWT + MTF nos píxeis originais
            mtf_orig = transformada_mtf(transformada_bwt(c, tamanho_bloco=1024))
            h_orig_bwt_mtf_canais.append(calcular_entropia(mtf_orig))

            # GAP (ZigZag) -> BWT -> MTF -> Zero-Run RLE
            gap_zz = mapear_zigzag(r_gap)
            mtf_gap = transformada_mtf(transformada_bwt(gap_zz, tamanho_bloco=1024))
            h_gap_bwt_mtf_canais.append(calcular_entropia(mtf_gap))
            _, h_zrle_gap = analisar_rle(mtf_gap, bits_por_simbolo=9)
            h_gap_bwt_mtf_rle_canais.append(h_zrle_gap)

        metricas["Bitrate_Orig_RLE"].append(float(np.mean(rle_orig_canais)))
        metricas["H_Orig_BWT_MTF"].append(float(np.mean(h_orig_bwt_mtf_canais)))
        metricas["H_GAP_BWT_MTF"].append(float(np.mean(h_gap_bwt_mtf_canais)))
        metricas["H_GAP_BWT_MTF_RLE"].append(float(np.mean(h_gap_bwt_mtf_rle_canais)))

        # 5. Codificação de Golomb-Rice (sobre resíduos GAP)
        metricas["Bitrate_GAP_GolombRice"].append(
            float(np.mean([medir_bitrate_golomb_rice(r) for r in res_gap]))
        )

        # 6. Codecs Lossless Padrão
        metricas["Codec_PNG"].append(medir_bitrate_codec_pil(img_pil, "PNG", optimize=True))
        try:
            metricas["Codec_JPEG2000"].append(medir_bitrate_codec_pil(img_pil, "JPEG2000", irreversible=False))
        except Exception:
            pass
        try:
            metricas["Codec_WebP"].append(medir_bitrate_codec_pil(img_pil, "WEBP", lossless=True, quality=100))
        except Exception:
            pass

    return {k: v for k, v in metricas.items() if len(v) > 0}


# ==============================================================================
# 4. TABELA ESTATÍSTICA, OUTLIERS E GERAÇÃO DOS 3 BOXPLOTS
# ==============================================================================
def _desenhar_boxplot_grupo(metricas: dict, itens_grupo: list, titulo: str, ficheiro_saida: str, idx_separador: int = None):
    itens = [item for item in itens_grupo if item[0] in metricas]
    if not itens:
        return

    fig, ax = plt.subplots(figsize=(7.4, 4.6))

    dados_plot = [metricas[k] for k, _, _, _ in itens]
    labels_plot = [r for _, r, _, _ in itens]
    cores_plot = [c for _, _, _, c in itens]

    bp = ax.boxplot(
        dados_plot,
        widths=0.45,
        patch_artist=True,
        showmeans=True,
        meanprops=dict(marker="D", markeredgecolor="black", markerfacecolor="white", markersize=5),
        medianprops=dict(color="black", linewidth=1.8),
        boxprops=dict(linewidth=1.1),
        whiskerprops=dict(linewidth=1.1),
        capprops=dict(linewidth=1.1),
        flierprops=dict(marker="o", markersize=5.5, markerfacecolor="#e53e3e", markeredgecolor="black", alpha=0.85)
    )

    for patch, cor in zip(bp["boxes"], cores_plot):
        patch.set_facecolor(cor)
        patch.set_alpha(0.88)

    ax.set_xticks(range(1, len(labels_plot) + 1))
    ax.set_xticklabels(labels_plot, rotation=16, ha="right")

    if idx_separador is not None and 0 < idx_separador < len(itens):
        ax.axvline(idx_separador + 0.5, color="#2d3748", linestyle="--", linewidth=1.2)

    ax.set_ylabel("Entropia / Taxa Efetiva (bits/canal)")
    ax.set_title(titulo, pad=10, fontweight="bold")
    ax.set_ylim(2.8, 8.6)
    ax.grid(axis="y", linestyle=":", alpha=0.75)

    categorias_vistas = {}
    for _, _, cat, cor in itens:
        if cat not in categorias_vistas:
            categorias_vistas[cat] = cor

    handles = [Patch(facecolor=cor, edgecolor="black", alpha=0.88, label=cat)
               for cat, cor in categorias_vistas.items()]
    handles.append(plt.Line2D([0], [0], marker="D", color="w", label="Média",
                              markerfacecolor="white", markeredgecolor="black", markersize=5))
    handles.append(plt.Line2D([0], [0], marker="o", color="w", label="Outlier (1.5×IIQ)",
                              markerfacecolor="#e53e3e", markeredgecolor="black", markersize=5))

    ax.legend(handles=handles, loc="lower left", ncol=2, frameon=True, fontsize=8.0)

    plt.tight_layout()
    plt.savefig(ficheiro_saida, dpi=300)
    print(f"[INFO] Gráfico guardado: '{ficheiro_saida}'")


def apresentar_resultados_e_3_boxplots(metricas: dict, nomes_ficheiros: list = None):
    # Gráfico 1: Agrupamento Espacial e Preditores 2D (sem transformadas de cor)
    grupo_1 = [
        ("H_1a_Ordem",     "Original H(X)",           "Baseline",               "#718096"),
        ("H_Agrup_Pares",  "Agrup. Pares H(X1,X2)/2", "Agrupamento Espacial",   "#2b6cb0"),
        ("H_Condicionada", "Condic. H(X2|X1)",        "Agrupamento Espacial",   "#3182ce"),
        ("H_Pred_Media2D", "Pred. Média 2D",          "Preditores Espaciais",   "#d69e2e"),
        ("H_Pred_MED",     "Pred. MED (JPEG-LS)",     "Preditores Espaciais",   "#dd6b20"),
        ("H_Pred_GAP",     "Pred. GAP (CALIC)",       "Preditores Espaciais",   "#c53030"),
    ]

    # Gráfico 2: Transformadas de Contexto (BWT, MTF e RLE)
    grupo_2 = [
        ("H_1a_Ordem",        "Original H(X)",           "Sem Predição",         "#718096"),
        ("Bitrate_Orig_RLE",  "Orig. + RLE (PackBits)",  "Sem Predição",         "#a0aec0"),
        ("H_Orig_BWT_MTF",    "Orig. + BWT + MTF",       "Sem Predição",         "#4a5568"),
        ("H_Pred_GAP",        "Pred. GAP",               "Sobre Resíduos GAP",   "#c53030"),
        ("H_GAP_BWT_MTF",     "GAP + BWT + MTF",         "Sobre Resíduos GAP",   "#805ad5"),
        ("H_GAP_BWT_MTF_RLE", "GAP + BWT + MTF + RLE",   "Sobre Resíduos GAP",   "#553c9a"),
    ]

    # Gráfico 3: Fronteira Teórica vs. Golomb-Rice e Codecs Lossless Padrão
    grupo_3 = [
        ("H_Pred_GAP",             "Pred. GAP (Teórico)",    "Fronteira Entrópica",    "#c53030"),
        ("Bitrate_GAP_GolombRice", "GAP + Golomb-Rice",      "Codificador Dedicado",   "#6b46c1"),
        ("Codec_PNG",              "PNG (DEFLATE)",          "Codecs Padrão (Bitrate)", "#319795"),
        ("Codec_JPEG2000",         "JPEG 2000 Lossless",     "Codecs Padrão (Bitrate)", "#2c7a7b"),
        ("Codec_WebP",             "WebP Lossless",          "Codecs Padrão (Bitrate)", "#234e52"),
    ]

    todos_unicos = []
    chaves_vistas = set()
    for item in (grupo_1 + grupo_2 + grupo_3):
        if item[0] not in chaves_vistas and item[0] in metricas:
            todos_unicos.append(item)
            chaves_vistas.add(item[0])

    base_mediana = np.median(metricas["H_1a_Ordem"])

    print("\n" + "=" * 116)
    print(f"{'MÉTODO / ABORDAGEM':<26} | {'Q1':>6} | {'MED (Q2)':>8} | {'Q3':>6} | {'IIQ':>6} | {'MÉDIA ± DP':<17} | {'GANHO'}")
    print("=" * 116)

    info_outliers = []

    for chave, rotulo, _, _ in todos_unicos:
        vals = np.array(metricas[chave])
        q25, mediana, q75 = np.percentile(vals, [25, 50, 75])
        iiq = q75 - q25
        media = np.mean(vals)
        dp = np.std(vals)
        ganho = ((base_mediana - mediana) / base_mediana) * 100.0

        print(f"{rotulo:<26} | {q25:>6.3f} | {mediana:>8.3f} | {q75:>6.3f} | {iiq:>6.3f} | {media:>6.3f} ± {dp:<6.3f}   | {-ganho:>+6.1f}%")

        lim_inf = q25 - 1.5 * iiq
        lim_sup = q75 + 1.5 * iiq

        out_inf, out_sup = [], []
        for idx, v in enumerate(vals):
            etiqueta = f" [{nomes_ficheiros[idx]}]" if nomes_ficheiros and idx < len(nomes_ficheiros) else ""
            if v < lim_inf:
                out_inf.append(f"{v:.3f} bpc{etiqueta}")
            elif v > lim_sup:
                out_sup.append(f"{v:.3f} bpc{etiqueta}")

        info_outliers.append((rotulo, lim_inf, lim_sup, out_inf, out_sup))

    print("=" * 116)

    print("\nANÁLISE DE OUTLIERS (Critério de Tukey: < Q1 - 1.5*IIQ  ou  > Q3 + 1.5*IIQ)")
    print("-" * 116)
    for rotulo, lim_inf, lim_sup, out_inf, out_sup in info_outliers:
        if out_inf or out_sup:
            detalhes = []
            if out_inf:
                detalhes.append(f"Inferiores (< {lim_inf:.3f}): {', '.join(out_inf)}")
            if out_sup:
                detalhes.append(f"Superiores (> {lim_sup:.3f}): {', '.join(out_sup)}")
            print(f"• {rotulo:<25} -> {' | '.join(detalhes)}")
    print("-" * 116 + "\n")

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 9,
    })

    _desenhar_boxplot_grupo(
        metricas, grupo_1,
        "1. Agrupamento Espacial e Preditores 2D — Aerials (Dev)",
        "fig1_agrupamento_predicao.png"
    )
    _desenhar_boxplot_grupo(
        metricas, grupo_2,
        "2. Transformadas de Contexto (BWT, MTF e RLE) — Aerials (Dev)",
        "fig2_transformadas_bwt_mtf_rle.png"
    )
    _desenhar_boxplot_grupo(
        metricas, grupo_3,
        "3. Fronteira Teórica vs. Golomb-Rice e Codecs Lossless — Aerials (Dev)",
        "fig3_codecs_golomb_rice.png",
        idx_separador=1
    )

    plt.show()


if __name__ == "__main__":
    dev_files, test_files = obter_divisao_dataset(PASTA_IMAGENS, FICHEIRO_DIVISAO, SEED)
    resultados = analisar_conjunto_desenvolvimento(PASTA_IMAGENS, dev_files)
    apresentar_resultados_e_3_boxplots(resultados, dev_files)