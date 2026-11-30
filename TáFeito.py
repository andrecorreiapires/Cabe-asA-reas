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
# 2. MÉTODOS ESTADO DA ARTE PARA IMAGENS RGB
# ==============================================================================
def calcular_entropia(dados: np.ndarray) -> float:
    """Calcula a entropia de 1ª ordem H(X) em bits/símbolo."""
    _, contagens = np.unique(dados, return_counts=True)
    probs = contagens / contagens.sum()
    return float(-np.sum(probs * np.log2(probs)))


def transformada_cor_ycocg_r(img: np.ndarray) -> tuple:
    """YCoCg-R (Reversible YCoCg - JPEG XR / HEVC Lossless)."""
    r = img[:, :, 0].astype(np.int32)
    g = img[:, :, 1].astype(np.int32)
    b = img[:, :, 2].astype(np.int32)

    co = r - b
    t = b + (co >> 1)
    cg = g - t
    y = t + (cg >> 1)
    return y, co, cg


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
        "H_YCoCgR": [],
        "H_Pred_MED": [],
        "H_Pred_GAP": [],
        "H_YCoCgR_MED": [],
        "H_YCoCgR_GAP": [],
        "Codec_PNG": [],
        "Codec_JPEG2000": [],
        "Codec_WebP": [],
    }

    print(f"\nA analisar {len(dev_files)} imagens do conjunto de DESENVOLVIMENTO...\n")

    for nome in dev_files:
        caminho = pasta / nome
        img_pil = Image.open(caminho)
        if img_pil.mode == "RGBA":
            img_pil = img_pil.convert("RGB")
        img = np.array(img_pil)

        # 1. Baseline sem processamento
        h_base = calcular_entropia(img)
        metricas["H_1a_Ordem"].append(h_base)

        # 2. Preditores Espaciais Estado da Arte (por canal RGB)
        canais = [img] if img.ndim == 2 else [img[:, :, c] for c in range(img.shape[2])]
        metricas["H_Pred_MED"].append(np.mean([calcular_entropia(preditor_2d_med(c)) for c in canais]))
        metricas["H_Pred_GAP"].append(np.mean([calcular_entropia(preditor_2d_gap(c)) for c in canais]))

        # 3. Decorrelação Espectral RGB (YCoCg-R) + Preditores Espaciais
        if img.ndim == 3 and img.shape[2] >= 3:
            canais_ycocg = transformada_cor_ycocg_r(img)
            metricas["H_YCoCgR"].append(np.mean([calcular_entropia(c) for c in canais_ycocg]))
            metricas["H_YCoCgR_MED"].append(np.mean([calcular_entropia(preditor_2d_med(c)) for c in canais_ycocg]))
            metricas["H_YCoCgR_GAP"].append(np.mean([calcular_entropia(preditor_2d_gap(c)) for c in canais_ycocg]))
        else:
            metricas["H_YCoCgR"].append(h_base)
            metricas["H_YCoCgR_MED"].append(metricas["H_Pred_MED"][-1])
            metricas["H_YCoCgR_GAP"].append(metricas["H_Pred_GAP"][-1])

        # 4. Codecs Lossless Padrão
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
def _desenhar_boxplot_grupo(metricas: dict, itens_grupo: list, titulo: str, ficheiro_saida: str):
    itens = [item for item in itens_grupo if item[0] in metricas]
    if not itens:
        return

    fig, ax = plt.subplots(figsize=(7.2, 4.5))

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
    ax.set_xticklabels(labels_plot, rotation=15, ha="right")

    # Linha separadora entre entropia teórica e codecs reais (no Gráfico 3)
    idx_codecs = next((i for i, (k, _, _, _) in enumerate(itens) if k.startswith("Codec_")), None)
    if idx_codecs is not None and idx_codecs > 0:
        ax.axvline(idx_codecs + 0.5, color="#2d3748", linestyle="--", linewidth=1.2)

    ax.set_ylabel("Entropia / Taxa de Compressão (bits/canal)")
    ax.set_title(titulo, pad=10, fontweight="bold")
    ax.set_ylim(3.2, 8.2)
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

    ax.legend(handles=handles, loc="lower left", ncol=2, frameon=True, fontsize=8.2)

    plt.tight_layout()
    plt.savefig(ficheiro_saida, dpi=300)
    print(f"[INFO] Gráfico guardado: '{ficheiro_saida}'")


def apresentar_resultados_e_3_boxplots(metricas: dict, nomes_ficheiros: list = None):
    # Gráfico 1: Efeito progressivo da decorrelação espectral e espacial em RGB
    grupo_1 = [
        ("H_1a_Ordem",   "Original H(X)",           "Baseline",                "#718096"),
        ("H_YCoCgR",     "Cor: YCoCg-R",            "Decorrelação Espectral",  "#2f855a"),
        ("H_Pred_GAP",   "Espacial: GAP (CALIC)",   "Decorrelação Espacial",   "#c53030"),
        ("H_YCoCgR_GAP", "Híbrido: YCoCg-R + GAP",  "Híbrido (Cor + Espaço)",  "#553c9a"),
    ]

    # Gráfico 2: Comparação dos dois principais preditores estado da arte (MED vs GAP)
    grupo_2 = [
        ("H_Pred_MED",   "Pred. MED (JPEG-LS)",     "Sem Transformada de Cor", "#dd6b20"),
        ("H_Pred_GAP",   "Pred. GAP (CALIC)",       "Sem Transformada de Cor", "#c53030"),
        ("H_YCoCgR_MED", "YCoCg-R + MED",           "Com YCoCg-R (RGB)",       "#6b46c1"),
        ("H_YCoCgR_GAP", "YCoCg-R + GAP",           "Com YCoCg-R (RGB)",       "#553c9a"),
    ]

    # Gráfico 3: Melhor fronteira teórica vs Codecs Lossless Estado da Arte
    grupo_3 = [
        ("H_YCoCgR_GAP",   "YCoCg-R + GAP (Teórico)", "Fronteira Entrópica",    "#553c9a"),
        ("Codec_PNG",      "PNG (DEFLATE)",           "Codecs Reais (Bitrate)", "#319795"),
        ("Codec_JPEG2000", "JPEG 2000 Lossless",      "Codecs Reais (Bitrate)", "#2c7a7b"),
        ("Codec_WebP",     "WebP Lossless",           "Codecs Reais (Bitrate)", "#234e52"),
    ]

    todos_unicos = []
    chaves_vistas = set()
    for item in (grupo_1 + grupo_2 + grupo_3):
        if item[0] not in chaves_vistas and item[0] in metricas:
            todos_unicos.append(item)
            chaves_vistas.add(item[0])

    base_mediana = np.median(metricas["H_1a_Ordem"])

    print("=" * 116)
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

        print(f"{rotulo:<26} | {q25:>6.3f} | {mediana:>8.3f} | {q75:>6.3f} | {iiq:>6.3f} | {media:>6.3f} ± {dp:<6.3f}   | -{ganho:>5.1f}%")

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
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    })

    _desenhar_boxplot_grupo(
        metricas, grupo_1,
        "1. Decorrelação Espectral (YCoCg-R) e Espacial (GAP) — Aerials (Dev)",
        "fig1_decorrelacao_rgb.png"
    )
    _desenhar_boxplot_grupo(
        metricas, grupo_2,
        "2. Preditores Espaciais Estado da Arte (MED vs. GAP) — Aerials (Dev)",
        "fig2_preditores_sota_rgb.png"
    )
    _desenhar_boxplot_grupo(
        metricas, grupo_3,
        "3. Fronteira Teórica vs. Codecs Lossless Estado da Arte — Aerials (Dev)",
        "fig3_codecs_estado_arte_rgb.png"
    )

    plt.show()


if __name__ == "__main__":
    dev_files, test_files = obter_divisao_dataset(PASTA_IMAGENS, FICHEIRO_DIVISAO, SEED)
    resultados = analisar_conjunto_desenvolvimento(PASTA_IMAGENS, dev_files)
    apresentar_resultados_e_3_boxplots(resultados, dev_files)