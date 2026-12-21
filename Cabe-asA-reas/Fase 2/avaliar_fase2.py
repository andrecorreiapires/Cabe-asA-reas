"""
avaliar_fase2.py — Avaliação Experimental Completa da Fase 2 (Pontos 7, 8 e 9)

Executa sobre o conjunto escolhido ('test' ou 'dev' em divisao_dataset.json) operando
exclusivamente sobre os planos de cor nativos (R, G, B / Grayscale):
  1. Verificação automática bit-a-bit (MSE == 0) para todas as 4 pipelines e ablações.
  2. Comparação das 4 Pipelines Experimentais (P1 a P4) + Codecs Padrão (PNG, JPEG 2000, WebP):
       - P1: Planos RGB + GAP + Golomb-Rice Global
       - P2: Planos RGB + Average + Golomb-Rice Blocos (32x32)
       - P3: Planos RGB + GAP + Golomb-Rice Blocos (32x32)  [antiga P4]
       - P4: Planos RGB + GAP + Context-Adaptive Golomb-Rice (causal píxel a píxel)
  3. Estudo de Ablação rigoroso da melhor pipeline (P4), incluindo overhead real:
       - Completa (P4): Planos RGB + GAP + Context-Adaptive GR
       - Ablação 1 (GAP -> MED): Planos RGB + MED + Context-Adaptive GR
       - Ablação 2 (GAP -> Paeth): Planos RGB + Paeth + Context-Adaptive GR
       - Ablação 3 (GAP -> Average): Planos RGB + Average + Context-Adaptive GR
       - Ablação 4 (GAP -> SUB 1D): Planos RGB + SUB + Context-Adaptive GR
       - Ablação 5 (Context-Adaptive GR -> GR Blocos 32x32): corresponde à P3
       - Ablação 6 (Context-Adaptive GR -> GR Global): corresponde à P1
       - Ablação 7 (-Preditor -> NONE): Planos RGB + Sem Preditor + Context-Adaptive GR
  4. Testes Estatísticos (du Prel et al., 2010):
       - Teste não-paramétrico global de Friedman (amostras emparelhadas)
       - Testes pareados post-hoc de Wilcoxon signed-rank (com correção Holm-Bonferroni)
  5. Geração de 2 gráficos publication-ready (300 DPI) para o relatório IEEE (máx. 6 páginas).

Utilização:
    python avaliar_fase2.py                  # corre no conjunto 'test' (por omissão)
    python avaliar_fase2.py --conjunto dev   # corre no conjunto 'dev'
"""

import argparse
import io
import json
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.stats import friedmanchisquare, wilcoxon
import matplotlib.pyplot as plt

from codec_core_tic2 import (
    comprimir_array_para_bytes,
    descomprimir_bytes_para_array,
)

# ==============================================================================
# CONFIGURAÇÃO (Ajustar apenas PASTA_IMAGENS se necessário)
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
PASTA_IMAGENS = (
    BASE_DIR / "Folder das imagens"
    if (BASE_DIR / "Folder das imagens").exists()
    else BASE_DIR.parent / "Folder das imagens"
)

FICHEIRO_DIVISAO = (
    BASE_DIR / "divisao_dataset.json"
    if (BASE_DIR / "divisao_dataset.json").exists()
    else Path("divisao_dataset.json")
)
CONJUNTO_AVALIACAO = "test"  # "test" ou "dev"


def carregar_lista_ficheiros(ficheiro_json: Path, conjunto: str) -> list[str]:
    if not ficheiro_json.exists():
        raise FileNotFoundError(
            f"'{ficheiro_json}' não encontrado. Corre primeiro a divisão 50/50 da Fase 1."
        )
    with open(ficheiro_json, "r", encoding="utf-8") as f:
        dados = json.load(f)
    if conjunto not in dados:
        raise KeyError(f"Chave '{conjunto}' não encontrada em '{ficheiro_json}'.")
    return dados[conjunto]


def medir_codec_pil(
    img_pil: Image.Image, img_orig: np.ndarray, formato: str, **kwargs
) -> tuple[float, float, float]:
    """Mede bitrate (bpc), t_enc e t_dec via Pillow validando reconstrução bit-a-bit."""
    buf = io.BytesIO()
    t0 = time.perf_counter()
    img_pil.save(buf, format=formato, **kwargs)
    t_enc = time.perf_counter() - t0
    raw = buf.getvalue()

    t1 = time.perf_counter()
    with Image.open(io.BytesIO(raw)) as dec:
        dec_arr = np.asarray(dec, dtype=np.uint8)
    t_dec = time.perf_counter() - t1

    orig_cmp = img_orig[:, :, None] if img_orig.ndim == 2 else img_orig
    if dec_arr.ndim == 2:
        dec_arr = dec_arr[:, :, None]

    # WebP lossless (VP8L) não tem modo L nativo e descodifica cinzentos como RGB (R == G == B)
    if orig_cmp.shape[2] == 1 and dec_arr.ndim == 3 and dec_arr.shape[2] == 3:
        cinzento_exato = (
            np.array_equal(dec_arr[:, :, 0], dec_arr[:, :, 1])
            and np.array_equal(dec_arr[:, :, 1], dec_arr[:, :, 2])
        )
        dec_cmp = dec_arr[:, :, :1] if cinzento_exato else dec_arr
    else:
        dec_cmp = dec_arr

    if not np.array_equal(orig_cmp, dec_cmp):
        raise AssertionError(
            f"FALHA LOSSLESS no codec de referência '{formato}'! "
            f"Shape original={orig_cmp.shape}, descodificado={dec_arr.shape}"
        )

    bpc = (len(raw) * 8.0) / img_orig.size
    return bpc, t_enc, t_dec


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Aplica correção de Holm-Bonferroni para múltiplas comparações pareadas."""
    m = len(p_values)
    indices_ord = np.argsort(p_values)
    p_corr = [0.0] * m
    max_prev = 0.0
    for rank, idx in enumerate(indices_ord):
        val = min(1.0, p_values[idx] * (m - rank))
        max_prev = max(max_prev, val)
        p_corr[idx] = max_prev
    return p_corr


def wilcoxon_seguro(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Executa teste de Wilcoxon lidando com o caso em que todas as diferenças são zero."""
    if np.allclose(a, b):
        return 0.0, 1.0
    st, pv = wilcoxon(a, b)
    return float(st), float(pv)


def executar_avaliacao_completa(pasta: Path, file_list: list[str], conjunto: str):
    # Configurações a avaliar sobre planos de cor independentes (R, G, B / Gray)
    experimentos = {
        # --- 4 Pipelines Experimentais ---
        "P1_Planos_GAP_GRGlobal":        ("GAP",     "GR_GLOBAL",   32),
        "P2_Planos_Average_GRBlocos":    ("AVERAGE", "GR_BLOCOS",   32),
        "P3_Planos_GAP_GRBlocos":        ("GAP",     "GR_BLOCOS",   32),
        "P4_Planos_GAP_GRContexto":      ("GAP",     "GR_CONTEXTO", 32),
        # --- Variantes adicionais para o Estudo de Ablação da P4 ---
        "Abl_Planos_MED_GRContexto":     ("MED",     "GR_CONTEXTO", 32),
        "Abl_Planos_Paeth_GRContexto":   ("PAETH",   "GR_CONTEXTO", 32),
        "Abl_Planos_Average_GRContexto": ("AVERAGE", "GR_CONTEXTO", 32),
        "Abl_Planos_SUB_GRContexto":     ("SUB",     "GR_CONTEXTO", 32),
        "Abl_Planos_SemPred_GRContexto": ("NONE",    "GR_CONTEXTO", 32),
    }

    resultados_bpc = {k: [] for k in experimentos}
    tempos_enc = {k: [] for k in experimentos}
    tempos_dec = {k: [] for k in experimentos}

    codecs_std = {"PNG": [], "JPEG2000": [], "WebP": []}
    tempos_enc_std = {"PNG": [], "JPEG2000": [], "WebP": []}
    tempos_dec_std = {"PNG": [], "JPEG2000": [], "WebP": []}

    nome_conj = conjunto.upper()
    print(f"A executar avaliação lossless rigorosa em {len(file_list)} imagens de {nome_conj} (Planos de Cor)...\n")

    for idx, nome in enumerate(file_list, start=1):
        with Image.open(pasta / nome) as im_raw:
            if im_raw.mode not in ("L", "RGB"):
                print(
                    f"[AVISO] '{nome}' tem modo '{im_raw.mode}'; convertido para 'RGB' (8-bit).",
                    file=sys.stderr,
                )
                img_pil = im_raw.convert("RGB")
            else:
                img_pil = im_raw.copy()
        img = np.array(img_pil, dtype=np.uint8)
        n_amostras = img.size

        for exp_nome, (pred, ent, bloco) in experimentos.items():
            t0 = time.perf_counter()
            bitstream = comprimir_array_para_bytes(img, pred, ent, bloco)
            t1 = time.perf_counter()
            img_rec = descomprimir_bytes_para_array(bitstream)
            t2 = time.perf_counter()

            # Garantia absoluta de compressão não destrutiva (bit-a-bit)
            if not np.array_equal(img, img_rec):
                max_err = int(np.max(np.abs(img.astype(np.int32) - img_rec.astype(np.int32))))
                raise AssertionError(
                    f"FALHA LOSSLESS em '{nome}' [{exp_nome}]! Erro máximo = {max_err}"
                )

            resultados_bpc[exp_nome].append((len(bitstream) * 8.0) / n_amostras)
            tempos_enc[exp_nome].append(t1 - t0)
            tempos_dec[exp_nome].append(t2 - t1)

        # Benchmarks industriais (com validação lossless e tempos)
        for cname, fmt, kw in (
            ("PNG", "PNG", {"optimize": True}),
            ("JPEG2000", "JPEG2000", {"irreversible": False}),
            ("WebP", "WEBP", {"lossless": True, "quality": 100}),
        ):
            try:
                bpc, te, td = medir_codec_pil(img_pil, img, fmt, **kw)
                codecs_std[cname].append(bpc)
                tempos_enc_std[cname].append(te)
                tempos_dec_std[cname].append(td)
            except AssertionError:
                raise
            except Exception as exc:
                print(f"[AVISO] Codec '{cname}' indisponível para '{nome}': {exc}", file=sys.stderr)

        print(
            f"  [{idx:02d}/{len(file_list):02d}] {nome:<14} | "
            f"P1: {resultados_bpc['P1_Planos_GAP_GRGlobal'][-1]:.3f} | "
            f"P2: {resultados_bpc['P2_Planos_Average_GRBlocos'][-1]:.3f} | "
            f"P3: {resultados_bpc['P3_Planos_GAP_GRBlocos'][-1]:.3f} | "
            f"P4: {resultados_bpc['P4_Planos_GAP_GRContexto'][-1]:.3f} bpc [LOSSLESS OK]"
        )

    n_imgs = len(file_list)
    codecs_validos = {k: v for k, v in codecs_std.items() if len(v) == n_imgs}
    return (
        resultados_bpc,
        tempos_enc,
        tempos_dec,
        codecs_validos,
        {k: tempos_enc_std[k] for k in codecs_validos},
        {k: tempos_dec_std[k] for k in codecs_validos},
    )


def relatorio_estatistico_e_graficos(
    resultados_bpc,
    tempos_enc,
    tempos_dec,
    codecs_std,
    tempos_enc_std,
    tempos_dec_std,
    conjunto: str,
):
    nome_conj = conjunto.upper()
    sufixo_fig = f"_{conjunto.lower()}" if conjunto.lower() != "test" else ""

    # --------------------------------------------------------------------------
    # TABELA 1: COMPARAÇÃO DAS 4 PIPELINES E CODECS PADRÃO
    # --------------------------------------------------------------------------
    linhas_p = [
        ("P1_Planos_GAP_GRGlobal",     "P1: RGB + GAP + GR Global",           resultados_bpc["P1_Planos_GAP_GRGlobal"]),
        ("P2_Planos_Average_GRBlocos", "P2: RGB + Average + GR Blocos",       resultados_bpc["P2_Planos_Average_GRBlocos"]),
        ("P3_Planos_GAP_GRBlocos",     "P3: RGB + GAP + GR Blocos (32x32)",   resultados_bpc["P3_Planos_GAP_GRBlocos"]),
        ("P4_Planos_GAP_GRContexto",   "P4: RGB + GAP + Context-Adaptive GR", resultados_bpc["P4_Planos_GAP_GRContexto"]),
    ]

    print("\n" + "=" * 124)
    print(f"TABELA I — DESEMPENHO DAS 4 PIPELINES (PLANOS DE COR) E CODECS PADRÃO NO CONJUNTO DE {nome_conj} (bpc)")
    print("=" * 124)
    print(f"{'PIPELINE / CODEC':<38} | {'Q1':>6} | {'MEDIANA':>8} | {'Q3':>6} | {'IIQ':>6} | {'MÉDIA ± DP':<17} | {'T_ENC (s)':>9} | {'T_DEC (s)':>9}")
    print("-" * 124)

    for chave, rotulo, vals in linhas_p:
        arr = np.array(vals)
        q1, med, q3 = np.percentile(arr, [25, 50, 75])
        t_e = np.median(tempos_enc[chave])
        t_d = np.median(tempos_dec[chave])
        print(
            f"{rotulo:<38} | {q1:>6.3f} | {med:>8.3f} | {q3:>6.3f} | {q3-q1:>6.3f} | "
            f"{np.mean(arr):>6.3f} ± {np.std(arr):<6.3f}   | {t_e:>9.3f} | {t_d:>9.3f}"
        )

    print("-" * 124)
    for cname, vals in codecs_std.items():
        arr = np.array(vals)
        q1, med, q3 = np.percentile(arr, [25, 50, 75])
        t_e = np.median(tempos_enc_std[cname])
        t_d = np.median(tempos_dec_std[cname])
        print(
            f"{'Ref: ' + cname:<38} | {q1:>6.3f} | {med:>8.3f} | {q3:>6.3f} | {q3-q1:>6.3f} | "
            f"{np.mean(arr):>6.3f} ± {np.std(arr):<6.3f}   | {t_e:>9.3f} | {t_d:>9.3f}"
        )
    print("=" * 124)

    # Teste de Friedman nas 4 pipelines
    stat_f, p_friedman = friedmanchisquare(
        resultados_bpc["P1_Planos_GAP_GRGlobal"],
        resultados_bpc["P2_Planos_Average_GRBlocos"],
        resultados_bpc["P3_Planos_GAP_GRBlocos"],
        resultados_bpc["P4_Planos_GAP_GRContexto"],
    )
    print(f"\n[TESTE DE FRIEDMAN — 4 Pipelines] Chi2 = {stat_f:.4f}, p-value = {p_friedman:.4e}")

    # Testes pareados de Wilcoxon contra P4 (com correção Holm-Bonferroni)
    p4_vals = np.array(resultados_bpc["P4_Planos_GAP_GRContexto"])
    comparacoes = [
        ("P4 vs. P1 (GAP + GR Global)",       resultados_bpc["P1_Planos_GAP_GRGlobal"]),
        ("P4 vs. P2 (Average + GR Blocos)",   resultados_bpc["P2_Planos_Average_GRBlocos"]),
        ("P4 vs. P3 (GAP + GR Blocos 32x32)", resultados_bpc["P3_Planos_GAP_GRBlocos"]),
    ]
    for cname in codecs_std:
        comparacoes.append((f"P4 vs. {cname}", codecs_std[cname]))

    p_raw = []
    stats_w = []
    for _, v_other in comparacoes:
        st, pv = wilcoxon_seguro(p4_vals, np.array(v_other))
        stats_w.append(st)
        p_raw.append(pv)
    p_adj = holm_bonferroni(p_raw)

    print("\n[TESTES PAREADOS DE WILCOXON SIGNED-RANK (Correção Holm-Bonferroni)]")
    for (label, v_other), st, pa in zip(comparacoes, stats_w, p_adj):
        diff_med = np.median(p4_vals) - np.median(v_other)
        sig = "Significativo (p < 0.05)" if pa < 0.05 else "Não significativo"
        print(f"  • {label:<42} | Delta Med = {diff_med:>+6.3f} bpc | W = {st:>5.1f} | p_adj = {pa:.4e} [{sig}]")

    # --------------------------------------------------------------------------
    # TABELA 2: ESTUDO DE ABLAÇÃO DA MELHOR PIPELINE P4 (PONTO 9)
    # --------------------------------------------------------------------------
    ablacoes = [
        ("Completa (P4): RGB + GAP + Context-Adapt. GR", "P4_Planos_GAP_GRContexto"),
        ("Abl. 1: Substituir GAP por MED",               "Abl_Planos_MED_GRContexto"),
        ("Abl. 2: Substituir GAP por Paeth",             "Abl_Planos_Paeth_GRContexto"),
        ("Abl. 3: Substituir GAP por Average",           "Abl_Planos_Average_GRContexto"),
        ("Abl. 4: Substituir GAP por SUB (1D)",          "Abl_Planos_SUB_GRContexto"),
        ("Abl. 5: Context-GR -> GR Blocos 32x32 (P3)",   "P3_Planos_GAP_GRBlocos"),
        ("Abl. 6: Context-GR -> GR Global (P1)",         "P1_Planos_GAP_GRGlobal"),
        ("Abl. 7: Remover Preditor (-GAP -> NONE)",      "Abl_Planos_SemPred_GRContexto"),
    ]

    med_p4 = np.median(p4_vals)
    p_abl_raw = []
    for _, chave in ablacoes[1:]:
        _, pv = wilcoxon_seguro(p4_vals, np.array(resultados_bpc[chave]))
        p_abl_raw.append(pv)
    p_abl_adj = holm_bonferroni(p_abl_raw)

    print("\n" + "=" * 124)
    print("TABELA II — ESTUDO DE ABLAÇÃO DA PIPELINE P4 (Inclui Overhead Real de Cabeçalhos e Blocos)")
    print("=" * 124)
    print(f"{'CONFIGURAÇÃO / ABLAÇÃO':<48} | {'MEDIANA':>8} | {'IIQ':>6} | {'IMPACTO (Delta)':>15} | {'p_adj (Wilcoxon)':>16}")
    print("-" * 124)
    q1_0, med_0, q3_0 = np.percentile(p4_vals, [25, 50, 75])
    print(f"{ablacoes[0][0]:<48} | {med_0:>8.3f} | {q3_0-q1_0:>6.3f} | {'0.000 (Base)':>15} | {'—':>16}")

    for (rotulo, chave), pa in zip(ablacoes[1:], p_abl_adj):
        arr = np.array(resultados_bpc[chave])
        q1, med, q3 = np.percentile(arr, [25, 50, 75])
        delta = med - med_p4
        print(f"{rotulo:<48} | {med:>8.3f} | {q3-q1:>6.3f} | {delta:>+11.3f} bpc | {pa:>16.4e}")
    print("=" * 124 + "\n")

    # --------------------------------------------------------------------------
    # GERAÇÃO DOS 2 GRÁFICOS PUBLICATION-READY PARA O RELATÓRIO IEEE
    # --------------------------------------------------------------------------
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 10})

    # Gráfico 1: 4 Pipelines vs Codecs Industriais
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    itens_g1 = [
        (resultados_bpc["P1_Planos_GAP_GRGlobal"],     "P1: RGB+GAP\n+GR Global",   "#718096"),
        (resultados_bpc["P2_Planos_Average_GRBlocos"], "P2: RGB+Avg\n+GR Blocos",   "#d69e2e"),
        (resultados_bpc["P3_Planos_GAP_GRBlocos"],     "P3: RGB+GAP\n+GR Blocos",   "#3182ce"),
        (resultados_bpc["P4_Planos_GAP_GRContexto"],   "P4: RGB+GAP\n+Context-GR",  "#6b46c1"),
    ]
    if "PNG" in codecs_std:
        itens_g1.append((codecs_std["PNG"], "PNG\n(DEFLATE)", "#319795"))
    if "JPEG2000" in codecs_std:
        itens_g1.append((codecs_std["JPEG2000"], "JPEG 2000\nLossless", "#2c7a7b"))
    if "WebP" in codecs_std:
        itens_g1.append((codecs_std["WebP"], "WebP\nLossless", "#234e52"))

    bp = ax.boxplot(
        [x[0] for x in itens_g1],
        widths=0.46,
        patch_artist=True,
        showmeans=True,
        meanprops=dict(marker="D", markeredgecolor="black", markerfacecolor="white", markersize=5),
        medianprops=dict(color="black", linewidth=1.8),
        flierprops=dict(marker="o", markersize=5, markerfacecolor="#e53e3e", markeredgecolor="black"),
    )
    for patch, (_, _, cor) in zip(bp["boxes"], itens_g1):
        patch.set_facecolor(cor)
        patch.set_alpha(0.88)

    ax.axvline(4.5, color="#2d3748", linestyle="--", linewidth=1.2)
    ax.set_xticks(range(1, len(itens_g1) + 1))
    ax.set_xticklabels([x[1] for x in itens_g1], fontsize=8.3)
    ax.set_ylabel("Taxa Efetiva Real (bits/canal)")
    ax.set_title(f"Comparação das 4 Pipelines (Planos RGB) vs. Codecs Padrão — Aerials ({nome_conj})", fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.75)
    fig.tight_layout()
    fig1_nome = f"fase2_fig1_pipelines_vs_codecs{sufixo_fig}.png"
    fig.savefig(fig1_nome, dpi=300)
    plt.close(fig)

    # Gráfico 2: Estudo de Ablação da Pipeline P4 (sem 'Sem Preditor' para manter escala legível)
    fig2, ax2 = plt.subplots(figsize=(8.2, 4.6))
    itens_g2 = [
        (resultados_bpc["P4_Planos_GAP_GRContexto"],      "P4 Completa\n(GAP+Ctx-GR)",  "#6b46c1"),
        (resultados_bpc["Abl_Planos_MED_GRContexto"],     "Pred: MED\n(em vez GAP)",    "#dd6b20"),
        (resultados_bpc["Abl_Planos_Paeth_GRContexto"],   "Pred: Paeth\n(em vez GAP)",  "#e53e3e"),
        (resultados_bpc["Abl_Planos_Average_GRContexto"], "Pred: Average\n(em vez GAP)", "#d69e2e"),
        (resultados_bpc["Abl_Planos_SUB_GRContexto"],     "Pred: SUB 1D\n(em vez GAP)", "#ed8936"),
        (resultados_bpc["P3_Planos_GAP_GRBlocos"],        "GR Blocos\n(32×32 - P3)",    "#3182ce"),
        (resultados_bpc["P1_Planos_GAP_GRGlobal"],        "GR Global\n(P1)",            "#718096"),
    ]
    bp2 = ax2.boxplot(
        [x[0] for x in itens_g2],
        widths=0.46,
        patch_artist=True,
        showmeans=True,
        meanprops=dict(marker="D", markeredgecolor="black", markerfacecolor="white", markersize=5),
        medianprops=dict(color="black", linewidth=1.8),
        flierprops=dict(marker="o", markersize=5, markerfacecolor="#e53e3e", markeredgecolor="black"),
    )
    for patch, (_, _, cor) in zip(bp2["boxes"], itens_g2):
        patch.set_facecolor(cor)
        patch.set_alpha(0.88)

    ax2.axhline(med_p4, color="#6b46c1", linestyle=":", linewidth=1.3, label=f"Mediana P4 ({med_p4:.3f} bpc)")
    ax2.set_xticks(range(1, len(itens_g2) + 1))
    ax2.set_xticklabels([x[1] for x in itens_g2], fontsize=8.1)
    ax2.set_ylabel("Taxa Efetiva Real (bits/canal)")
    ax2.set_title(
        f"Estudo de Ablação da Pipeline P4 (Planos RGB, com Overhead Real) — Aerials ({nome_conj})",
        fontweight="bold",
        pad=22,
    )
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), frameon=False)
    ax2.grid(axis="y", linestyle=":", alpha=0.75)
    fig2.tight_layout()
    fig2_nome = f"fase2_fig2_estudo_ablacao{sufixo_fig}.png"
    fig2.savefig(fig2_nome, dpi=300)
    plt.close(fig2)
    print(f"[INFO] Gráficos guardados: '{fig1_nome}' e '{fig2_nome}'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Avaliação Experimental da Fase 2.")
    parser.add_argument(
        "--conjunto",
        default=CONJUNTO_AVALIACAO,
        choices=["dev", "test"],
        help="Subconjunto de imagens em divisao_dataset.json a avaliar ('dev' ou 'test').",
    )
    args = parser.parse_args()

    lista_ficheiros = carregar_lista_ficheiros(FICHEIRO_DIVISAO, args.conjunto)
    res_bpc, t_enc, t_dec, std_codecs, std_te, std_td = executar_avaliacao_completa(
        PASTA_IMAGENS, lista_ficheiros, args.conjunto
    )
    relatorio_estatistico_e_graficos(res_bpc, t_enc, t_dec, std_codecs, std_te, std_td, args.conjunto)
