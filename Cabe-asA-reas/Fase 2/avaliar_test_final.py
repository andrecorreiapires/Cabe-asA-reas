#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
avaliar_test_final.py — Avaliação Final no Conjunto de Teste (TIC3 + AUTO)

Importa o núcleo diretamente de `codec_core.py` (fonte única de verdade, sem
duplicação de código) para avaliar no conjunto `test` (ou `dev`/`todos`):

  1. Pipeline fixa congelada (dev #1):     RCT + AVERAGE + GR_BLOCOS (32×32)
  2. Baseline P4 original (0.75·μ):        RGB + GAP + GR_CONTEXTO
  3. Baseline P4 corrigida (0.50·μ):       RGB + GAP + GR_CONTEXTO_OPT
  4. Ablações em torno da fixa (1 peça trocada de cada vez):
       - Cor (RCT -> RGB):                 RGB + AVERAGE + GR_BLOCOS
       - Cor (RCT -> SG):                  SG  + AVERAGE + GR_BLOCOS
       - Preditor (AVERAGE -> GAP):        RCT + GAP     + GR_BLOCOS
       - Codificador (BLOCOS -> GLOBAL):   RCT + AVERAGE + GR_GLOBAL
       - Codificador (BLOCOS -> CTX 0.75): RCT + AVERAGE + GR_CONTEXTO
       - Codificador (BLOCOS -> CTX 0.50): RCT + AVERAGE + GR_CONTEXTO_OPT
  5. Seleção automática por imagem (`AUTO_TIC3`, sem data leakage):
       - Escolhe por imagem o menor `bytes_reais` entre as candidatas avaliadas
         (no modo `completo`, as 9 pipelines da suite; 7 únicas se C = 1).
       - `tempo_enc_s` soma apenas as candidatas únicas avaliadas (limite
         superior conservador face à versão com cache de `codificar_tic3_auto`).
       - `tempo_dec_s` mantém-se 1× (descodifica apenas a pipeline vencedora).
       - Opcional: `--incluir-auto-todos` corre também `codificar_tic3_auto`
         sobre a grelha completa 3×5×4 = 60 combinações (20 únicas se C = 1).
  6. Codecs padrão lossless: PNG (optimize=True), JPEG 2000 (irreversible=False),
     WebP (lossless=True, quality=100).
  7. Validação bit-a-bit (MSE = 0) e testes estatísticos (Friedman apenas sobre
     as pipelines fixas + Wilcoxon Holm-Bonferroni vs. fixa e vs. AUTO).

Exemplos de uso:
  python avaliar_test_final.py                           # completo + AUTO_TIC3 no `test`
  python avaliar_test_final.py --workers 4               # paralelo (~3–4× mais rápido)
  python avaliar_test_final.py --incluir-auto-todos      # inclui também AUTO sobre 60 combos
  python avaliar_test_final.py --modo rapido             # 6 combos + AUTO_RAPIDO + codecs std
  python avaliar_test_final.py --sem-auto                # apenas pipelines fixas + codecs std
  python avaliar_test_final.py --limite 1                # teste rápido de caminhos (1 imagem)

Dependências: numpy, pillow, scipy, matplotlib e `codec_core.py` na mesma pasta.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from codec_core import (
    TAMANHO_BLOCO,
    TIC3_HEADER_SIZE,
    codificar_tic3,
    codificar_tic3_auto,
    descodificar_tic3,
)

try:
    from scipy.stats import friedmanchisquare, wilcoxon
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


# ==============================================================================
# Configuração por omissão
# ==============================================================================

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
PASTA_SAIDA = BASE_DIR / "resultados_test_final"
EXTENSOES_SUPORTADAS = (".tiff", ".tif", ".png", ".bmp")

# Definição dos modos de avaliação: (chave, rótulo curto, transformada, preditor, codificador, grupo)
SUITE_COMPLETA: Tuple[Tuple[str, str, str, str, str, str], ...] = (
    ("VENC_RCT_AVG_BLK",   "RCT+Avg\n+GR_BLOCOS*",    "RCT", "AVERAGE", "GR_BLOCOS",       "vencedora"),
    ("ABL_RGB_AVG_BLK",    "RGB+Avg\n+GR_BLOCOS",     "RGB", "AVERAGE", "GR_BLOCOS",       "abl_cor"),
    ("ABL_SG_AVG_BLK",     "SG+Avg\n+GR_BLOCOS",      "SG",  "AVERAGE", "GR_BLOCOS",       "abl_cor"),
    ("ABL_RCT_GAP_BLK",    "RCT+GAP\n+GR_BLOCOS",     "RCT", "GAP",     "GR_BLOCOS",       "abl_pred"),
    ("ABL_RCT_AVG_GLB",    "RCT+Avg\n+GR_GLOBAL",     "RCT", "AVERAGE", "GR_GLOBAL",       "abl_cod"),
    ("ABL_RCT_AVG_CTX",    "RCT+Avg\n+CTX(0.75)",     "RCT", "AVERAGE", "GR_CONTEXTO",     "abl_cod"),
    ("ABL_RCT_AVG_CTXOPT", "RCT+Avg\n+CTX(0.50)",     "RCT", "AVERAGE", "GR_CONTEXTO_OPT", "abl_cod"),
    ("P4_ORIG",            "P4 orig\n(RGB+GAP+0.75)", "RGB", "GAP",     "GR_CONTEXTO",     "baseline"),
    ("P4_OPT",             "P4*\n(RGB+GAP+0.50)",     "RGB", "GAP",     "GR_CONTEXTO_OPT", "baseline"),
)

SUITE_RAPIDA: Tuple[Tuple[str, str, str, str, str, str], ...] = (
    ("VENC_RCT_AVG_BLK",   "RCT+Avg\n+GR_BLOCOS*",    "RCT", "AVERAGE", "GR_BLOCOS",       "vencedora"),
    ("ABL_RGB_AVG_BLK",    "RGB+Avg\n+GR_BLOCOS",     "RGB", "AVERAGE", "GR_BLOCOS",       "abl_cor"),
    ("ABL_RCT_GAP_BLK",    "RCT+GAP\n+GR_BLOCOS",     "RCT", "GAP",     "GR_BLOCOS",       "abl_pred"),
    ("ABL_RCT_AVG_GLB",    "RCT+Avg\n+GR_GLOBAL",     "RCT", "AVERAGE", "GR_GLOBAL",       "abl_cod"),
    ("P4_ORIG",            "P4 orig\n(RGB+GAP+0.75)", "RGB", "GAP",     "GR_CONTEXTO",     "baseline"),
    ("P4_OPT",             "P4*\n(RGB+GAP+0.50)",     "RGB", "GAP",     "GR_CONTEXTO_OPT", "baseline"),
)

SUITE_MINIMA: Tuple[Tuple[str, str, str, str, str, str], ...] = (
    ("VENC_RCT_AVG_BLK",   "RCT+Avg\n+GR_BLOCOS*",    "RCT", "AVERAGE", "GR_BLOCOS",       "vencedora"),
    ("P4_ORIG",            "P4 orig\n(RGB+GAP+0.75)", "RGB", "GAP",     "GR_CONTEXTO",     "baseline"),
    ("P4_OPT",             "P4*\n(RGB+GAP+0.50)",     "RGB", "GAP",     "GR_CONTEXTO_OPT", "baseline"),
)

SUITES = {
    "completo": SUITE_COMPLETA,
    "rapido": SUITE_RAPIDA,
    "minimo": SUITE_MINIMA,
}

VENC_KEY = "VENC_RCT_AVG_BLK"
P4_ORIG_KEY = "P4_ORIG"
P4_OPT_KEY = "P4_OPT"
AUTO_SUITE_KEY = "AUTO_TIC3"
AUTO_TODOS_KEY = "AUTO_EXAUSTIVO"

CODEC_LABELS = {
    "STD_PNG":      "PNG\n(DEFLATE)",
    "STD_JPEG2000": "JPEG 2000\nLossless",
    "STD_WEBP":     "WebP\nLossless",
}


def auto_key_for_mode(modo: str) -> str:
    return AUTO_SUITE_KEY if modo == "completo" else f"AUTO_{modo.upper()}"


# ==============================================================================
# Leitura de imagens e avaliação de uma imagem (compatível com ProcessPoolExecutor)
# ==============================================================================

def carregar_lista_imagens(
    pasta_imagens: Path,
    ficheiro_divisao: Optional[Path],
    conjunto: str,
) -> List[Path]:
    if not pasta_imagens.exists():
        raise FileNotFoundError(
            f"Pasta de imagens não encontrada: {pasta_imagens}\n"
            f"Usa --pasta <caminho> para indicar a pasta correta."
        )

    if ficheiro_divisao is not None and ficheiro_divisao.exists() and conjunto != "pasta":
        with ficheiro_divisao.open("r", encoding="utf-8") as f:
            divisao = json.load(f)
        if conjunto == "todos":
            nomes = list(divisao.get("dev", [])) + list(divisao.get("test", []))
        else:
            if conjunto not in divisao:
                raise KeyError(
                    f"Chave '{conjunto}' inexistente em {ficheiro_divisao}. "
                    f"Chaves disponíveis: {list(divisao.keys())}"
                )
            nomes = list(divisao[conjunto])

        caminhos: List[Path] = []
        em_falta: List[str] = []
        for nome in nomes:
            p = pasta_imagens / nome
            if p.exists():
                caminhos.append(p)
            else:
                em_falta.append(nome)
        if em_falta:
            print(
                f"[AVISO] {len(em_falta)} ficheiro(s) de '{conjunto}' não encontrados "
                f"em {pasta_imagens}: {em_falta[:5]}",
                file=sys.stderr,
            )
        if not caminhos:
            raise FileNotFoundError(f"Nenhuma imagem válida encontrada para '{conjunto}'.")
        return caminhos

    if ficheiro_divisao is not None and not ficheiro_divisao.exists() and conjunto != "pasta":
        print(
            f"[AVISO] {ficheiro_divisao} não encontrado. A usar todas as imagens em {pasta_imagens}.",
            file=sys.stderr,
        )
    caminhos = sorted(
        p for p in pasta_imagens.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSOES_SUPORTADAS
    )
    if not caminhos:
        raise FileNotFoundError(
            f"Nenhuma imagem ({', '.join(EXTENSOES_SUPORTADAS)}) encontrada em {pasta_imagens}."
        )
    return caminhos


def ler_imagem_uint8(caminho: Path) -> Tuple[np.ndarray, Image.Image]:
    with Image.open(caminho) as im:
        if im.mode == "L":
            im_norm = im.copy()
            arr = np.array(im_norm, dtype=np.uint8)[:, :, None]
        elif im.mode == "RGB":
            im_norm = im.copy()
            arr = np.array(im_norm, dtype=np.uint8)
        else:
            if im.mode in ("RGBA", "CMYK", "P", "LA"):
                print(
                    f"[AVISO] '{caminho.name}' tem modo '{im.mode}'; convertido para 'RGB' (8-bit).",
                    file=sys.stderr,
                )
            im_norm = im.convert("RGB")
            arr = np.array(im_norm, dtype=np.uint8)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    if arr.shape[0] > 65535 or arr.shape[1] > 65535:
        raise ValueError(f"Dimensão excede limite uint16 do cabeçalho TIC3: {arr.shape}")
    return np.ascontiguousarray(arr), im_norm


def _medir_codec_pil(
    img_pil: Image.Image,
    img_orig: np.ndarray,
    formato: str,
    **save_kwargs,
) -> Tuple[Optional[int], Optional[float], Optional[bool], Optional[float], Optional[float]]:
    """Mede um codec lossless via Pillow. Devolve (bytes, bpc, lossless_ok, t_enc, t_dec)."""
    try:
        buf = io.BytesIO()
        t0 = time.perf_counter()
        img_pil.save(buf, format=formato, **save_kwargs)
        t_enc = time.perf_counter() - t0
        raw = buf.getvalue()

        t1 = time.perf_counter()
        with Image.open(io.BytesIO(raw)) as dec:
            dec_arr = np.asarray(dec, dtype=np.uint8)
        t_dec = time.perf_counter() - t1

        if dec_arr.ndim == 2:
            dec_arr = dec_arr[:, :, None]
        # WebP lossless (VP8L) não tem modo L nativo e descodifica cinzentos como RGB (R == G == B)
        if img_orig.shape[2] == 1 and dec_arr.ndim == 3 and dec_arr.shape[2] == 3:
            cinzento_exato = (
                np.array_equal(dec_arr[:, :, 0], dec_arr[:, :, 1])
                and np.array_equal(dec_arr[:, :, 1], dec_arr[:, :, 2])
            )
            dec_cmp = dec_arr[:, :, :1] if cinzento_exato else dec_arr
        else:
            dec_cmp = dec_arr

        lossless_ok = bool(np.array_equal(img_orig, dec_cmp))
        bpc = (len(raw) * 8.0) / img_orig.size
        return len(raw), bpc, lossless_ok, t_enc, t_dec
    except Exception:
        return None, None, None, None, None


def avaliar_uma_imagem(
    caminho_str: str,
    suite: Tuple[Tuple[str, str, str, str, str, str], ...],
    incluir_codecs_std: bool = True,
    incluir_auto_suite: bool = True,
    incluir_auto_todos: bool = False,
    modo: str = "completo",
) -> Tuple[str, int, int, int, float, List[dict], int]:
    """Avalia uma imagem completa na suite fixa + AUTO (opcional) + codecs padrão."""
    caminho = Path(caminho_str)
    t_img0 = time.perf_counter()
    img, img_pil = ler_imagem_uint8(caminho)
    h, w, c = img.shape
    bytes_originais = h * w * c

    registos: List[dict] = []
    falhas = 0
    unico_tempo: Dict[Tuple[str, str, str], float] = {}
    candidatos_auto: List[Tuple[int, int, dict]] = []

    for ordem, (chave, _, tr_cfg, pr, cod, grupo) in enumerate(suite):
        tr = "RGB" if c == 1 else tr_cfg
        combo_str = f"{tr}+{pr}+{cod}"
        t0 = time.perf_counter()
        bytes_tic3, bytes_aux, pad_bits = codificar_tic3(img, tr, pr, cod, tam_bloco=TAMANHO_BLOCO)
        t_enc = time.perf_counter() - t0

        t1 = time.perf_counter()
        img_rec = descodificar_tic3(bytes_tic3)
        t_dec = time.perf_counter() - t1

        diff = img.astype(np.int32) - img_rec.astype(np.int32)
        mse = float(np.mean(diff * diff))
        lossless_ok = bool(np.array_equal(img, img_rec))
        if not lossless_ok:
            falhas += 1

        bytes_reais = len(bytes_tic3)
        bpc = (bytes_reais * 8.0) / bytes_originais
        racio = bytes_originais / bytes_reais if bytes_reais > 0 else 0.0
        reg = {
            "imagem": caminho.name,
            "largura": w,
            "altura": h,
            "canais": c,
            "chave": chave,
            "grupo": grupo,
            "pipeline_combo": combo_str,
            "pipeline_escolhida": combo_str,
            "n_candidatas": 1,
            "transformada": tr,
            "preditor": pr,
            "codificador": cod,
            "bytes_originais": bytes_originais,
            "bytes_cabecalho": TIC3_HEADER_SIZE,
            "bytes_auxiliares": bytes_aux,
            "bits_padding": pad_bits,
            "bytes_reais": bytes_reais,
            "bpc": round(bpc, 6),
            "racio_compressao": round(racio, 4),
            "mse": mse,
            "lossless_ok": lossless_ok,
            "tempo_enc_s": round(t_enc, 4),
            "tempo_dec_s": round(t_dec, 4),
        }
        registos.append(reg)

        combo_key = (tr, pr, cod)
        if combo_key not in unico_tempo:
            unico_tempo[combo_key] = t_enc
        candidatos_auto.append((bytes_reais, ordem, reg))

    if incluir_auto_suite and candidatos_auto:
        _, _, best = min(candidatos_auto, key=lambda x: (x[0], x[1]))
        if not best["lossless_ok"]:
            falhas += 1
        t_enc_auto = sum(unico_tempo.values())
        auto_key = auto_key_for_mode(modo)
        rotulo_auto = "AUTO (suite 9)" if modo == "completo" else f"AUTO (subset {len(suite)})"
        registos.append({
            "imagem": caminho.name,
            "largura": w,
            "altura": h,
            "canais": c,
            "chave": auto_key,
            "grupo": "auto",
            "pipeline_combo": rotulo_auto,
            "pipeline_escolhida": best["pipeline_combo"],
            "n_candidatas": len(unico_tempo),
            "transformada": best["transformada"],
            "preditor": best["preditor"],
            "codificador": best["codificador"],
            "bytes_originais": bytes_originais,
            "bytes_cabecalho": best["bytes_cabecalho"],
            "bytes_auxiliares": best["bytes_auxiliares"],
            "bits_padding": best["bits_padding"],
            "bytes_reais": best["bytes_reais"],
            "bpc": best["bpc"],
            "racio_compressao": best["racio_compressao"],
            "mse": best["mse"],
            "lossless_ok": best["lossless_ok"],
            "tempo_enc_s": round(t_enc_auto, 4),
            "tempo_dec_s": best["tempo_dec_s"],
        })

    if incluir_auto_todos:
        t0 = time.perf_counter()
        bytes_auto, bytes_aux, pad_bits, auto_info = codificar_tic3_auto(
            img, espaco="todos", tam_bloco=TAMANHO_BLOCO
        )
        t_enc_todos = time.perf_counter() - t0

        t1 = time.perf_counter()
        img_rec = descodificar_tic3(bytes_auto)
        t_dec_todos = time.perf_counter() - t1

        diff = img.astype(np.int32) - img_rec.astype(np.int32)
        mse = float(np.mean(diff * diff))
        lossless_ok = bool(np.array_equal(img, img_rec))
        if not lossless_ok:
            falhas += 1

        bytes_reais = len(bytes_auto)
        bpc = (bytes_reais * 8.0) / bytes_originais
        racio = bytes_originais / bytes_reais if bytes_reais > 0 else 0.0
        registos.append({
            "imagem": caminho.name,
            "largura": w,
            "altura": h,
            "canais": c,
            "chave": AUTO_TODOS_KEY,
            "grupo": "auto_todos",
            "pipeline_combo": "AUTO (todos 60)",
            "pipeline_escolhida": auto_info["combo"],
            "n_candidatas": auto_info["n_candidatas"],
            "transformada": auto_info["transformada"],
            "preditor": auto_info["preditor"],
            "codificador": auto_info["codificador"],
            "bytes_originais": bytes_originais,
            "bytes_cabecalho": TIC3_HEADER_SIZE,
            "bytes_auxiliares": bytes_aux,
            "bits_padding": pad_bits,
            "bytes_reais": bytes_reais,
            "bpc": round(bpc, 6),
            "racio_compressao": round(racio, 4),
            "mse": mse,
            "lossless_ok": lossless_ok,
            "tempo_enc_s": round(t_enc_todos, 4),
            "tempo_dec_s": round(t_dec_todos, 4),
        })

    if incluir_codecs_std:
        std_specs = (
            ("STD_PNG",      "PNG",      "PNG",      {"optimize": True}),
            ("STD_JPEG2000", "JPEG2000", "JPEG2000", {"irreversible": False}),
            ("STD_WEBP",     "WebP",     "WEBP",     {"lossless": True, "quality": 100}),
        )
        for chave, nome_fmt, pil_fmt, kwargs in std_specs:
            n_bytes, bpc, ll_ok, t_enc, t_dec = _medir_codec_pil(img_pil, img, pil_fmt, **kwargs)
            if n_bytes is None or bpc is None:
                continue
            racio = bytes_originais / n_bytes if n_bytes > 0 else 0.0
            registos.append({
                "imagem": caminho.name,
                "largura": w,
                "altura": h,
                "canais": c,
                "chave": chave,
                "grupo": "codec_std",
                "pipeline_combo": f"STD_{nome_fmt}",
                "pipeline_escolhida": f"STD_{nome_fmt}",
                "n_candidatas": 1,
                "transformada": "-",
                "preditor": "-",
                "codificador": nome_fmt,
                "bytes_originais": bytes_originais,
                "bytes_cabecalho": 0,
                "bytes_auxiliares": 0,
                "bits_padding": 0,
                "bytes_reais": n_bytes,
                "bpc": round(bpc, 6),
                "racio_compressao": round(racio, 4),
                "mse": 0.0 if ll_ok else -1.0,
                "lossless_ok": bool(ll_ok),
                "tempo_enc_s": round(t_enc, 4),
                "tempo_dec_s": round(t_dec, 4),
            })

    t_img = time.perf_counter() - t_img0
    return caminho.name, w, h, c, t_img, registos, falhas


# ==============================================================================
# Estatística, tabelas e gráficos IEEE
# ==============================================================================

def _quantil(valores: Sequence[float], q: float) -> float:
    if not valores:
        return float("nan")
    s = sorted(valores)
    pos = (len(s) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    m = len(p_values)
    if m == 0:
        return []
    indices_ord = np.argsort(p_values)
    p_corr = [0.0] * m
    max_prev = 0.0
    for rank, idx in enumerate(indices_ord):
        val = min(1.0, float(p_values[idx]) * (m - rank))
        max_prev = max(max_prev, val)
        p_corr[idx] = max_prev
    return p_corr


def _wilcoxon_seguro(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float]:
    if not HAS_SCIPY or len(a) != len(b) or len(a) < 2:
        return float("nan"), float("nan")
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    if np.allclose(arr_a - arr_b, 0.0):
        return 0.0, 1.0
    stat, pval = wilcoxon(arr_a, arr_b)
    return float(stat), float(pval)


def _calcular_wilcoxon_vs_ref(
    ref_key: str,
    chaves_presentes: Sequence[str],
    por_chave_bpc: Dict[str, Dict[str, float]],
    caminhos: Sequence[Path],
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
    w_stats: Dict[str, float] = {}
    p_raw_map: Dict[str, float] = {}
    p_adj_map: Dict[str, float] = {}
    if ref_key not in por_chave_bpc or not HAS_SCIPY:
        return w_stats, p_raw_map, p_adj_map

    ref_map = por_chave_bpc[ref_key]
    p_raw_list: List[float] = []
    valid_keys: List[str] = []
    for k in chaves_presentes:
        if k == ref_key:
            continue
        comuns = [p.name for p in caminhos if p.name in ref_map and p.name in por_chave_bpc[k]]
        if len(comuns) >= 2:
            a = [ref_map[n] for n in comuns]
            b = [por_chave_bpc[k][n] for n in comuns]
            st_w, pv_w = _wilcoxon_seguro(a, b)
            w_stats[k] = st_w
            p_raw_map[k] = pv_w
            if not math.isnan(pv_w):
                p_raw_list.append(pv_w)
                valid_keys.append(k)
    if p_raw_list:
        for k, pa in zip(valid_keys, holm_bonferroni(p_raw_list)):
            p_adj_map[k] = pa
    return w_stats, p_raw_map, p_adj_map


def escrever_csv(caminho: Path, fieldnames: Sequence[str], linhas: Sequence[dict]) -> None:
    with caminho.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(linhas)


def imprimir_tabela(titulo: str, cabecalhos: Sequence[str], linhas: Sequence[Sequence[str]]) -> None:
    print(f"\n{titulo}")
    print("=" * len(titulo))
    larguras = [len(h) for h in cabecalhos]
    for linha in linhas:
        for i, cel in enumerate(linha):
            if len(cel) > larguras[i]:
                larguras[i] = len(cel)
    fmt = " | ".join(f"{{:<{w}}}" for w in larguras)
    sep = "-+-".join("-" * w for w in larguras)
    print(fmt.format(*cabecalhos))
    print(sep)
    for linha in linhas:
        print(fmt.format(*linha))


def _imprimir_distribuicao_auto(por_chave_regs: Dict[str, List[dict]], chave: str) -> None:
    if chave not in por_chave_regs:
        return
    grp = por_chave_regs[chave]
    contagem: Dict[str, List[str]] = {}
    for g in grp:
        contagem.setdefault(g["pipeline_escolhida"], []).append(g["imagem"])
    ordenadas = sorted(contagem.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    print(f"\n[DISTRIBUIÇÃO DE ESCOLHAS — {chave} ({len(grp)} imagens)]")
    for combo, imgs in ordenadas:
        print(f"  - {combo:<28}: {len(imgs):>2}/{len(grp)} ({', '.join(imgs)})")


def _imprimir_poupanca(
    por_chave_regs: Dict[str, List[dict]],
    chave_a: str,
    rot_a: str,
    chave_b: str,
    rot_b: str,
) -> None:
    if chave_a not in por_chave_regs or chave_b not in por_chave_regs:
        return
    mapa_a = {g["imagem"]: g for g in por_chave_regs[chave_a]}
    mapa_b = {g["imagem"]: g for g in por_chave_regs[chave_b]}
    comuns = [im for im in mapa_a if im in mapa_b]
    if not comuns:
        return
    tot_orig = sum(mapa_a[im]["bytes_originais"] for im in comuns)
    tot_a = sum(mapa_a[im]["bytes_reais"] for im in comuns)
    tot_b = sum(mapa_b[im]["bytes_reais"] for im in comuns)
    poup_pct = (1.0 - tot_a / tot_b) * 100.0 if tot_b > 0 else 0.0
    print(
        f"[POUPANÇA {rot_a} VS {rot_b}] "
        f"{rot_a}: {tot_a:,} B ({tot_orig / tot_a:.3f}×) | "
        f"{rot_b}: {tot_b:,} B ({tot_orig / tot_b:.3f}×) | "
        f"Dif.: {tot_b - tot_a:+,} B ({poup_pct:+.2f}%)"
    )


def gerar_graficos_ieee(
    por_chave: Dict[str, Dict[str, float]],
    suite: Tuple[Tuple[str, str, str, str, str, str], ...],
    pasta_saida: Path,
    conjunto: str,
    auto_key: str,
) -> List[Path]:
    if not HAS_MATPLOTLIB:
        print("[AVISO] matplotlib não instalado; gráficos ignorados.", file=sys.stderr)
        return []

    plt.rcParams.update({"font.size": 9.3, "axes.titlesize": 10.5, "axes.labelsize": 10})
    nome_conj = conjunto.upper()
    guardados: List[Path] = []

    cor_grupo = {
        "auto_todos": "#1a365d",
        "auto":       "#2f855a",
        "vencedora":  "#2b6cb0",
        "baseline":   "#6b46c1",
        "abl_cor":    "#dd6b20",
        "abl_pred":   "#d69e2e",
        "abl_cod":    "#718096",
    }
    cor_std = {
        "STD_PNG":      "#319795",
        "STD_JPEG2000": "#2c7a7b",
        "STD_WEBP":     "#234e52",
    }

    # --- Figura 1: AUTO vs Fixa Global vs Baselines P4 vs Codecs Padrão ---
    rotulos_f1 = {
        AUTO_TODOS_KEY: "AUTO\n(60 combos\nexaustivo)",
        auto_key:       "AUTO\n(suite 9)" if auto_key == AUTO_SUITE_KEY else "AUTO\n(subset)",
        VENC_KEY:       "Fixa (dev #1)\nRCT+Avg\n+GR_BLOCOS",
        P4_ORIG_KEY:    "P4 (orig)\nRGB+GAP\n+CTX(0.75)",
        P4_OPT_KEY:     "P4* (0.50)\nRGB+GAP\n+CTX(0.50)",
    }
    cores_f1 = {
        AUTO_TODOS_KEY: cor_grupo["auto_todos"],
        auto_key:       cor_grupo["auto"],
        VENC_KEY:       cor_grupo["vencedora"],
        P4_ORIG_KEY:    cor_grupo["baseline"],
        P4_OPT_KEY:     "#805ad5",
    }
    itens_f1 = []
    for k in (AUTO_TODOS_KEY, auto_key, VENC_KEY, P4_ORIG_KEY, P4_OPT_KEY):
        if k in por_chave and por_chave[k]:
            itens_f1.append((list(por_chave[k].values()), rotulos_f1[k], cores_f1[k]))
    n_nossas = len(itens_f1)
    for k in ("STD_PNG", "STD_JPEG2000", "STD_WEBP"):
        if k in por_chave and por_chave[k]:
            itens_f1.append((list(por_chave[k].values()), CODEC_LABELS[k], cor_std[k]))

    if itens_f1:
        fig1, ax1 = plt.subplots(figsize=(max(8.2, 1.32 * len(itens_f1)), 4.7))
        bp1 = ax1.boxplot(
            [x[0] for x in itens_f1],
            widths=0.48,
            patch_artist=True,
            showmeans=True,
            meanprops=dict(marker="D", markeredgecolor="black", markerfacecolor="white", markersize=5),
            medianprops=dict(color="black", linewidth=1.8),
            flierprops=dict(marker="o", markersize=4.5, markerfacecolor="#e53e3e", markeredgecolor="black"),
        )
        for patch, (_, _, cor) in zip(bp1["boxes"], itens_f1):
            patch.set_facecolor(cor)
            patch.set_alpha(0.88)
        if 0 < n_nossas < len(itens_f1):
            ax1.axvline(n_nossas + 0.5, color="#2d3748", linestyle="--", linewidth=1.2)
        ax1.set_xticks(range(1, len(itens_f1) + 1))
        ax1.set_xticklabels([x[1] for x in itens_f1], fontsize=8.1)
        ax1.set_ylabel("Taxa Efetiva Real (bits/canal)")
        ax1.set_title(
            f"Seleção AUTO vs. Pipeline Fixa, Baseline P4 e Codecs Padrão — TIC3 ({nome_conj})",
            fontweight="bold",
        )
        ax1.grid(axis="y", linestyle=":", alpha=0.75)
        fig1.tight_layout()
        p1 = pasta_saida / f"fig_test_vencedora_vs_codecs_{conjunto}.png"
        fig1.savefig(p1, dpi=300)
        plt.close(fig1)
        guardados.append(p1)

    # --- Figura 2: Estudo de Ablação da Pipeline Fixa (+ linha de referência AUTO) ---
    itens_f2 = []
    for chave, rot, _, _, _, grupo in suite:
        if grupo == "baseline":
            continue
        if chave in por_chave and por_chave[chave]:
            itens_f2.append((list(por_chave[chave].values()), rot.replace("*", ""), cor_grupo[grupo]))

    if len(itens_f2) >= 2 and VENC_KEY in por_chave and por_chave[VENC_KEY]:
        med_venc = statistics.median(por_chave[VENC_KEY].values())
        fig2, ax2 = plt.subplots(figsize=(max(7.8, 1.25 * len(itens_f2)), 4.6))
        bp2 = ax2.boxplot(
            [x[0] for x in itens_f2],
            widths=0.48,
            patch_artist=True,
            showmeans=True,
            meanprops=dict(marker="D", markeredgecolor="black", markerfacecolor="white", markersize=5),
            medianprops=dict(color="black", linewidth=1.8),
            flierprops=dict(marker="o", markersize=4.5, markerfacecolor="#e53e3e", markeredgecolor="black"),
        )
        for patch, (_, _, cor) in zip(bp2["boxes"], itens_f2):
            patch.set_facecolor(cor)
            patch.set_alpha(0.88)
        ax2.axhline(
            med_venc,
            color="#2b6cb0",
            linestyle=":",
            linewidth=1.4,
            label=f"Mediana fixa ({med_venc:.3f} bpc)",
        )
        if auto_key in por_chave and por_chave[auto_key]:
            med_auto = statistics.median(por_chave[auto_key].values())
            ax2.axhline(
                med_auto,
                color="#2f855a",
                linestyle="--",
                linewidth=1.4,
                label=f"Mediana {auto_key} ({med_auto:.3f} bpc)",
            )
        ax2.set_xticks(range(1, len(itens_f2) + 1))
        ax2.set_xticklabels([x[1] for x in itens_f2], fontsize=8.1)
        ax2.set_ylabel("Taxa Efetiva Real (bits/canal)")
        ax2.set_title(
            f"Estudo de Ablação (RCT+AVERAGE+GR_BLOCOS) vs. AUTO — TIC3 ({nome_conj})",
            fontweight="bold",
        )
        ax2.legend(loc="upper left")
        ax2.grid(axis="y", linestyle=":", alpha=0.75)
        fig2.tight_layout()
        p2 = pasta_saida / f"fig_test_estudo_ablacao_{conjunto}.png"
        fig2.savefig(p2, dpi=300)
        plt.close(fig2)
        guardados.append(p2)

    return guardados


# ==============================================================================
# Execução principal
# ==============================================================================

def executar_avaliacao(
    caminhos: Sequence[Path],
    pasta_saida: Path,
    conjunto: str,
    modo: str,
    workers: int,
    incluir_codecs_std: bool,
    incluir_auto_suite: bool,
    incluir_auto_todos: bool,
    gerar_graficos: bool,
) -> int:
    suite = SUITES[modo]
    auto_key = auto_key_for_mode(modo)
    pasta_saida.mkdir(parents=True, exist_ok=True)
    csv_parcial = pasta_saida / f"avaliacao_final_parcial_{conjunto}_{modo}.csv"
    if csv_parcial.exists():
        csv_parcial.unlink()

    extras_txt = []
    if incluir_auto_suite:
        extras_txt.append(auto_key)
    if incluir_auto_todos:
        extras_txt.append(f"{AUTO_TODOS_KEY} (60 combos)")
    if incluir_codecs_std:
        extras_txt.append("PNG/JPEG2000/WebP")
    extra_str = (" + " + " + ".join(extras_txt)) if extras_txt else ""

    print(
        f"A iniciar avaliação final TIC3 ({conjunto}, modo={modo}): "
        f"{len(caminhos)} imagem(ns) × {len(suite)} pipelines fixas{extra_str} "
        f"| workers={workers}"
    )
    if incluir_auto_todos:
        print(
            "[NOTA] --incluir-auto-todos avalia 60 combinações (20 se C=1) por imagem "
            "e aumenta significativamente o tempo total."
        )
    if workers > 1:
        print(
            "[NOTA] Com --workers > 1 os tempos por imagem incluem contenção de CPU; "
            "para tempos de referência limpos usa --workers 1."
        )
    t_inicio = time.perf_counter()

    ordem_img = {p.name: i for i, p in enumerate(caminhos)}
    todos_registos: List[dict] = []
    falhas_totais = 0
    concluidas = 0
    parcial_header_escrito = False
    parcial_fields: Optional[List[str]] = None

    def processar_resultado(res_tuple):
        nonlocal falhas_totais, concluidas, parcial_header_escrito, parcial_fields
        nome, w, h, c, t_img, regs, falhas = res_tuple
        concluidas += 1
        falhas_totais += falhas
        todos_registos.extend(regs)

        if regs:
            if not parcial_header_escrito:
                parcial_fields = list(regs[0].keys())
                with csv_parcial.open("w", encoding="utf-8", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=parcial_fields)
                    writer.writeheader()
                    writer.writerows(regs)
                parcial_header_escrito = True
            else:
                with csv_parcial.open("a", encoding="utf-8", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=parcial_fields)
                    writer.writerows(regs)

        bpc_map = {r["chave"]: r["bpc"] for r in regs}
        esc_map = {r["chave"]: r["pipeline_escolhida"] for r in regs}
        a_txt = f"{bpc_map[auto_key]:.4f} [{esc_map[auto_key]}]" if auto_key in bpc_map else "N/D"
        v_txt = f"{bpc_map[VENC_KEY]:.4f}" if VENC_KEY in bpc_map else "N/D"
        std_txts = []
        for sk, sn in (("STD_PNG", "PNG"), ("STD_JPEG2000", "JP2"), ("STD_WEBP", "WebP")):
            if sk in bpc_map:
                std_txts.append(f"{sn}:{bpc_map[sk]:.3f}")
        std_str = (" | " + " ".join(std_txts)) if std_txts else ""
        status = "OK" if falhas == 0 else f"FALHA({falhas})"
        print(
            f"  [{concluidas:>2}/{len(caminhos)}] {nome} ({w}×{h}×{c}) | "
            f"Fixa:{v_txt} | AUTO:{a_txt}{std_str} | {t_img:.1f}s [{status}]",
            flush=True,
        )

    if workers <= 1 or len(caminhos) <= 1:
        for p in caminhos:
            processar_resultado(
                avaliar_uma_imagem(
                    str(p),
                    suite,
                    incluir_codecs_std,
                    incluir_auto_suite,
                    incluir_auto_todos,
                    modo,
                )
            )
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [
                ex.submit(
                    avaliar_uma_imagem,
                    str(p),
                    suite,
                    incluir_codecs_std,
                    incluir_auto_suite,
                    incluir_auto_todos,
                    modo,
                )
                for p in caminhos
            ]
            for fut in as_completed(futs):
                processar_resultado(fut.result())

    # Ordenação determinística
    ordem_chave: Dict[str, int] = {
        AUTO_TODOS_KEY: 0,
        auto_key: 1,
    }
    for i, s in enumerate(suite):
        ordem_chave[s[0]] = 2 + i
    ordem_chave["STD_PNG"] = 2 + len(suite)
    ordem_chave["STD_JPEG2000"] = 3 + len(suite)
    ordem_chave["STD_WEBP"] = 4 + len(suite)
    todos_registos.sort(key=lambda r: (ordem_img.get(r["imagem"], 9999), ordem_chave.get(r["chave"], 999)))

    # Indexação por chave
    por_chave_bpc: Dict[str, Dict[str, float]] = {}
    por_chave_regs: Dict[str, List[dict]] = {}
    for r in todos_registos:
        por_chave_bpc.setdefault(r["chave"], {})[r["imagem"]] = r["bpc"]
        por_chave_regs.setdefault(r["chave"], []).append(r)

    # Deltas pareados contra a fixa, P4 original e AUTO
    venc_map = por_chave_bpc.get(VENC_KEY, {})
    p4_map = por_chave_bpc.get(P4_ORIG_KEY, {})
    auto_map = por_chave_bpc.get(auto_key, {})
    for r in todos_registos:
        im = r["imagem"]
        r["delta_vs_vencedora"] = round(r["bpc"] - venc_map[im], 6) if im in venc_map else ""
        r["delta_vs_p4_orig"] = round(r["bpc"] - p4_map[im], 6) if im in p4_map else ""
        r["delta_vs_auto"] = round(r["bpc"] - auto_map[im], 6) if im in auto_map else ""

    chaves_presentes = sorted(por_chave_regs.keys(), key=lambda x: ordem_chave.get(x, 999))

    # Friedman apenas nas pipelines fixas TIC3 (mantém comparação metodológica limpa)
    chaves_tic3_fixas = [
        s[0] for s in suite if s[0] in por_chave_bpc and len(por_chave_bpc[s[0]]) == len(caminhos)
    ]
    friedman_txt = "N/D"
    if HAS_SCIPY and len(chaves_tic3_fixas) >= 3 and len(caminhos) >= 2:
        nomes_comuns = [p.name for p in caminhos]
        amostras_f = [[por_chave_bpc[k][n] for n in nomes_comuns] for k in chaves_tic3_fixas]
        try:
            st_f, pv_f = friedmanchisquare(*amostras_f)
            friedman_txt = f"Chi2 = {st_f:.4f}, p = {pv_f:.4e} (k={len(chaves_tic3_fixas)}, n={len(caminhos)})"
        except Exception as e:
            friedman_txt = f"indisponível ({e})"

    # Wilcoxon + Holm-Bonferroni contra a fixa e contra AUTO
    w_venc, pr_venc, pa_venc = _calcular_wilcoxon_vs_ref(VENC_KEY, chaves_presentes, por_chave_bpc, caminhos)
    w_auto, pr_auto, pa_auto = _calcular_wilcoxon_vs_ref(auto_key, chaves_presentes, por_chave_bpc, caminhos)

    med_venc_global = statistics.median(venc_map.values()) if venc_map else float("nan")
    med_auto_global = statistics.median(auto_map.values()) if auto_map else float("nan")

    resumo_linhas: List[dict] = []
    for k in chaves_presentes:
        grp = por_chave_regs[k]
        bpcs = [g["bpc"] for g in grp]
        med = statistics.median(bpcs)
        q1 = _quantil(bpcs, 0.25)
        q3 = _quantil(bpcs, 0.75)
        dp = statistics.stdev(bpcs) if len(bpcs) > 1 else 0.0
        deltas_v = [g["delta_vs_vencedora"] for g in grp if isinstance(g["delta_vs_vencedora"], (int, float))]
        deltas_a = [g["delta_vs_auto"] for g in grp if isinstance(g["delta_vs_auto"], (int, float))]
        t_enc_med = statistics.median(g["tempo_enc_s"] for g in grp)
        t_dec_med = statistics.median(g["tempo_dec_s"] for g in grp)
        tot_orig = sum(g["bytes_originais"] for g in grp)
        tot_comp = sum(g["bytes_reais"] for g in grp)
        resumo_linhas.append({
            "chave": k,
            "grupo": grp[0]["grupo"],
            "pipeline_combo": grp[0]["pipeline_combo"],
            "n_imagens": len(grp),
            "q1_bpc": round(q1, 6),
            "mediana_bpc": round(med, 6),
            "q3_bpc": round(q3, 6),
            "iqr_bpc": round(q3 - q1, 6),
            "media_bpc": round(statistics.mean(bpcs), 6),
            "dp_bpc": round(dp, 6),
            "min_bpc": round(min(bpcs), 6),
            "max_bpc": round(max(bpcs), 6),
            "racio_global": round(tot_orig / tot_comp, 4) if tot_comp > 0 else 0.0,
            "bytes_totais": tot_comp,
            "delta_med_vs_venc": round(med - med_venc_global, 6) if not math.isnan(med_venc_global) else "",
            "delta_pareado_med_vs_venc": (
                round(statistics.median(deltas_v), 6) if (k != VENC_KEY and deltas_v) else (0.0 if k == VENC_KEY else "")
            ),
            "venc_ganha_n": sum(1 for d in deltas_v if d > 0) if k != VENC_KEY else "-",
            "wilcoxon_W_vs_venc": round(w_venc[k], 4) if k in w_venc and not math.isnan(w_venc[k]) else "",
            "p_raw_vs_venc": f"{pr_venc[k]:.4e}" if k in pr_venc and not math.isnan(pr_venc[k]) else "",
            "p_adj_holm_vs_venc": f"{pa_venc[k]:.4e}" if k in pa_venc else "",
            "delta_med_vs_auto": round(med - med_auto_global, 6) if not math.isnan(med_auto_global) else "",
            "delta_pareado_med_vs_auto": (
                round(statistics.median(deltas_a), 6) if (k != auto_key and deltas_a) else (0.0 if k == auto_key else "")
            ),
            "auto_ganha_n": sum(1 for d in deltas_a if d > 0) if (auto_map and k != auto_key) else "-",
            "wilcoxon_W_vs_auto": round(w_auto[k], 4) if k in w_auto and not math.isnan(w_auto[k]) else "",
            "p_raw_vs_auto": f"{pr_auto[k]:.4e}" if k in pr_auto and not math.isnan(pr_auto[k]) else "",
            "p_adj_holm_vs_auto": f"{pa_auto[k]:.4e}" if k in pa_auto else "",
            "tempo_enc_med_s": round(t_enc_med, 4),
            "tempo_dec_med_s": round(t_dec_med, 4),
            "lossless_100pct": all(g["lossless_ok"] for g in grp),
        })

    csv_det = pasta_saida / f"avaliacao_final_detalhado_{conjunto}_{modo}.csv"
    csv_res = pasta_saida / f"avaliacao_final_resumo_{conjunto}_{modo}.csv"
    escrever_csv(csv_det, list(todos_registos[0].keys()), todos_registos)
    escrever_csv(csv_res, list(resumo_linhas[0].keys()), resumo_linhas)

    # Tabela no terminal
    usar_ref_auto = bool(auto_map)
    ref_label = "AUTO" if usar_ref_auto else "Venc"
    t_rows = []
    for r in resumo_linhas:
        if usar_ref_auto:
            dm = f"{r['delta_med_vs_auto']:+.4f}" if isinstance(r["delta_med_vs_auto"], (int, float)) else "N/D"
            padj = r["p_adj_holm_vs_auto"] if r["p_adj_holm_vs_auto"] else "—"
            if r["chave"] == auto_key:
                dm = "0.0000 (Base)"
                padj = "—"
        else:
            dm = f"{r['delta_med_vs_venc']:+.4f}" if isinstance(r["delta_med_vs_venc"], (int, float)) else "N/D"
            padj = r["p_adj_holm_vs_venc"] if r["p_adj_holm_vs_venc"] else "—"
            if r["chave"] == VENC_KEY:
                dm = "0.0000 (Base)"
                padj = "—"
        t_rows.append([
            r["pipeline_combo"],
            f"{r['q1_bpc']:.4f}",
            f"{r['mediana_bpc']:.4f}",
            f"{r['q3_bpc']:.4f}",
            f"{r['iqr_bpc']:.4f}",
            f"{r['media_bpc']:.4f} ± {r['dp_bpc']:.4f}",
            dm,
            str(padj),
            f"{r['tempo_enc_med_s']:.2f}/{r['tempo_dec_med_s']:.2f}",
            "OK" if r["lossless_100pct"] else "FALHA",
        ])

    imprimir_tabela(
        f"AVALIAÇÃO FINAL TIC3 — {conjunto.upper()} (modo={modo}, referência: {auto_key if usar_ref_auto else VENC_KEY})",
        ["Pipeline / Codec", "Q1", "Mediana", "Q3", "IQR", "Média ± DP", f"Δ vs {ref_label}", "p_adj Holm", "Enc/Dec(s)", "MSE=0"],
        t_rows,
    )

    print(f"\n[TESTE DE FRIEDMAN — apenas pipelines fixas TIC3] {friedman_txt}")
    _imprimir_distribuicao_auto(por_chave_regs, auto_key)
    _imprimir_distribuicao_auto(por_chave_regs, AUTO_TODOS_KEY)

    if auto_key in por_chave_regs:
        _imprimir_poupanca(por_chave_regs, auto_key, auto_key, VENC_KEY, "FIXA_RCT_AVG_BLK")
        _imprimir_poupanca(por_chave_regs, auto_key, auto_key, P4_ORIG_KEY, "P4_ORIG")
        _imprimir_poupanca(por_chave_regs, auto_key, auto_key, P4_OPT_KEY, "P4_OPT")
        _imprimir_poupanca(por_chave_regs, auto_key, auto_key, "STD_PNG", "PNG")
        _imprimir_poupanca(por_chave_regs, auto_key, auto_key, "STD_JPEG2000", "JP2")
        _imprimir_poupanca(por_chave_regs, auto_key, auto_key, "STD_WEBP", "WebP")
        if VENC_KEY in por_chave_regs:
            t_enc_a = statistics.median(g["tempo_enc_s"] for g in por_chave_regs[auto_key])
            t_enc_v = statistics.median(g["tempo_enc_s"] for g in por_chave_regs[VENC_KEY])
            t_dec_a = statistics.median(g["tempo_dec_s"] for g in por_chave_regs[auto_key])
            t_dec_v = statistics.median(g["tempo_dec_s"] for g in por_chave_regs[VENC_KEY])
            r_enc = t_enc_a / t_enc_v if t_enc_v > 0 else float("nan")
            r_dec = t_dec_a / t_dec_v if t_dec_v > 0 else float("nan")
            print(
                f"[COMPROMISSO TEMPO — {auto_key} vs FIXA] "
                f"Encode mediana: {t_enc_a:.2f}s vs {t_enc_v:.2f}s ({r_enc:.2f}×) | "
                f"Decode mediana: {t_dec_a:.2f}s vs {t_dec_v:.2f}s ({r_dec:.2f}×)"
            )
    else:
        _imprimir_poupanca(por_chave_regs, VENC_KEY, "FIXA_RCT_AVG_BLK", P4_ORIG_KEY, "P4_ORIG")
        _imprimir_poupanca(por_chave_regs, VENC_KEY, "FIXA_RCT_AVG_BLK", P4_OPT_KEY, "P4_OPT")

    if AUTO_TODOS_KEY in por_chave_regs and auto_key in por_chave_regs:
        _imprimir_poupanca(por_chave_regs, AUTO_TODOS_KEY, AUTO_TODOS_KEY, auto_key, auto_key)

    figs: List[Path] = []
    if gerar_graficos:
        figs = gerar_graficos_ieee(por_chave_bpc, suite, pasta_saida, conjunto, auto_key)

    n_tic3 = sum(1 for r in todos_registos if r["grupo"] != "codec_std")
    n_std = sum(1 for r in todos_registos if r["grupo"] == "codec_std")
    n_std_ok = sum(1 for r in todos_registos if r["grupo"] == "codec_std" and r["lossless_ok"])
    t_total = time.perf_counter() - t_inicio
    print(f"\nValidação bit-a-bit (MSE = 0) TIC3 (fixas + AUTO): {n_tic3 - falhas_totais}/{n_tic3} OK.")
    if n_std > 0:
        print(f"Validação bit-a-bit codecs padrão: {n_std_ok}/{n_std} OK.")
    print(f"Tempo total: {t_total:.1f}s ({t_total / 60.0:.1f} min)")
    print(f"Ficheiros guardados em: {pasta_saida}")
    print(f"  - {csv_det.name}")
    print(f"  - {csv_res.name}")
    for fg in figs:
        print(f"  - {fg.name}")
    if not HAS_SCIPY:
        print("[AVISO] scipy não está instalado; testes Friedman/Wilcoxon ignorados.", file=sys.stderr)

    if csv_parcial.exists():
        csv_parcial.unlink()

    return 0 if falhas_totais == 0 else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Avaliação final no conjunto test (via codec_core.py): seleção AUTO por imagem, "
            "pipeline fixa (RCT+AVERAGE+GR_BLOCOS), baseline P4 (0.75·μ e 0.50·μ), "
            "ablações e codecs padrão (PNG/JPEG 2000/WebP)."
        )
    )
    parser.add_argument(
        "--conjunto",
        choices=("test", "dev", "todos", "pasta"),
        default="test",
        help="Subconjunto de divisao_dataset.json a avaliar (omissão: test).",
    )
    parser.add_argument(
        "--modo",
        choices=tuple(SUITES.keys()),
        default="completo",
        help="completo (9 fixas + AUTO_TIC3), rapido (6 fixas) ou minimo (3 fixas).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Nº de processos paralelos por imagem (omissão: 1 para tempos limpos; ex.: 4 para acelerar).",
    )
    parser.add_argument(
        "--pasta",
        type=Path,
        default=PASTA_IMAGENS,
        help=f"Pasta das imagens (omissão: {PASTA_IMAGENS}).",
    )
    parser.add_argument(
        "--divisao",
        type=Path,
        default=FICHEIRO_DIVISAO,
        help=f"Caminho para divisao_dataset.json (omissão: {FICHEIRO_DIVISAO}).",
    )
    parser.add_argument(
        "--saida",
        type=Path,
        default=PASTA_SAIDA,
        help=f"Pasta de saída (omissão: {PASTA_SAIDA}).",
    )
    parser.add_argument(
        "--limite",
        type=int,
        default=0,
        help="Limita o número de imagens (0 = todas; útil para testar rapidamente com --limite 1).",
    )
    parser.add_argument(
        "--sem-auto",
        action="store_true",
        help="Desativa o cálculo da linha AUTO derivada da suite.",
    )
    parser.add_argument(
        "--incluir-auto-todos",
        action="store_true",
        help="Executa também seleção automática exaustiva sobre as 60 combinações (20 se C=1).",
    )
    parser.add_argument(
        "--sem-codecs-std",
        action="store_true",
        help="Ignora PNG, JPEG 2000 e WebP.",
    )
    parser.add_argument(
        "--sem-graficos",
        action="store_true",
        help="Não gera os gráficos PNG a 300 DPI.",
    )
    return parser.parse_args()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if hasattr(sys.stderr, "reconfigure"):
        try:
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    args = parse_args()
    caminhos = carregar_lista_imagens(args.pasta, args.divisao, args.conjunto)
    if args.limite > 0:
        caminhos = caminhos[: args.limite]

    return executar_avaliacao(
        caminhos=caminhos,
        pasta_saida=args.saida,
        conjunto=args.conjunto,
        modo=args.modo,
        workers=max(1, args.workers),
        incluir_codecs_std=not args.sem_codecs_std,
        incluir_auto_suite=not args.sem_auto,
        incluir_auto_todos=args.incluir_auto_todos,
        gerar_graficos=not args.sem_graficos,
    )


if __name__ == "__main__":
    raise SystemExit(main())