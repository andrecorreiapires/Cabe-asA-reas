#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
avaliar_test_final.py — Avaliação Final Congelada no Conjunto de Teste (TIC3)

Script autónomo (não depende de `explorar_combos.py` nem de `codec_core.py`)
para validar no conjunto `test` (definido em `divisao_dataset.json`) a pipeline
vencedora selecionada no `dev` (`RCT+AVERAGE+GR_BLOCOS`), sem data leakage:

  1. Pipeline vencedora congelada (dev #1): RCT + AVERAGE + GR_BLOCOS (32×32)
  2. Baseline P4 original (0.75·μ):        RGB + GAP + GR_CONTEXTO
  3. Baseline P4 corrigida (0.50·μ):       RGB + GAP + GR_CONTEXTO_OPT
  4. Ablações em torno da vencedora (1 peça trocada de cada vez):
       - Cor (RCT -> RGB):                 RGB + AVERAGE + GR_BLOCOS
       - Cor (RCT -> SG):                  SG  + AVERAGE + GR_BLOCOS
       - Preditor (AVERAGE -> GAP):        RCT + GAP     + GR_BLOCOS
       - Codificador (BLOCOS -> GLOBAL):   RCT + AVERAGE + GR_GLOBAL
       - Codificador (BLOCOS -> CTX 0.75): RCT + AVERAGE + GR_CONTEXTO
       - Codificador (BLOCOS -> CTX 0.50): RCT + AVERAGE + GR_CONTEXTO_OPT
  5. Codecs padrão lossless: PNG (optimize=True), JPEG 2000 (irreversible=False),
     WebP (lossless=True, quality=100).
  6. Validação bit-a-bit (MSE = 0) em todas as imagens e pipelines TIC3.
  7. Testes estatísticos não-paramétricos (Friedman global + Wilcoxon signed-rank
     pareado com correção de Holm-Bonferroni) contra a vencedora e contra a P4.
  8. Exportação de CSVs (detalhado, resumo estatístico, parcial incremental) e
     2 boxplots a 300 DPI prontos para relatório IEEE.

Nota sobre o cabeçalho TIC3 (13 bytes, big-endian `>4sBHHBBBB`):
  - Para GR_GLOBAL (id=0), GR_BLOCOS (id=1) e GR_CONTEXTO 0.75·μ (id=2),
    o bitstream é bit-a-bit idêntico ao de `explorar_combos_4.py`.
  - Para GR_CONTEXTO_OPT 0.50·μ (id=3), usa exatamente o mesmo cabeçalho de
    13 bytes e 0 bytes auxiliares, alterando apenas o critério de escolha de k
    para `2 * n_ctx * 2^k < a_ctx` (limiar 0.50·μ, alinhado com JPEG-LS).

Exemplos de uso:
  python avaliar_test_final.py                         # completo no `test` (1 thread, tempos limpos)
  python avaliar_test_final.py --workers 4             # completo no `test` (~3–4× mais rápido)
  python avaliar_test_final.py --modo rapido           # 6 combos principais + codecs padrão
  python avaliar_test_final.py --modo minimo           # só vencedora + P4 + codecs padrão
  python avaliar_test_final.py --conjunto dev --modo completo  # opcional: confirmar 0.50·μ no `dev`
  python avaliar_test_final.py --limite 1              # teste rápido de caminhos (1 imagem)

Dependências: numpy, pillow, scipy, matplotlib.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import statistics
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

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
PASTA_SAIDA = BASE_DIR / "resultados_test_final"
EXTENSOES_SUPORTADAS = (".tiff", ".tif", ".png", ".bmp")

# Formato TIC3 (13 bytes, big-endian)
TIC3_MAGIC = b"TIC3"
TIC3_VERSION = 3
TIC3_HEADER_FMT = ">4sBHHBBBB"
TIC3_HEADER_SIZE = struct.calcsize(TIC3_HEADER_FMT)  # 13 bytes

TRANSFORMADAS: Tuple[str, ...] = ("RGB", "SG", "RCT")
PREDITORES: Tuple[str, ...] = ("GAP", "AVERAGE", "MED", "PAETH", "SUB")
CODIFICADORES: Tuple[str, ...] = ("GR_GLOBAL", "GR_BLOCOS", "GR_CONTEXTO", "GR_CONTEXTO_OPT")

COLOR_ID = {nome: i for i, nome in enumerate(TRANSFORMADAS)}
PRED_ID = {nome: i for i, nome in enumerate(PREDITORES)}
ENT_ID = {nome: i for i, nome in enumerate(CODIFICADORES)}

TAMANHO_BLOCO = 32
K_MAX = 10
ESCAPE_Q = 31
CTX_RESET = 64

# Definição dos modos de avaliação: (chave, rótulo curto, transformada, preditor, codificador, grupo)
# grupo in {"vencedora", "baseline", "abl_cor", "abl_pred", "abl_cod"}
SUITE_COMPLETA: Tuple[Tuple[str, str, str, str, str, str], ...] = (
    ("VENC_RCT_AVG_BLK",   "RCT+Avg\n+GR_BLOCOS*", "RCT", "AVERAGE", "GR_BLOCOS",       "vencedora"),
    ("ABL_RGB_AVG_BLK",    "RGB+Avg\n+GR_BLOCOS",  "RGB", "AVERAGE", "GR_BLOCOS",       "abl_cor"),
    ("ABL_SG_AVG_BLK",     "SG+Avg\n+GR_BLOCOS",   "SG",  "AVERAGE", "GR_BLOCOS",       "abl_cor"),
    ("ABL_RCT_GAP_BLK",    "RCT+GAP\n+GR_BLOCOS",  "RCT", "GAP",     "GR_BLOCOS",       "abl_pred"),
    ("ABL_RCT_AVG_GLB",    "RCT+Avg\n+GR_GLOBAL",  "RCT", "AVERAGE", "GR_GLOBAL",       "abl_cod"),
    ("ABL_RCT_AVG_CTX",    "RCT+Avg\n+CTX(0.75)",  "RCT", "AVERAGE", "GR_CONTEXTO",     "abl_cod"),
    ("ABL_RCT_AVG_CTXOPT", "RCT+Avg\n+CTX(0.50)",  "RCT", "AVERAGE", "GR_CONTEXTO_OPT", "abl_cod"),
    ("P4_ORIG",            "P4 orig\n(RGB+GAP+0.75)", "RGB", "GAP", "GR_CONTEXTO",      "baseline"),
    ("P4_OPT",             "P4*\n(RGB+GAP+0.50)",     "RGB", "GAP", "GR_CONTEXTO_OPT",  "baseline"),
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

CODEC_LABELS = {
    "STD_PNG":      "PNG\n(DEFLATE)",
    "STD_JPEG2000": "JPEG 2000\nLossless",
    "STD_WEBP":     "WebP\nLossless",
}


# ==============================================================================
# Leitor / Escritor de bits (fluxo real alinhado ao byte, MSB-first)
# ==============================================================================

class BitWriter:
    """Escritor de bits linear O(N) para bytearray (MSB-first)."""

    __slots__ = ("buf", "acc", "nbits")

    def __init__(self) -> None:
        self.buf = bytearray()
        self.acc = 0
        self.nbits = 0

    def write_bits(self, value: int, count: int) -> None:
        acc = (self.acc << count) | value
        nbits = self.nbits + count
        buf = self.buf
        while nbits >= 8:
            nbits -= 8
            buf.append((acc >> nbits) & 0xFF)
            acc &= (1 << nbits) - 1 if nbits else 0
        self.acc = acc
        self.nbits = nbits

    def align_to_byte(self) -> int:
        pad = 0
        if self.nbits > 0:
            pad = 8 - self.nbits
            self.buf.append((self.acc << pad) & 0xFF)
            self.acc = 0
            self.nbits = 0
        return pad


class BitReader:
    """Leitor de bits linear O(N) (MSB-first)."""

    __slots__ = ("data", "pos", "length", "acc", "nbits")

    def __init__(self, data: bytes, offset: int = 0) -> None:
        self.data = data
        self.pos = offset
        self.length = len(data)
        self.acc = 0
        self.nbits = 0

    def read_bits(self, count: int) -> int:
        if count == 0:
            return 0
        acc = self.acc
        nbits = self.nbits
        data = self.data
        pos = self.pos
        length = self.length
        while nbits < count:
            if pos >= length:
                raise EOFError("Fim inesperado do bitstream TIC3.")
            acc = (acc << 8) | data[pos]
            pos += 1
            nbits += 8
        nbits -= count
        val = (acc >> nbits) & ((1 << count) - 1)
        self.acc = acc & ((1 << nbits) - 1) if nbits else 0
        self.nbits = nbits
        self.pos = pos
        return val

    def read_gr(self, k: int, nbits_esc: int) -> int:
        acc = self.acc
        nbits = self.nbits
        data = self.data
        pos = self.pos
        length = self.length

        q = 0
        while q < ESCAPE_Q:
            if nbits == 0:
                if pos >= length:
                    raise EOFError("Fim inesperado ao ler quociente unário.")
                acc = data[pos]
                pos += 1
                nbits = 8
            nbits -= 1
            if ((acc >> nbits) & 1) == 0:
                break
            q += 1

        if q == ESCAPE_Q:
            while nbits < nbits_esc:
                if pos >= length:
                    raise EOFError("Fim inesperado ao ler símbolo em escape.")
                acc = (acc << 8) | data[pos]
                pos += 1
                nbits += 8
            nbits -= nbits_esc
            u = (acc >> nbits) & ((1 << nbits_esc) - 1)
        else:
            if k > 0:
                while nbits < k:
                    if pos >= length:
                        raise EOFError("Fim inesperado ao ler resto Golomb-Rice.")
                    acc = (acc << 8) | data[pos]
                    pos += 1
                    nbits += 8
                nbits -= k
                rem = (acc >> nbits) & ((1 << k) - 1)
                u = (q << k) | rem
            else:
                u = q

        self.acc = acc & ((1 << nbits) - 1) if nbits else 0
        self.nbits = nbits
        self.pos = pos
        return u


# ==============================================================================
# Transformadas de cor reversíveis em aritmética inteira exata
# ==============================================================================

def limites_canal(transformada: str, canal: int) -> Tuple[int, int]:
    if transformada == "RGB":
        return 0, 255
    if transformada == "SG":
        return (0, 255) if canal == 1 else (-255, 255)
    if transformada == "RCT":
        return (0, 255) if canal == 0 else (-255, 255)
    raise ValueError(f"Transformada desconhecida: {transformada}")


def bits_escape_canal(transformada: str, canal: int) -> int:
    lo, hi = limites_canal(transformada, canal)
    max_r = hi - lo
    return (2 * max_r).bit_length()


def aplicar_transformada(img: np.ndarray, transformada: str) -> np.ndarray:
    x = img.astype(np.int32)
    c = x.shape[2]
    if c == 1 or transformada == "RGB":
        return x
    if c != 3:
        raise ValueError(f"Transformada '{transformada}' requer 3 canais RGB (recebeu {c}).")
    r, g, b = x[:, :, 0], x[:, :, 1], x[:, :, 2]
    out = np.empty_like(x, dtype=np.int32)
    if transformada == "SG":
        out[:, :, 0] = r - g
        out[:, :, 1] = g
        out[:, :, 2] = b - g
    elif transformada == "RCT":
        out[:, :, 0] = (r + (g << 1) + b) >> 2
        out[:, :, 1] = b - g
        out[:, :, 2] = r - g
    else:
        raise ValueError(f"Transformada desconhecida: {transformada}")
    return out


def reverter_transformada(planos: np.ndarray, transformada: str) -> np.ndarray:
    c = planos.shape[2]
    if c == 1 or transformada == "RGB":
        if planos.min() < 0 or planos.max() > 255:
            raise ValueError(
                f"Reconstrução RGB fora de [0, 255]: min={int(planos.min())}, max={int(planos.max())}"
            )
        return planos.astype(np.uint8)

    c0 = planos[:, :, 0].astype(np.int32)
    c1 = planos[:, :, 1].astype(np.int32)
    c2 = planos[:, :, 2].astype(np.int32)
    out = np.empty(planos.shape, dtype=np.int32)
    if transformada == "SG":
        g = c1
        out[:, :, 0] = c0 + g
        out[:, :, 1] = g
        out[:, :, 2] = c2 + g
    elif transformada == "RCT":
        y, cb, cr = c0, c1, c2
        g = y - ((cb + cr) >> 2)
        out[:, :, 0] = cr + g
        out[:, :, 1] = g
        out[:, :, 2] = cb + g
    else:
        raise ValueError(f"Transformada desconhecida: {transformada}")

    if out.min() < 0 or out.max() > 255:
        raise ValueError(
            f"Reconstrução fora de [0, 255]: min={int(out.min())}, max={int(out.max())}"
        )
    return out.astype(np.uint8)


# ==============================================================================
# Preditores espaciais causais 2D
# ==============================================================================

def prever_plano_vetorizado(plane: np.ndarray, preditor: str, lo: int, hi: int) -> np.ndarray:
    h, w = plane.shape
    p = np.zeros((h, w), dtype=np.int32)
    if w > 1:
        p[0, 1:] = plane[0, :-1]
    if h > 1:
        p[1:, 0] = plane[:-1, 0]
    if h <= 1 or w <= 1:
        return p

    a = plane[1:, :-1]   # W
    b = plane[:-1, 1:]   # N
    c = plane[:-1, :-1]  # NW

    if preditor == "SUB":
        pred = a
    elif preditor == "AVERAGE":
        pred = (a + b) >> 1
    elif preditor == "PAETH":
        p0 = a + b - c
        da = np.abs(p0 - a)
        db = np.abs(p0 - b)
        dc = np.abs(p0 - c)
        pred = np.where((da <= db) & (da <= dc), a, np.where(db <= dc, b, c))
    elif preditor == "MED":
        mn = np.minimum(a, b)
        mx = np.maximum(a, b)
        pred = np.where(c >= mx, mn, np.where(c <= mn, mx, a + b - c))
    elif preditor == "GAP":
        ne = np.empty_like(a)
        if w > 2:
            ne[:, :-1] = plane[:-1, 2:]
        ne[:, -1] = b[:, -1]

        ww = np.empty_like(a)
        ww[:, 0] = a[:, 0]
        if w > 2:
            ww[:, 1:] = plane[1:, :-2]

        nn = np.empty_like(a)
        nn[0, :] = b[0, :]
        if h > 2:
            nn[1:, :] = plane[:-2, 1:]

        nne = np.empty_like(a)
        nne[0, :] = ne[0, :]
        if h > 2:
            if w > 2:
                nne[1:, :-1] = plane[:-2, 2:]
            nne[1:, -1] = nn[1:, -1]

        dh = np.abs(a - ww) + np.abs(b - c) + np.abs(ne - b)
        dv = np.abs(a - c) + np.abs(b - nn) + np.abs(ne - nne)
        diff = dv - dh
        base = ((a + b) >> 1) + ((ne - c) >> 2)
        pred = np.where(
            diff > 80, a,
            np.where(
                diff < -80, b,
                np.where(
                    diff > 32, (base + a) >> 1,
                    np.where(
                        diff > 8, (3 * base + a) >> 2,
                        np.where(
                            diff < -32, (base + b) >> 1,
                            np.where(diff < -8, (3 * base + b) >> 2, base),
                        ),
                    ),
                ),
            ),
        )
        pred = np.clip(pred, lo, hi)
    else:
        raise ValueError(f"Preditor desconhecido: {preditor}")

    p[1:, 1:] = pred
    return p


def _prever_pixel_escalar(
    plane: List[int],
    y: int,
    x: int,
    w: int,
    pred_id: int,
    lo: int,
    hi: int,
) -> int:
    if y == 0:
        return 0 if x == 0 else plane[x - 1]
    idx = y * w + x
    if x == 0:
        return plane[idx - w]

    a = plane[idx - 1]      # W
    b = plane[idx - w]      # N
    if pred_id == 4:        # SUB
        return a
    if pred_id == 1:        # AVERAGE
        return (a + b) >> 1

    c = plane[idx - w - 1]  # NW
    if pred_id == 2:        # MED
        mn, mx = (a, b) if a < b else (b, a)
        if c >= mx:
            return mn
        if c <= mn:
            return mx
        return a + b - c

    if pred_id == 3:        # PAETH
        p0 = a + b - c
        da = abs(p0 - a)
        db = abs(p0 - b)
        dc = abs(p0 - c)
        if da <= db and da <= dc:
            return a
        if db <= dc:
            return b
        return c

    # pred_id == 0 -> GAP (7 píxeis causais, CALIC)
    ne = plane[idx - w + 1] if x + 1 < w else b
    ww = plane[idx - 2] if x >= 2 else a
    nn = plane[idx - (w << 1)] if y >= 2 else b
    if y >= 2:
        nne = plane[idx - (w << 1) + 1] if x + 1 < w else nn
    else:
        nne = ne

    dh = abs(a - ww) + abs(b - c) + abs(ne - b)
    dv = abs(a - c) + abs(b - nn) + abs(ne - nne)
    diff = dv - dh

    if diff > 80:
        p = a
    elif diff < -80:
        p = b
    else:
        p = ((a + b) >> 1) + ((ne - c) >> 2)
        if diff > 32:
            p = (p + a) >> 1
        elif diff > 8:
            p = (3 * p + a) >> 2
        elif diff < -32:
            p = (p + b) >> 1
        elif diff < -8:
            p = (3 * p + b) >> 2

    if p < lo:
        return lo
    if p > hi:
        return hi
    return p


# ==============================================================================
# Codificação / Descodificação ZigZag + Golomb-Rice
# ==============================================================================

def _zigzag_vetorizado(res: np.ndarray) -> np.ndarray:
    return np.where(res >= 0, res << 1, ((-res) << 1) - 1).astype(np.int32)


def _melhor_k_vetorizado(u: np.ndarray, nbits_esc: int) -> int:
    if u.size == 0:
        return 0
    melhor_k = 0
    melhor_bits: Optional[int] = None
    esc_cost = ESCAPE_Q + nbits_esc
    for k in range(K_MAX + 1):
        q = u >> k
        cost_normal = q + 1 + k
        bits = int(np.where(q < ESCAPE_Q, cost_normal, esc_cost).sum())
        if melhor_bits is None or bits < melhor_bits:
            melhor_bits = bits
            melhor_k = k
    return melhor_k


def _escrever_simbolos_gr(bw: BitWriter, u_list: List[int], k: int, nbits_esc: int) -> None:
    acc = bw.acc
    nbits = bw.nbits
    buf_append = bw.buf.append
    mask_k = (1 << k) - 1
    esc_bits = (1 << ESCAPE_Q) - 1
    esc_q = ESCAPE_Q

    for u in u_list:
        q = u >> k
        if q < esc_q:
            if q > 0:
                acc = (acc << (q + 1)) | (((1 << q) - 1) << 1)
                nbits += q + 1
            else:
                acc <<= 1
                nbits += 1
            if k > 0:
                acc = (acc << k) | (u & mask_k)
                nbits += k
        else:
            acc = (acc << esc_q) | esc_bits
            nbits += esc_q
            acc = (acc << nbits_esc) | u
            nbits += nbits_esc

        while nbits >= 8:
            nbits -= 8
            buf_append((acc >> nbits) & 0xFF)
            acc &= (1 << nbits) - 1 if nbits else 0

    bw.acc = acc
    bw.nbits = nbits


def _escrever_simbolo_gr_inline(
    acc: int,
    nbits: int,
    buf_append,
    u: int,
    k: int,
    nbits_esc: int,
) -> Tuple[int, int]:
    q = u >> k if k > 0 else u
    if q < ESCAPE_Q:
        if q > 0:
            acc = (acc << (q + 1)) | (((1 << q) - 1) << 1)
            nbits += q + 1
        else:
            acc <<= 1
            nbits += 1
        if k > 0:
            acc = (acc << k) | (u & ((1 << k) - 1))
            nbits += k
    else:
        acc = (acc << ESCAPE_Q) | ((1 << ESCAPE_Q) - 1)
        nbits += ESCAPE_Q
        acc = (acc << nbits_esc) | u
        nbits += nbits_esc

    while nbits >= 8:
        nbits -= 8
        buf_append((acc >> nbits) & 0xFF)
        acc &= (1 << nbits) - 1 if nbits else 0

    return acc, nbits


# ==============================================================================
# Codificação / Descodificação TIC3
# ==============================================================================

def codificar_tic3(
    img: np.ndarray,
    transformada: str,
    preditor: str,
    codificador: str,
) -> Tuple[bytes, int, int]:
    """
    Codifica imagem uint8 (H, W, C) em TIC3.
    GR_BLOCOS escreve símbolos em ordem raster (causal para o GAP).
    GR_CONTEXTO     usa limiar 0.75·μ (4*N*2^k < 3*A), idêntico ao `dev`.
    GR_CONTEXTO_OPT usa limiar 0.50·μ (2*N*2^k < 1*A), próximo do ótimo teórico (~0.4812·μ).
    """
    h, w, c = img.shape
    header = struct.pack(
        TIC3_HEADER_FMT,
        TIC3_MAGIC,
        TIC3_VERSION,
        h,
        w,
        c,
        COLOR_ID[transformada],
        PRED_ID[preditor],
        ENT_ID[codificador],
    )

    planos = aplicar_transformada(img, transformada)
    bw = BitWriter()
    bits_auxiliares = 0

    if codificador == "GR_BLOCOS":
        bw.write_bits(TAMANHO_BLOCO, 8)
        bits_auxiliares += 8

    for ch in range(c):
        lo, hi = limites_canal(transformada, ch)
        nbits_esc = bits_escape_canal(transformada, ch)
        plane = planos[:, :, ch]
        pred = prever_plano_vetorizado(plane, preditor, lo, hi)
        res = plane - pred
        u_arr = _zigzag_vetorizado(res)

        if codificador == "GR_GLOBAL":
            k_opt = _melhor_k_vetorizado(u_arr, nbits_esc)
            bw.write_bits(k_opt, 8)
            bits_auxiliares += 8
            _escrever_simbolos_gr(bw, u_arr.ravel().tolist(), k_opt, nbits_esc)

        elif codificador == "GR_BLOCOS":
            nby = (h + TAMANHO_BLOCO - 1) // TAMANHO_BLOCO
            nbx = (w + TAMANHO_BLOCO - 1) // TAMANHO_BLOCO
            k_table: List[int] = []
            for by in range(nby):
                y0 = by * TAMANHO_BLOCO
                y1 = min(y0 + TAMANHO_BLOCO, h)
                for bx in range(nbx):
                    x0 = bx * TAMANHO_BLOCO
                    x1 = min(x0 + TAMANHO_BLOCO, w)
                    k_table.append(_melhor_k_vetorizado(u_arr[y0:y1, x0:x1], nbits_esc))

            for k_blk in k_table:
                bw.write_bits(k_blk, 4)
            bits_auxiliares += 4 * len(k_table)

            acc, nbits, buf_append = bw.acc, bw.nbits, bw.buf.append
            u_rows = u_arr.tolist()
            for y in range(h):
                row_u = u_rows[y]
                row_base = (y // TAMANHO_BLOCO) * nbx
                for x in range(w):
                    k_blk = k_table[row_base + (x // TAMANHO_BLOCO)]
                    acc, nbits = _escrever_simbolo_gr_inline(
                        acc, nbits, buf_append, row_u[x], k_blk, nbits_esc
                    )
            bw.acc, bw.nbits = acc, nbits

        elif codificador in ("GR_CONTEXTO", "GR_CONTEXTO_OPT"):
            regra_opt = codificador == "GR_CONTEXTO_OPT"
            a_ctx = [2, 8, 24, 64]
            n_ctx = [1, 1, 1, 1]
            res_abs = np.abs(res).tolist()
            u_rows = u_arr.tolist()
            acc, nbits, buf_append = bw.acc, bw.nbits, bw.buf.append

            for y in range(h):
                row_u = u_rows[y]
                row_abs = res_abs[y]
                prev_abs = res_abs[y - 1] if y > 0 else None
                for x in range(w):
                    rw = row_abs[x - 1] if x > 0 else 0
                    if prev_abs is not None:
                        rn = prev_abs[x]
                        rnw = prev_abs[x - 1] if x > 0 else 0
                    else:
                        rn = 0
                        rnw = 0
                    act = rw + rn + rnw
                    if act == 0:
                        ctx = 0
                    elif act <= 12:
                        ctx = 1
                    elif act <= 48:
                        ctx = 2
                    else:
                        ctx = 3

                    k = 0
                    if regra_opt:
                        lhs = n_ctx[ctx] << 1
                        rhs = a_ctx[ctx]
                    else:
                        lhs = n_ctx[ctx] << 2
                        rhs = 3 * a_ctx[ctx]
                    while (lhs << k) < rhs and k < K_MAX:
                        k += 1

                    u = row_u[x]
                    acc, nbits = _escrever_simbolo_gr_inline(
                        acc, nbits, buf_append, u, k, nbits_esc
                    )

                    a_ctx[ctx] += u
                    n_ctx[ctx] += 1
                    if n_ctx[ctx] >= CTX_RESET:
                        a_ctx[ctx] >>= 1
                        n_ctx[ctx] >>= 1

            bw.acc, bw.nbits = acc, nbits
        else:
            raise ValueError(f"Codificador desconhecido: {codificador}")

    pad_bits = bw.align_to_byte()
    bytes_tic3 = header + bytes(bw.buf)
    bytes_auxiliares = (bits_auxiliares + 7) // 8
    return bytes_tic3, bytes_auxiliares, pad_bits


def descodificar_tic3(data: bytes) -> np.ndarray:
    if len(data) < TIC3_HEADER_SIZE:
        raise ValueError("Dados TIC3 truncados (inferiores a 13 bytes).")

    magic, version, h, w, c, color_id, pred_id, ent_id = struct.unpack(
        TIC3_HEADER_FMT, data[:TIC3_HEADER_SIZE]
    )
    if magic != TIC3_MAGIC or version != TIC3_VERSION:
        raise ValueError(f"Cabeçalho TIC3 inválido: magic={magic!r}, versao={version}.")

    transformada = TRANSFORMADAS[color_id]
    codificador = CODIFICADORES[ent_id]

    br = BitReader(data, offset=TIC3_HEADER_SIZE)
    blk_size = br.read_bits(8) if codificador == "GR_BLOCOS" else TAMANHO_BLOCO

    planos_rec = np.empty((h, w, c), dtype=np.int32)
    total_px = h * w

    for ch in range(c):
        lo, hi = limites_canal(transformada, ch)
        nbits_esc = bits_escape_canal(transformada, ch)
        plane = [0] * total_px
        read_gr = br.read_gr

        if codificador == "GR_GLOBAL":
            k_opt = br.read_bits(8)
            for y in range(h):
                base_idx = y * w
                for x in range(w):
                    p = _prever_pixel_escalar(plane, y, x, w, pred_id, lo, hi)
                    u = read_gr(k_opt, nbits_esc)
                    r = (u >> 1) if (u & 1) == 0 else -((u + 1) >> 1)
                    plane[base_idx + x] = p + r

        elif codificador == "GR_BLOCOS":
            nby = (h + blk_size - 1) // blk_size
            nbx = (w + blk_size - 1) // blk_size
            k_table = [br.read_bits(4) for _ in range(nby * nbx)]
            for y in range(h):
                base_idx = y * w
                row_base = (y // blk_size) * nbx
                for x in range(w):
                    k_blk = k_table[row_base + (x // blk_size)]
                    p = _prever_pixel_escalar(plane, y, x, w, pred_id, lo, hi)
                    u = read_gr(k_blk, nbits_esc)
                    r = (u >> 1) if (u & 1) == 0 else -((u + 1) >> 1)
                    plane[base_idx + x] = p + r

        elif codificador in ("GR_CONTEXTO", "GR_CONTEXTO_OPT"):
            regra_opt = codificador == "GR_CONTEXTO_OPT"
            a_ctx = [2, 8, 24, 64]
            n_ctx = [1, 1, 1, 1]
            res_abs = [0] * total_px
            for y in range(h):
                base_idx = y * w
                prev_row = base_idx - w if y > 0 else -1
                for x in range(w):
                    idx = base_idx + x
                    rw = res_abs[idx - 1] if x > 0 else 0
                    if prev_row >= 0:
                        rn = res_abs[prev_row + x]
                        rnw = res_abs[prev_row + x - 1] if x > 0 else 0
                    else:
                        rn = 0
                        rnw = 0
                    act = rw + rn + rnw
                    if act == 0:
                        ctx = 0
                    elif act <= 12:
                        ctx = 1
                    elif act <= 48:
                        ctx = 2
                    else:
                        ctx = 3

                    k = 0
                    if regra_opt:
                        lhs = n_ctx[ctx] << 1
                        rhs = a_ctx[ctx]
                    else:
                        lhs = n_ctx[ctx] << 2
                        rhs = 3 * a_ctx[ctx]
                    while (lhs << k) < rhs and k < K_MAX:
                        k += 1

                    p = _prever_pixel_escalar(plane, y, x, w, pred_id, lo, hi)
                    u = read_gr(k, nbits_esc)
                    r = (u >> 1) if (u & 1) == 0 else -((u + 1) >> 1)
                    plane[idx] = p + r
                    res_abs[idx] = r if r >= 0 else -r

                    a_ctx[ctx] += u
                    n_ctx[ctx] += 1
                    if n_ctx[ctx] >= CTX_RESET:
                        a_ctx[ctx] >>= 1
                        n_ctx[ctx] >>= 1
        else:
            raise ValueError(f"Codificador desconhecido: {codificador}")

        planos_rec[:, :, ch] = np.array(plane, dtype=np.int32).reshape((h, w))

    return reverter_transformada(planos_rec, transformada)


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
            arr = np.asarray(im_norm, dtype=np.uint8)[:, :, None]
        elif im.mode == "RGB":
            im_norm = im.copy()
            arr = np.asarray(im_norm, dtype=np.uint8)
        else:
            if im.mode in ("RGBA", "CMYK", "P", "LA"):
                print(
                    f"[AVISO] '{caminho.name}' tem modo '{im.mode}'; convertido para 'RGB' (8-bit).",
                    file=sys.stderr,
                )
            im_norm = im.convert("RGB")
            arr = np.asarray(im_norm, dtype=np.uint8)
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
) -> Tuple[str, int, int, int, float, List[dict], int]:
    """Avalia uma imagem completa em todos os combos da suite + codecs padrão."""
    caminho = Path(caminho_str)
    t_img0 = time.perf_counter()
    img, img_pil = ler_imagem_uint8(caminho)
    h, w, c = img.shape
    bytes_originais = h * w * c

    registos: List[dict] = []
    falhas = 0

    for chave, _, tr_cfg, pr, cod, grupo in suite:
        tr = "RGB" if c == 1 else tr_cfg
        combo_str = f"{tr}+{pr}+{cod}"
        t0 = time.perf_counter()
        bytes_tic3, bytes_aux, pad_bits = codificar_tic3(img, tr, pr, cod)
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
        registos.append({
            "imagem": caminho.name,
            "largura": w,
            "altura": h,
            "canais": c,
            "chave": chave,
            "grupo": grupo,
            "pipeline_combo": combo_str,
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
    """Calcula Wilcoxon pareado evitando exceção quando todas as diferenças são zero ou n < 2."""
    if not HAS_SCIPY or len(a) != len(b) or len(a) < 2:
        return float("nan"), float("nan")
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    diff = arr_a - arr_b
    if np.allclose(diff, 0.0):
        return 0.0, 1.0
    stat, pval = wilcoxon(arr_a, arr_b)
    return float(stat), float(pval)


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


def gerar_graficos_ieee(
    por_chave: Dict[str, Dict[str, float]],
    suite: Tuple[Tuple[str, str, str, str, str, str], ...],
    pasta_saida: Path,
    conjunto: str,
) -> List[Path]:
    if not HAS_MATPLOTLIB:
        print("[AVISO] matplotlib não instalado; gráficos ignorados.", file=sys.stderr)
        return []

    plt.rcParams.update({"font.size": 9.3, "axes.titlesize": 10.5, "axes.labelsize": 10})
    nome_conj = conjunto.upper()
    guardados: List[Path] = []

    # Cores por papel
    cor_grupo = {
        "vencedora": "#2b6cb0",
        "baseline":  "#6b46c1",
        "abl_cor":   "#dd6b20",
        "abl_pred":  "#d69e2e",
        "abl_cod":   "#718096",
    }
    cor_std = {
        "STD_PNG":      "#319795",
        "STD_JPEG2000": "#2c7a7b",
        "STD_WEBP":     "#234e52",
    }

    # --- Figura 1: Vencedora vs Baselines vs Codecs Padrão ---
    chaves_f1 = [VENC_KEY, P4_ORIG_KEY, P4_OPT_KEY]
    rotulos_f1 = {
        VENC_KEY:    "Vencedora\nRCT+Avg\n+GR_BLOCOS",
        P4_ORIG_KEY: "P4 (orig)\nRGB+GAP\n+CTX(0.75)",
        P4_OPT_KEY:  "P4* (0.50)\nRGB+GAP\n+CTX(0.50)",
    }
    itens_f1 = []
    for k in chaves_f1:
        if k in por_chave and por_chave[k]:
            c = cor_grupo["vencedora"] if k == VENC_KEY else (
                cor_grupo["baseline"] if k == P4_ORIG_KEY else "#805ad5"
            )
            itens_f1.append((list(por_chave[k].values()), rotulos_f1[k], c))
    n_nossas = len(itens_f1)
    for k in ("STD_PNG", "STD_JPEG2000", "STD_WEBP"):
        if k in por_chave and por_chave[k]:
            itens_f1.append((list(por_chave[k].values()), CODEC_LABELS[k], cor_std[k]))

    if itens_f1:
        fig1, ax1 = plt.subplots(figsize=(max(7.6, 1.35 * len(itens_f1)), 4.6))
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
        ax1.set_xticklabels([x[1] for x in itens_f1], fontsize=8.4)
        ax1.set_ylabel("Taxa Efetiva Real (bits/canal)")
        ax1.set_title(
            f"Pipeline Vencedora vs. Baseline P4 e Codecs Padrão — TIC3 ({nome_conj})",
            fontweight="bold",
        )
        ax1.grid(axis="y", linestyle=":", alpha=0.75)
        fig1.tight_layout()
        p1 = pasta_saida / f"fig_test_vencedora_vs_codecs_{conjunto}.png"
        fig1.savefig(p1, dpi=300)
        plt.close(fig1)
        guardados.append(p1)

    # --- Figura 2: Estudo de Ablação da Vencedora ---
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
            label=f"Mediana vencedora ({med_venc:.3f} bpc)",
        )
        ax2.set_xticks(range(1, len(itens_f2) + 1))
        ax2.set_xticklabels([x[1] for x in itens_f2], fontsize=8.1)
        ax2.set_ylabel("Taxa Efetiva Real (bits/canal)")
        ax2.set_title(
            f"Estudo de Ablação da Vencedora (RCT+AVERAGE+GR_BLOCOS) — TIC3 ({nome_conj})",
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
    gerar_graficos: bool,
) -> int:
    suite = SUITES[modo]
    pasta_saida.mkdir(parents=True, exist_ok=True)
    csv_parcial = pasta_saida / f"avaliacao_final_parcial_{conjunto}_{modo}.csv"
    if csv_parcial.exists():
        csv_parcial.unlink()

    print(
        f"A iniciar avaliação final TIC3 ({conjunto}, modo={modo}): "
        f"{len(caminhos)} imagem(ns) × {len(suite)} pipelines"
        f"{' + codecs padrão (PNG/JPEG2000/WebP)' if incluir_codecs_std else ''} "
        f"| workers={workers}"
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

        # Guarda logo em disco para nunca perder trabalho em quedas de energia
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
        v_txt = f"{bpc_map[VENC_KEY]:.4f}" if VENC_KEY in bpc_map else "N/D"
        p4_txt = f"{bpc_map[P4_ORIG_KEY]:.4f}" if P4_ORIG_KEY in bpc_map else "N/D"
        p4o_txt = f"{bpc_map[P4_OPT_KEY]:.4f}" if P4_OPT_KEY in bpc_map else "N/D"
        std_txts = []
        for sk, sn in (("STD_PNG", "PNG"), ("STD_JPEG2000", "JP2"), ("STD_WEBP", "WebP")):
            if sk in bpc_map:
                std_txts.append(f"{sn}:{bpc_map[sk]:.3f}")
        std_str = (" | " + " ".join(std_txts)) if std_txts else ""
        status = "OK" if falhas == 0 else f"FALHA({falhas})"
        print(
            f"  [{concluidas:>2}/{len(caminhos)}] {nome} ({w}×{h}×{c}) | "
            f"Venc:{v_txt} | P4:{p4_txt} | P4*:{p4o_txt}{std_str} | {t_img:.1f}s [{status}]",
            flush=True,
        )

    if workers <= 1 or len(caminhos) <= 1:
        for p in caminhos:
            processar_resultado(avaliar_uma_imagem(str(p), suite, incluir_codecs_std))
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [
                ex.submit(avaliar_uma_imagem, str(p), suite, incluir_codecs_std)
                for p in caminhos
            ]
            for fut in as_completed(futs):
                processar_resultado(fut.result())

    # Ordena registos de forma determinística
    ordem_chave = {s[0]: i for i, s in enumerate(suite)}
    ordem_chave["STD_PNG"] = len(suite)
    ordem_chave["STD_JPEG2000"] = len(suite) + 1
    ordem_chave["STD_WEBP"] = len(suite) + 2
    todos_registos.sort(key=lambda r: (ordem_img.get(r["imagem"], 9999), ordem_chave.get(r["chave"], 999)))

    # Indexa bpc por chave -> {imagem: bpc}
    por_chave_bpc: Dict[str, Dict[str, float]] = {}
    por_chave_regs: Dict[str, List[dict]] = {}
    for r in todos_registos:
        por_chave_bpc.setdefault(r["chave"], {})[r["imagem"]] = r["bpc"]
        por_chave_regs.setdefault(r["chave"], []).append(r)

    # Calcula deltas pareados contra a vencedora e contra a P4 original
    venc_map = por_chave_bpc.get(VENC_KEY, {})
    p4_map = por_chave_bpc.get(P4_ORIG_KEY, {})
    for r in todos_registos:
        im = r["imagem"]
        r["delta_vs_vencedora"] = round(r["bpc"] - venc_map[im], 6) if im in venc_map else ""
        r["delta_vs_p4_orig"] = round(r["bpc"] - p4_map[im], 6) if im in p4_map else ""

    # Prepara lista de chaves presentes pela ordem lógica
    chaves_presentes = [k for k in sorted(por_chave_regs.keys(), key=lambda x: ordem_chave.get(x, 999))]

    # Testes estatísticos contra a vencedora (Friedman nas TIC3 + Wilcoxon Holm-Bonferroni)
    chaves_tic3 = [s[0] for s in suite if s[0] in por_chave_bpc and len(por_chave_bpc[s[0]]) == len(caminhos)]
    friedman_txt = "N/D"
    if HAS_SCIPY and len(chaves_tic3) >= 3 and len(caminhos) >= 2:
        nomes_comuns = [p.name for p in caminhos]
        amostras_f = [[por_chave_bpc[k][n] for n in nomes_comuns] for k in chaves_tic3]
        try:
            st_f, pv_f = friedmanchisquare(*amostras_f)
            friedman_txt = f"Chi2 = {st_f:.4f}, p = {pv_f:.4e} (k={len(chaves_tic3)}, n={len(caminhos)})"
        except Exception as e:
            friedman_txt = f"indisponível ({e})"

    # Wilcoxon pareado (vencedora vs todas as outras presentes com imagens em comum)
    outras_chaves = [k for k in chaves_presentes if k != VENC_KEY]
    w_stats: Dict[str, float] = {}
    p_raw_map: Dict[str, float] = {}
    p_adj_map: Dict[str, float] = {}
    p_raw_list: List[float] = []
    valid_other_keys: List[str] = []
    for k in outras_chaves:
        comuns = [p.name for p in caminhos if p.name in venc_map and p.name in por_chave_bpc[k]]
        if len(comuns) >= 2 and HAS_SCIPY:
            a = [venc_map[n] for n in comuns]
            b = [por_chave_bpc[k][n] for n in comuns]
            st_w, pv_w = _wilcoxon_seguro(a, b)
            w_stats[k] = st_w
            p_raw_map[k] = pv_w
            if not math.isnan(pv_w):
                p_raw_list.append(pv_w)
                valid_other_keys.append(k)
    if p_raw_list:
        for k, pa in zip(valid_other_keys, holm_bonferroni(p_raw_list)):
            p_adj_map[k] = pa

    # Resumo por pipeline/codec
    med_venc_global = statistics.median(venc_map.values()) if venc_map else float("nan")
    resumo_linhas: List[dict] = []
    for k in chaves_presentes:
        grp = por_chave_regs[k]
        bpcs = [g["bpc"] for g in grp]
        med = statistics.median(bpcs)
        q1 = _quantil(bpcs, 0.25)
        q3 = _quantil(bpcs, 0.75)
        dp = statistics.stdev(bpcs) if len(bpcs) > 1 else 0.0
        deltas_v = [g["delta_vs_vencedora"] for g in grp if isinstance(g["delta_vs_vencedora"], (int, float))]
        vitorias_v = sum(1 for d in deltas_v if d > 0) if k != VENC_KEY else len(grp)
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
            "delta_pareado_med_vs_venc": round(statistics.median(deltas_v), 6) if (k != VENC_KEY and deltas_v) else (0.0 if k == VENC_KEY else ""),
            "venc_ganha_n": vitorias_v if k != VENC_KEY else "-",
            "wilcoxon_W_vs_venc": round(w_stats[k], 4) if k in w_stats and not math.isnan(w_stats[k]) else "",
            "p_raw_vs_venc": f"{p_raw_map[k]:.4e}" if k in p_raw_map and not math.isnan(p_raw_map[k]) else "",
            "p_adj_holm_vs_venc": f"{p_adj_map[k]:.4e}" if k in p_adj_map else "",
            "tempo_enc_med_s": round(t_enc_med, 4),
            "tempo_dec_med_s": round(t_dec_med, 4),
            "lossless_100pct": all(g["lossless_ok"] for g in grp),
        })

    # Guarda CSVs finais
    csv_det = pasta_saida / f"avaliacao_final_detalhado_{conjunto}_{modo}.csv"
    csv_res = pasta_saida / f"avaliacao_final_resumo_{conjunto}_{modo}.csv"
    escrever_csv(csv_det, list(todos_registos[0].keys()), todos_registos)
    escrever_csv(csv_res, list(resumo_linhas[0].keys()), resumo_linhas)

    # Tabela principal no terminal
    t_rows = []
    for r in resumo_linhas:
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
        f"AVALIAÇÃO FINAL TIC3 — {conjunto.upper()} (modo={modo}, referência: {VENC_KEY})",
        ["Pipeline / Codec", "Q1", "Mediana", "Q3", "IQR", "Média ± DP", "Δ vs Venc", "p_adj Holm", "Enc/Dec(s)", "MSE=0"],
        t_rows,
    )

    print(f"\n[TESTE DE FRIEDMAN — pipelines TIC3] {friedman_txt}")
    if venc_map and p4_map:
        tot_orig = sum(g["bytes_originais"] for g in por_chave_regs[VENC_KEY])
        tot_venc = sum(g["bytes_reais"] for g in por_chave_regs[VENC_KEY])
        tot_p4 = sum(g["bytes_reais"] for g in por_chave_regs[P4_ORIG_KEY])
        poup_pct = (1.0 - tot_venc / tot_p4) * 100.0 if tot_p4 > 0 else 0.0
        print(
            f"[POUPANÇA REAL VS P4 ORIG] Vencedora: {tot_venc:,} B ({tot_orig / tot_venc:.3f}×) | "
            f"P4 orig: {tot_p4:,} B ({tot_orig / tot_p4:.3f}×) | "
            f"Poupança: {tot_p4 - tot_venc:,} B ({poup_pct:+.2f}%)"
        )
    if venc_map and P4_OPT_KEY in por_chave_bpc:
        tot_orig = sum(g["bytes_originais"] for g in por_chave_regs[VENC_KEY])
        tot_venc = sum(g["bytes_reais"] for g in por_chave_regs[VENC_KEY])
        tot_p4o = sum(g["bytes_reais"] for g in por_chave_regs[P4_OPT_KEY])
        poup_pct = (1.0 - tot_venc / tot_p4o) * 100.0 if tot_p4o > 0 else 0.0
        print(
            f"[POUPANÇA REAL VS P4* 0.50] Vencedora: {tot_venc:,} B | "
            f"P4* (0.50): {tot_p4o:,} B ({tot_orig / tot_p4o:.3f}×) | "
            f"Poupança: {tot_p4o - tot_venc:,} B ({poup_pct:+.2f}%)"
        )

    # Gráficos
    figs: List[Path] = []
    if gerar_graficos:
        figs = gerar_graficos_ieee(por_chave_bpc, suite, pasta_saida, conjunto)

    n_tic3 = sum(1 for r in todos_registos if r["grupo"] != "codec_std")
    t_total = time.perf_counter() - t_inicio
    print(f"\nValidação bit-a-bit (MSE = 0) TIC3: {n_tic3 - falhas_totais}/{n_tic3} OK.")
    print(f"Tempo total: {t_total:.1f}s ({t_total / 60.0:.1f} min)")
    print(f"Ficheiros guardados em: {pasta_saida}")
    print(f"  - {csv_det.name}")
    print(f"  - {csv_res.name}")
    for fg in figs:
        print(f"  - {fg.name}")
    if not HAS_SCIPY:
        print("[AVISO] scipy não está instalado; testes Friedman/Wilcoxon ignorados.", file=sys.stderr)

    # Remove parcial se tudo terminou limpo
    if csv_parcial.exists():
        csv_parcial.unlink()

    return 0 if falhas_totais == 0 else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Avaliação final congelada no conjunto test: vencedora (RCT+AVERAGE+GR_BLOCOS) "
            "vs. baseline P4 (0.75·μ e 0.50·μ), ablações e codecs padrão (PNG/JPEG 2000/WebP)."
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
        help="completo (9 combos), rapido (6 combos) ou minimo (3 combos).",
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
    # Evita UnicodeEncodeError em consolas Windows cp1252/cp850 (Δ, ×, ±, —, μ)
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
        gerar_graficos=not args.sem_graficos,
    )


if __name__ == "__main__":
    raise SystemExit(main())
