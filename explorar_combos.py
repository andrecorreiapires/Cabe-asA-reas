#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
explorar_combos.py — Exploração exaustiva de pipelines lossless (formato TIC3).

Script independente para avaliar sistematicamente 15 combinações de:
  - Transformadas de cor (3): RGB, SG (Subtract Green), RCT (Reversible Color Transform)
  - Preditores espaciais causais (5): GAP, AVERAGE, MED, PAETH, SUB
  - Codificadores entrópicos Golomb-Rice (3): GR_GLOBAL, GR_BLOCOS (32×32), GR_CONTEXTO
Total: 45 combinações por imagem.

Funcionalidades:
  - Codificação binária real em formato TIC3 (cabeçalho de 13 bytes em big-endian,
    tabelas auxiliares reais e padding de alinhamento ao byte).
  - Descodificação completa e validação bit-a-bit (MSE = 0) para cada combinação.
  - Respeito pela divisão definida em `divisao_dataset.json` (chaves `dev` e `test`),
    usando `dev` por omissão para evitar data leakage na seleção de pipelines.
  - Comparação automática contra a baseline P4 (RGB + GAP + GR_CONTEXTO).
  - Exportação de CSVs detalhados, resumo estatístico, melhores combos por imagem
    e heatmaps 3×5 de medianas de bpc prontos para relatório IEEE.

Dependências: numpy, pillow, matplotlib (opcional para heatmaps).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


# ==============================================================================
# Configuração por omissão (caminhos relativos ao ficheiro para portabilidade)
# ==============================================================================

BASE_DIR = Path(__file__).resolve().parent
PASTA_IMAGENS = BASE_DIR / "Folder das imagens"
FICHEIRO_DIVISAO = BASE_DIR / "divisao_dataset.json"
PASTA_SAIDA = BASE_DIR / "resultados_combos"

EXTENSOES_SUPORTADAS = (".tiff", ".tif", ".png", ".bmp")

# Formato TIC3 (13 bytes, big-endian):
#   magic (4s) | versao (B) | altura (H) | largura (H) | canais (B) |
#   color_id (B) | pred_id (B) | ent_id (B)
TIC3_MAGIC = b"TIC3"
TIC3_VERSION = 3
TIC3_HEADER_FMT = ">4sBHHBBBB"
TIC3_HEADER_SIZE = struct.calcsize(TIC3_HEADER_FMT)  # 13 bytes

TRANSFORMADAS: Tuple[str, ...] = ("RGB", "SG", "RCT")
PREDITORES: Tuple[str, ...] = ("GAP", "AVERAGE", "MED", "PAETH", "SUB")
CODIFICADORES: Tuple[str, ...] = ("GR_GLOBAL", "GR_BLOCOS", "GR_CONTEXTO")

COLOR_ID = {nome: i for i, nome in enumerate(TRANSFORMADAS)}
PRED_ID = {nome: i for i, nome in enumerate(PREDITORES)}
ENT_ID = {nome: i for i, nome in enumerate(CODIFICADORES)}

# Parâmetros de Golomb-Rice
TAMANHO_BLOCO = 32
K_MAX = 10          # k em [0, 10] (cabe em 4 bits -> 0..10)
ESCAPE_Q = 31       # Limiar de escape para limitar o pior caso do código unário
CTX_RESET = 64      # Período de adaptação/esquecimento (estilo JPEG-LS)
ABREV_COD = {
    "GR_GLOBAL": "GLB",
    "GR_BLOCOS": "BLK",
    "GR_CONTEXTO": "CTX",
}

BASELINE_COMBO = ("RGB", "GAP", "GR_CONTEXTO")  # P4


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
        """Alinha ao próximo byte com zeros; devolve nº de bits de padding."""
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
        """Descodifica um símbolo Golomb-Rice com escape em ESCAPE_Q."""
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
    """Devolve (min_val, max_val) válidos para cada plano após a transformada."""
    if transformada == "RGB":
        return 0, 255
    if transformada == "SG":
        # (R - G, G, B - G) em aritmética inteira exata (sem wrap-around)
        return (0, 255) if canal == 1 else (-255, 255)
    if transformada == "RCT":
        # JPEG 2000 RCT: (Y, Cb = B - G, Cr = R - G)
        return (0, 255) if canal == 0 else (-255, 255)
    raise ValueError(f"Transformada desconhecida: {transformada}")


def bits_escape_canal(transformada: str, canal: int) -> int:
    """Nº de bits para codificar o máximo valor ZigZag(r) em modo escape."""
    lo, hi = limites_canal(transformada, canal)
    max_r = hi - lo  # 255 -> u_max=510 (9 bits); 510 -> u_max=1020 (10 bits)
    return (2 * max_r).bit_length()


def aplicar_transformada(img: np.ndarray, transformada: str) -> np.ndarray:
    """Converte imagem uint8 (H, W, C) para planos inteiros exatos int32 (H, W, C)."""
    x = img.astype(np.int32)
    c = x.shape[2]
    if c == 1 or transformada == "RGB":
        return x
    if c != 3:
        raise ValueError(f"Transformada '{transformada}' requer 3 canais RGB (recebeu {c}).")

    r = x[:, :, 0]
    g = x[:, :, 1]
    b = x[:, :, 2]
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
    """Inverte exatamente a transformada de cor e devolve uint8 (H, W, C)."""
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
# Preditores espaciais causais 2D (encoder vetorizado + decoder causal exato)
# ==============================================================================

def prever_plano_vetorizado(plane: np.ndarray, preditor: str, lo: int, hi: int) -> np.ndarray:
    """Calcula a matriz de previsões causais (int32) de todo o plano de forma vetorizada."""
    h, w = plane.shape
    p = np.zeros((h, w), dtype=np.int32)

    # Fronteira causal: linha 0 usa esquerda (W), coluna 0 usa topo (N)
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
        # Vizinhança causal de 7 píxeis (CALIC)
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
                            np.where(
                                diff < -8, (3 * base + b) >> 2,
                                base
                            )
                        )
                    )
                )
            )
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
    """Previsão causal escalar idêntica à versão vetorizada (usada no decoder)."""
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
        if a < b:
            mn, mx = a, b
        else:
            mn, mx = b, a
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
# Codificação / descodificação ZigZag + Golomb-Rice
# ==============================================================================

def _zigzag_vetorizado(res: np.ndarray) -> np.ndarray:
    return np.where(res >= 0, res << 1, ((-res) << 1) - 1).astype(np.int32)


def _melhor_k_vetorizado(u: np.ndarray, nbits_esc: int) -> int:
    """Encontra o parâmetro k em [0, K_MAX] que minimiza exatamente os bits emitidos."""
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
    """Codifica uma lista de símbolos não-negativos u com parâmetro Golomb-Rice fixo k."""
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
    """Versão unitária usada no codificador adaptativo por contexto."""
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
# Codificação / Descodificação TIC3 completa
# ==============================================================================

def codificar_tic3(
    img: np.ndarray,
    transformada: str,
    preditor: str,
    codificador: str,
) -> Tuple[bytes, int, int]:
    """
    Codifica imagem uint8 (H, W, C) no formato binário real TIC3.

    Devolve: (bytes_tic3, bytes_auxiliares, bits_padding)
      - bytes_tic3 inclui cabeçalho TIC3 (13 bytes), tabelas auxiliares, dados e padding.
      - bytes_auxiliares indica os bytes de metadados entrópicos (k global / tabela de blocos).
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
                    blk = u_arr[y0:y1, x0:x1]
                    k_table.append(_melhor_k_vetorizado(blk, nbits_esc))

            # Empacota tabela de k_blk em nibbles (4 bits por bloco)
            for k_blk in k_table:
                bw.write_bits(k_blk, 4)
            bits_auxiliares += 4 * len(k_table)

            # Escreve símbolos em ordem raster (causal para o GAP)
            acc = bw.acc
            nbits = bw.nbits
            buf_append = bw.buf.append
            u_rows = u_arr.tolist()
            for y in range(h):
                row_u = u_rows[y]
                row_base = (y // TAMANHO_BLOCO) * nbx
                for x in range(w):
                    k_blk = k_table[row_base + (x // TAMANHO_BLOCO)]
                    acc, nbits = _escrever_simbolo_gr_inline(
                        acc, nbits, buf_append, row_u[x], k_blk, nbits_esc
                    )
            bw.acc = acc
            bw.nbits = nbits

        elif codificador == "GR_CONTEXTO":
            # 4 contextos causais baseados na atividade local dos resíduos anteriores:
            #   0: plana (act == 0), 1: suave (1..12), 2: textura (13..48), 3: aresta (>48)
            a_ctx = [2, 8, 24, 64]
            n_ctx = [1, 1, 1, 1]
            res_abs = np.abs(res).tolist()
            u_rows = u_arr.tolist()

            acc = bw.acc
            nbits = bw.nbits
            buf_append = bw.buf.append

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

            bw.acc = acc
            bw.nbits = nbits
        else:
            raise ValueError(f"Codificador desconhecido: {codificador}")

    pad_bits = bw.align_to_byte()
    bytes_tic3 = header + bytes(bw.buf)
    bytes_auxiliares = (bits_auxiliares + 7) // 8
    return bytes_tic3, bytes_auxiliares, pad_bits


def descodificar_tic3(data: bytes) -> np.ndarray:
    """Descodifica um ficheiro binário TIC3 e devolve imagem uint8 (H, W, C)."""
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

        elif codificador == "GR_CONTEXTO":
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
# Gestão do dataset e leitura de imagens
# ==============================================================================

def carregar_lista_imagens(
    pasta_imagens: Path,
    ficheiro_divisao: Optional[Path],
    conjunto: str,
) -> List[Path]:
    """Carrega a lista de caminhos de imagem respeitando divisao_dataset.json."""
    if not pasta_imagens.exists():
        raise FileNotFoundError(
            f"Pasta de imagens não encontrada: {pasta_imagens}\n"
            f"Ajusta PASTA_IMAGENS ou passa --pasta <caminho>."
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
                f"[AVISO] {len(em_falta)} ficheiro(s) referenciados em '{conjunto}' "
                f"não encontrados em {pasta_imagens}: {em_falta[:5]}",
                file=sys.stderr,
            )
        if not caminhos:
            raise FileNotFoundError(f"Nenhuma imagem válida encontrada para o conjunto '{conjunto}'.")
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


def ler_imagem_uint8(caminho: Path) -> np.ndarray:
    """Lê uma imagem TIFF/PNG/BMP garantindo array uint8 (H, W, C) com C em {1, 3}."""
    with Image.open(caminho) as im:
        if im.mode == "L":
            arr = np.asarray(im, dtype=np.uint8)[:, :, None]
        elif im.mode == "RGB":
            arr = np.asarray(im, dtype=np.uint8)
        elif im.mode in ("RGBA", "CMYK", "P", "LA"):
            print(
                f"[AVISO] '{caminho.name}' tem modo '{im.mode}'; convertido para 'RGB' (8-bit).",
                file=sys.stderr,
            )
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        else:
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    if arr.shape[0] > 65535 or arr.shape[1] > 65535:
        raise ValueError(f"Dimensão excede limite uint16 do cabeçalho TIC3: {arr.shape}")
    return np.ascontiguousarray(arr)


# ==============================================================================
# Estatísticas, CSVs, tabelas e heatmaps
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


def gerar_heatmaps(
    resumo_map: Dict[Tuple[str, str, str], dict],
    caminho_png_triplo: Path,
    caminho_png_melhor: Path,
    conjunto: str,
) -> None:
    """Gera heatmap 3×5 comparativo por codificador e heatmap 3×5 do melhor codificador."""
    if not HAS_MATPLOTLIB:
        print("[AVISO] matplotlib não está instalado; heatmaps ignorados.", file=sys.stderr)
        return

    n_rows = len(TRANSFORMADAS)
    n_cols = len(PREDITORES)

    # 1) Painel 1×3 de heatmaps 3×5 (um por codificador entrópico, escala partilhada)
    matrizes: List[np.ndarray] = []
    for cod in CODIFICADORES:
        m = np.full((n_rows, n_cols), np.nan, dtype=float)
        for i, tr in enumerate(TRANSFORMADAS):
            for j, pr in enumerate(PREDITORES):
                info = resumo_map.get((tr, pr, cod))
                if info is not None:
                    m[i, j] = info["mediana_bpc"]
        matrizes.append(m)

    valores_validos = [v for m in matrizes for v in m.ravel() if not math.isnan(v)]
    if not valores_validos:
        return
    vmin, vmax = min(valores_validos), max(valores_validos)
    mid = (vmin + vmax) / 2.0

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), sharey=True)
    im = None
    for ax, cod, mat in zip(axes, CODIFICADORES, matrizes):
        im = ax.imshow(mat, cmap="viridis_r", vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(n_cols))
        ax.set_xticklabels(PREDITORES, fontsize=9, fontweight="bold")
        ax.set_yticks(range(n_rows))
        ax.set_yticklabels(TRANSFORMADAS, fontsize=10, fontweight="bold")
        ax.set_title(cod, fontsize=11, fontweight="bold", pad=10)

        for i in range(n_rows):
            for j in range(n_cols):
                val = mat[i, j]
                if math.isnan(val):
                    txt = "—"
                    cor_txt = "black"
                else:
                    txt = f"{val:.3f}"
                    cor_txt = "white" if val > mid else "#111111"
                ax.text(
                    j, i, txt,
                    ha="center", va="center",
                    fontsize=9, fontweight="bold", color=cor_txt,
                )

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.88, pad=0.025)
    cbar.set_label("Mediana (bpc — menor é melhor)", fontsize=10)
    fig.suptitle(
        f"Exploração Exaustiva TIC3 — Medianas de bpc por Transformada × Preditor ({conjunto})",
        fontsize=13, fontweight="bold", y=1.02,
    )
    fig.savefig(caminho_png_triplo, dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 2) Heatmap único 3×5 com o melhor codificador entrópico em cada célula
    mat_best = np.full((n_rows, n_cols), np.nan, dtype=float)
    labels_best = [["" for _ in range(n_cols)] for _ in range(n_rows)]
    for i, tr in enumerate(TRANSFORMADAS):
        for j, pr in enumerate(PREDITORES):
            candidatos = [
                (resumo_map[(tr, pr, cod)]["mediana_bpc"], cod)
                for cod in CODIFICADORES
                if (tr, pr, cod) in resumo_map
            ]
            if candidatos:
                best_bpc, best_cod = min(candidatos, key=lambda x: x[0])
                mat_best[i, j] = best_bpc
                labels_best[i][j] = f"{best_bpc:.3f}\n({ABREV_COD[best_cod]})"

    vals_b = [v for v in mat_best.ravel() if not math.isnan(v)]
    vmin_b, vmax_b = min(vals_b), max(vals_b)
    mid_b = (vmin_b + vmax_b) / 2.0

    fig2, ax2 = plt.subplots(figsize=(7.6, 4.3))
    im2 = ax2.imshow(mat_best, cmap="viridis_r", vmin=vmin_b, vmax=vmax_b, aspect="auto")
    ax2.set_xticks(range(n_cols))
    ax2.set_xticklabels(PREDITORES, fontsize=10, fontweight="bold")
    ax2.set_yticks(range(n_rows))
    ax2.set_yticklabels(TRANSFORMADAS, fontsize=10, fontweight="bold")
    ax2.set_title(
        f"Melhor Codificador por Combo 3×5 — Mediana bpc ({conjunto})",
        fontsize=12, fontweight="bold", pad=12,
    )

    for i in range(n_rows):
        for j in range(n_cols):
            val = mat_best[i, j]
            if math.isnan(val):
                continue
            cor_txt = "white" if val > mid_b else "#111111"
            ax2.text(
                j, i, labels_best[i][j],
                ha="center", va="center",
                fontsize=9.5, fontweight="bold", color=cor_txt,
            )

    cbar2 = fig2.colorbar(im2, ax=ax2, shrink=0.92, pad=0.03)
    cbar2.set_label("Mediana (bpc — menor é melhor)", fontsize=10)
    fig2.tight_layout()
    fig2.savefig(caminho_png_melhor, dpi=220, bbox_inches="tight")
    plt.close(fig2)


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


# ==============================================================================
# Pipeline principal
# ==============================================================================

def executar_exploracao(
    caminhos: Sequence[Path],
    pasta_saida: Path,
    conjunto: str,
    gerar_graficos: bool = True,
) -> int:
    pasta_saida.mkdir(parents=True, exist_ok=True)
    registos: List[dict] = []
    melhores_por_imagem: List[dict] = []
    falhas_validacao = 0
    total_avaliacoes = 0

    print(
        f"A iniciar exploração exaustiva TIC3 ({conjunto}): "
        f"{len(caminhos)} imagem(ns) × até 45 combos."
    )
    t_inicio_global = time.perf_counter()

    for idx_img, caminho in enumerate(caminhos, start=1):
        img = ler_imagem_uint8(caminho)
        h, w, c = img.shape
        bytes_originais = h * w * c

        transformadas_img = ("RGB",) if c == 1 else TRANSFORMADAS
        resultados_img: List[dict] = []

        t_img0 = time.perf_counter()
        for tr in transformadas_img:
            for pr in PREDITORES:
                for cod in CODIFICADORES:
                    total_avaliacoes += 1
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
                        falhas_validacao += 1
                        print(
                            f"  [ERRO MSE!=0] {caminho.name} | {tr}+{pr}+{cod} -> MSE={mse:.6f}",
                            file=sys.stderr,
                        )

                    bytes_reais = len(bytes_tic3)
                    bpc = (bytes_reais * 8.0) / bytes_originais
                    racio = bytes_originais / bytes_reais if bytes_reais > 0 else 0.0
                    bytes_dados = bytes_reais - TIC3_HEADER_SIZE - bytes_aux

                    reg = {
                        "imagem": caminho.name,
                        "largura": w,
                        "altura": h,
                        "canais": c,
                        "transformada": tr,
                        "preditor": pr,
                        "codificador": cod,
                        "pipeline_combo": f"{tr}+{pr}+{cod}",
                        "bytes_originais": bytes_originais,
                        "bytes_cabecalho_tic3": TIC3_HEADER_SIZE,
                        "bytes_auxiliares": bytes_aux,
                        "bytes_payload_entropico": bytes_dados,
                        "bits_padding": pad_bits,
                        "bytes_reais": bytes_reais,
                        "bpc": round(bpc, 6),
                        "delta_vs_p4": 0.0,
                        "racio_compressao": round(racio, 4),
                        "mse": mse,
                        "lossless_ok": lossless_ok,
                        "tempo_enc_s": round(t_enc, 4),
                        "tempo_dec_s": round(t_dec, 4),
                    }
                    resultados_img.append(reg)

        p4_reg = next(
            (r for r in resultados_img if (r["transformada"], r["preditor"], r["codificador"]) == BASELINE_COMBO),
            None,
        )
        p4_bpc = p4_reg["bpc"] if p4_reg is not None else float("nan")
        for r in resultados_img:
            if not math.isnan(p4_bpc):
                r["delta_vs_p4"] = round(r["bpc"] - p4_bpc, 6)
            else:
                r["delta_vs_p4"] = ""

        melhor = min(resultados_img, key=lambda r: r["bpc"])
        poupanca = round(melhor["bpc"] - p4_bpc, 6) if not math.isnan(p4_bpc) else ""
        melhores_por_imagem.append({
            "imagem": caminho.name,
            "largura": w,
            "altura": h,
            "canais": c,
            "melhor_combo": melhor["pipeline_combo"],
            "melhor_transformada": melhor["transformada"],
            "melhor_preditor": melhor["preditor"],
            "melhor_codificador": melhor["codificador"],
            "melhor_bpc": melhor["bpc"],
            "melhor_bytes_reais": melhor["bytes_reais"],
            "p4_bpc": p4_bpc if not math.isnan(p4_bpc) else "",
            "delta_vs_p4": poupanca,
            "racio_melhor": melhor["racio_compressao"],
        })
        registos.extend(resultados_img)

        t_img = time.perf_counter() - t_img0
        p4_txt = f"{p4_bpc:.4f}" if not math.isnan(p4_bpc) else "N/D"
        delta_txt = f"{melhor['bpc'] - p4_bpc:+.4f}" if not math.isnan(p4_bpc) else "N/D"
        print(
            f"  [{idx_img:>2}/{len(caminhos)}] {caminho.name} ({w}×{h}×{c}) | "
            f"Melhor: {melhor['pipeline_combo']} ({melhor['bpc']:.4f} bpc) | "
            f"P4: {p4_txt} ({delta_txt}) | {t_img:.1f}s"
        )

    vitorias: Dict[Tuple[str, str, str], int] = {}
    for m in melhores_por_imagem:
        chave = (m["melhor_transformada"], m["melhor_preditor"], m["melhor_codificador"])
        vitorias[chave] = vitorias.get(chave, 0) + 1

    por_combo: Dict[Tuple[str, str, str], List[dict]] = {}
    for r in registos:
        chave = (r["transformada"], r["preditor"], r["codificador"])
        por_combo.setdefault(chave, []).append(r)

    p4_valores = [r["bpc"] for r in por_combo.get(BASELINE_COMBO, [])]
    p4_mediana_global = statistics.median(p4_valores) if p4_valores else float("nan")

    resumo_linhas: List[dict] = []
    resumo_map: Dict[Tuple[str, str, str], dict] = {}
    for chave, grp in por_combo.items():
        tr, pr, cod = chave
        bpcs = [g["bpc"] for g in grp]
        med = statistics.median(bpcs)
        q1 = _quantil(bpcs, 0.25)
        q3 = _quantil(bpcs, 0.75)
        dp = statistics.stdev(bpcs) if len(bpcs) > 1 else 0.0
        deltas = [g["delta_vs_p4"] for g in grp if isinstance(g["delta_vs_p4"], (int, float))]
        info = {
            "transformada": tr,
            "preditor": pr,
            "codificador": cod,
            "pipeline_combo": f"{tr}+{pr}+{cod}",
            "n_imagens": len(grp),
            "mediana_bpc": round(med, 6),
            "media_bpc": round(statistics.mean(bpcs), 6),
            "desvio_padrao_bpc": round(dp, 6),
            "q1_bpc": round(q1, 6),
            "q3_bpc": round(q3, 6),
            "iqr_bpc": round(q3 - q1, 6),
            "min_bpc": round(min(bpcs), 6),
            "max_bpc": round(max(bpcs), 6),
            "delta_mediana_vs_p4": round(med - p4_mediana_global, 6) if not math.isnan(p4_mediana_global) else "",
            "delta_pareado_mediana_vs_p4": round(statistics.median(deltas), 6) if deltas else "",
            "vitorias_melhor_img": vitorias.get(chave, 0),
            "tempo_enc_medio_s": round(statistics.mean(g["tempo_enc_s"] for g in grp), 4),
            "tempo_dec_medio_s": round(statistics.mean(g["tempo_dec_s"] for g in grp), 4),
            "lossless_100pct": all(g["lossless_ok"] for g in grp),
        }
        resumo_linhas.append(info)
        resumo_map[chave] = info

    resumo_linhas.sort(key=lambda r: r["mediana_bpc"])

    csv_detalhado = pasta_saida / f"exploracao_combos_detalhado_{conjunto}.csv"
    csv_resumo = pasta_saida / f"exploracao_combos_resumo_{conjunto}.csv"
    csv_melhores = pasta_saida / f"exploracao_combos_melhores_por_imagem_{conjunto}.csv"

    escrever_csv(csv_detalhado, list(registos[0].keys()), registos)
    escrever_csv(csv_resumo, list(resumo_linhas[0].keys()), resumo_linhas)
    escrever_csv(csv_melhores, list(melhores_por_imagem[0].keys()), melhores_por_imagem)

    png_triplo = pasta_saida / f"heatmap_combos_3x5_codificadores_{conjunto}.png"
    png_melhor = pasta_saida / f"heatmap_combos_3x5_melhor_{conjunto}.png"
    if gerar_graficos:
        gerar_heatmaps(resumo_map, png_triplo, png_melhor, conjunto)

    top_rows = []
    for pos, r in enumerate(resumo_linhas[:12], start=1):
        delta_s = (
            f"{r['delta_mediana_vs_p4']:+.4f}"
            if isinstance(r["delta_mediana_vs_p4"], (int, float))
            else "N/D"
        )
        top_rows.append([
            str(pos),
            r["pipeline_combo"],
            f"{r['mediana_bpc']:.4f}",
            f"{r['media_bpc']:.4f}",
            f"{r['iqr_bpc']:.4f}",
            delta_s,
            str(r["vitorias_melhor_img"]),
            "OK" if r["lossless_100pct"] else "FALHA",
        ])

    imprimir_tabela(
        f"TOP 12 COMBINAÇÕES — {conjunto.upper()} (baseline P4 = RGB+GAP+GR_CONTEXTO)",
        ["#", "Combo", "Med bpc", "Média", "IQR", "Δ vs P4", "Vitórias", "MSE=0"],
        top_rows,
    )

    p4_info = resumo_map.get(BASELINE_COMBO)
    if p4_info is not None:
        rank_p4 = next(i for i, r in enumerate(resumo_linhas, 1) if r["pipeline_combo"] == "RGB+GAP+GR_CONTEXTO")
        melhor_global = resumo_linhas[0]
        print(
            f"\nBaseline P4 (RGB+GAP+GR_CONTEXTO): mediana = {p4_info['mediana_bpc']:.4f} bpc "
            f"(posição #{rank_p4}/{len(resumo_linhas)})"
        )
        print(
            f"Melhor pipeline global ({conjunto}): {melhor_global['pipeline_combo']} "
            f"-> mediana = {melhor_global['mediana_bpc']:.4f} bpc "
            f"({melhor_global['mediana_bpc'] - p4_info['mediana_bpc']:+.4f} bpc vs P4)"
        )

    img_rows = [
        [
            m["imagem"],
            m["melhor_combo"],
            f"{m['melhor_bpc']:.4f}",
            f"{m['p4_bpc']:.4f}" if isinstance(m["p4_bpc"], (int, float)) else "N/D",
            f"{m['delta_vs_p4']:+.4f}" if isinstance(m["delta_vs_p4"], (int, float)) else "N/D",
        ]
        for m in melhores_por_imagem
    ]
    imprimir_tabela(
        f"MELHOR COMBO POR IMAGEM — {conjunto.upper()}",
        ["Imagem", "Melhor Combo", "bpc", "P4 bpc", "Δ vs P4"],
        img_rows,
    )

    t_total = time.perf_counter() - t_inicio_global
    print(f"\nValidação bit-a-bit (MSE = 0): {total_avaliacoes - falhas_validacao}/{total_avaliacoes} OK.")
    print(f"Tempo total: {t_total:.1f}s")
    print(f"Ficheiros guardados em: {pasta_saida}")
    print(f"  - {csv_detalhado.name}")
    print(f"  - {csv_resumo.name}")
    print(f"  - {csv_melhores.name}")
    if gerar_graficos and HAS_MATPLOTLIB:
        print(f"  - {png_triplo.name}")
        print(f"  - {png_melhor.name}")

    return 0 if falhas_validacao == 0 else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Exploração exaustiva de 45 combinações lossless TIC3 "
            "(3 transformadas × 5 preditores × 3 codificadores Golomb-Rice)."
        )
    )
    parser.add_argument(
        "--conjunto",
        choices=("dev", "test", "todos", "pasta"),
        default="dev",
        help="Subconjunto de divisao_dataset.json a avaliar (omissão: dev para evitar data leakage).",
    )
    parser.add_argument(
        "--pasta",
        type=Path,
        default=PASTA_IMAGENS,
        help=f"Pasta com as imagens (omissão: {PASTA_IMAGENS}).",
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
        help=f"Diretoria para CSVs e heatmaps (omissão: {PASTA_SAIDA}).",
    )
    parser.add_argument(
        "--limite",
        type=int,
        default=0,
        help="Limita o número de imagens a avaliar (0 = todas).",
    )
    parser.add_argument(
        "--sem-graficos",
        action="store_true",
        help="Não gera heatmaps PNG (útil em execuções rápidas sem matplotlib).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    caminhos = carregar_lista_imagens(args.pasta, args.divisao, args.conjunto)
    if args.limite > 0:
        caminhos = caminhos[: args.limite]
    return executar_exploracao(
        caminhos=caminhos,
        pasta_saida=args.saida,
        conjunto=args.conjunto,
        gerar_graficos=not args.sem_graficos,
    )


if __name__ == "__main__":
    raise SystemExit(main())
