"""
codec_core.py — Núcleo do Codec Lossless TIC3 (Fase 2 - Teoria da Informação)

Arquitetura modular bit-a-bit compatível com `avaliar_test_final.py` (TIC3, 13 bytes):
  1. Transformada de cor reversível em aritmética inteira exata:
       - 'RGB' : planos nativos (sem transformada)
       - 'SG'  : Subtract Green (R - G, G, B - G)
       - 'RCT' : Reversible Color Transform (JPEG 2000: Y, Cb, Cr)
     Nota: imagens de 1 canal (C = 1) são normalizadas para COLOR_ID = RGB (0)
     no cabeçalho e na codificação, evitando duplicados e inconsistências.

  2. Predição espacial causal 2D (por plano):
       - 'SUB'     : preditor 1D horizontal (W)
       - 'AVERAGE' : preditor 2D média inteira ((W + N) >> 1)
       - 'MED'     : Median Edge Detector (JPEG-LS / LOCO-I)
       - 'PAETH'   : preditor não linear Paeth (PNG)
       - 'GAP'     : Gradient-Adjusted Prediction (CALIC, 7 píxeis causais)

  3. Codificação entrópica (mapeamento ZigZag + Golomb-Rice com código de escape):
       - 'GR_GLOBAL'       : parâmetro k ótimo global por plano
       - 'GR_BLOCOS'       : k ótimo por blocos BxB (omissão: 32×32, empacotado a 4 bits)
       - 'GR_CONTEXTO'     : adaptativo causal píxel a píxel, limiar 0.75·μ (P4 original)
       - 'GR_CONTEXTO_OPT' : adaptativo causal píxel a píxel, limiar 0.50·μ (P4 otimizada)

Modo por omissão: seleção automática por imagem ('AUTO'), minimizando o tamanho
real em bytes do ficheiro TIC3 resultante (com cabeçalho, metadados e padding).
Cabeçalho TIC3 (13 bytes, big-endian `>4sBHHBBBB`):
  MAGIC(4) = b"TIC3" | VERSION(1) = 3 | H(2) | W(2) | C(1) | COLOR_ID(1) | PRED_ID(1) | ENT_ID(1)
"""

from __future__ import annotations

import struct
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from PIL import Image

# ==============================================================================
# Constantes do formato TIC3
# ==============================================================================

TIC3_MAGIC = b"TIC3"
TIC3_VERSION = 3
TIC3_HEADER_FMT = ">4sBHHBBBB"
TIC3_HEADER_SIZE = struct.calcsize(TIC3_HEADER_FMT)  # 13 bytes

TRANSFORMADAS: tuple[str, ...] = ("RGB", "SG", "RCT")
PREDITORES: tuple[str, ...] = ("GAP", "AVERAGE", "MED", "PAETH", "SUB")
CODIFICADORES: tuple[str, ...] = ("GR_GLOBAL", "GR_BLOCOS", "GR_CONTEXTO", "GR_CONTEXTO_OPT")

COLOR_ID = {nome: i for i, nome in enumerate(TRANSFORMADAS)}
PRED_ID = {nome: i for i, nome in enumerate(PREDITORES)}
ENT_ID = {nome: i for i, nome in enumerate(CODIFICADORES)}

TAMANHO_BLOCO = 32
K_MAX = 10
ESCAPE_Q = 31
CTX_RESET = 64

EXTENSOES_PERDAS = (".jpg", ".jpeg", ".jpe", ".jfif", ".webp", ".avif", ".heic", ".heif")

DEFAULT_FIXED_PIPELINE = "RCT_AVG_BLK"
DEFAULT_PIPELINE = "AUTO"
DEFAULT_AUTO_ESPACO = "suite"
AUTO_ESPACOS: tuple[str, ...] = ("suite", "todos")

PIPELINES: dict[str, tuple[str, str, str]] = {
    # Pipeline fixa vencedora global no `dev`
    "RCT_AVG_BLK":    ("RCT", "AVERAGE", "GR_BLOCOS"),
    # Ablações em torno da vencedora (idênticas a `avaliar_test_final.py`)
    "RGB_AVG_BLK":    ("RGB", "AVERAGE", "GR_BLOCOS"),
    "SG_AVG_BLK":     ("SG",  "AVERAGE", "GR_BLOCOS"),
    "RCT_GAP_BLK":    ("RCT", "GAP",     "GR_BLOCOS"),
    "RCT_AVG_GLB":    ("RCT", "AVERAGE", "GR_GLOBAL"),
    "RCT_AVG_CTX":    ("RCT", "AVERAGE", "GR_CONTEXTO"),
    "RCT_AVG_CTXOPT": ("RCT", "AVERAGE", "GR_CONTEXTO_OPT"),
    # Baselines da Fase 2 (planos RGB nativos)
    "P1":             ("RGB", "GAP",     "GR_GLOBAL"),
    "P2":             ("RGB", "AVERAGE", "GR_BLOCOS"),
    "P3":             ("RGB", "GAP",     "GR_BLOCOS"),
    "P4":             ("RGB", "GAP",     "GR_CONTEXTO"),
    "P4_OPT":         ("RGB", "GAP",     "GR_CONTEXTO_OPT"),
}

# Conjunto a priori alinhado com SUITE_COMPLETA de `avaliar_test_final.py`
# (definido pela arquitetura/ablações, sem usar rótulos de vencedores do `test`).
AUTO_CANDIDATAS_SUITE: tuple[tuple[str, str, str, str], ...] = (
    ("RCT_AVG_BLK",    "RCT", "AVERAGE", "GR_BLOCOS"),
    ("RGB_AVG_BLK",    "RGB", "AVERAGE", "GR_BLOCOS"),
    ("SG_AVG_BLK",     "SG",  "AVERAGE", "GR_BLOCOS"),
    ("RCT_GAP_BLK",    "RCT", "GAP",     "GR_BLOCOS"),
    ("RCT_AVG_GLB",    "RCT", "AVERAGE", "GR_GLOBAL"),
    ("RCT_AVG_CTX",    "RCT", "AVERAGE", "GR_CONTEXTO"),
    ("RCT_AVG_CTXOPT", "RCT", "AVERAGE", "GR_CONTEXTO_OPT"),
    ("P4",             "RGB", "GAP",     "GR_CONTEXTO"),
    ("P4_OPT",         "RGB", "GAP",     "GR_CONTEXTO_OPT"),
)


# ==============================================================================
# 1. Leitor / Escritor de bits (fluxo real alinhado ao byte, MSB-first)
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
# 2. Transformadas de cor reversíveis em aritmética inteira exata
# ==============================================================================

def limites_canal(transformada: str, canal: int) -> tuple[int, int]:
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
# 3. Preditores espaciais causais 2D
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
    plane: list[int],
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
# 4. Codificação / Descodificação ZigZag + Golomb-Rice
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


def _escrever_simbolos_gr(bw: BitWriter, u_list: list[int], k: int, nbits_esc: int) -> None:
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
) -> tuple[int, int]:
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
# 5. Codificação / Descodificação TIC3 e Seleção Automática por Imagem
# ==============================================================================

def _normalizar_array_imagem(img: np.ndarray) -> np.ndarray:
    """Garante array uint8 contíguo com shape (H, W, C) e C em {1, 3}."""
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        raise ValueError(f"Apenas imagens uint8 (8-bit) são suportadas (recebeu {arr.dtype}).")
    if arr.ndim == 2:
        arr = arr[:, :, None]
    elif arr.ndim != 3 or arr.shape[2] not in (1, 3):
        raise ValueError(
            f"Shape de imagem não suportado: {arr.shape}. Esperado (H, W), (H, W, 1) ou (H, W, 3)."
        )

    h, w, _ = arr.shape
    if h <= 0 or w <= 0 or h > 65535 or w > 65535:
        raise ValueError(
            f"Dimensões fora do limite uint16 do cabeçalho TIC3 (1..65535): ({h}, {w})."
        )
    return np.ascontiguousarray(arr)


def inspecionar_cabecalho_tic3(data: bytes) -> dict:
    """Lê e valida os 13 bytes do cabeçalho TIC3 sem descodificar os píxeis."""
    if len(data) < TIC3_HEADER_SIZE:
        raise ValueError("Dados TIC3 truncados (inferiores a 13 bytes).")

    magic, version, h, w, c, color_id, pred_id, ent_id = struct.unpack(
        TIC3_HEADER_FMT, data[:TIC3_HEADER_SIZE]
    )
    if magic != TIC3_MAGIC or version != TIC3_VERSION:
        raise ValueError(
            f"Cabeçalho TIC3 inválido: magic={magic!r}, versão={version} "
            f"(esperado b'TIC3', versão 3)."
        )
    if h == 0 or w == 0 or c not in (1, 3):
        raise ValueError(f"Dimensões/canais inválidos no cabeçalho TIC3: ({h}, {w}, {c}).")
    if color_id >= len(TRANSFORMADAS):
        raise ValueError(f"ID de transformada inválido no cabeçalho TIC3: {color_id}.")
    if pred_id >= len(PREDITORES):
        raise ValueError(f"ID de preditor inválido no cabeçalho TIC3: {pred_id}.")
    if ent_id >= len(CODIFICADORES):
        raise ValueError(f"ID de codificador inválido no cabeçalho TIC3: {ent_id}.")

    transformada = TRANSFORMADAS[color_id]
    preditor = PREDITORES[pred_id]
    codificador = CODIFICADORES[ent_id]
    return {
        "versao": version,
        "altura": h,
        "largura": w,
        "canais": c,
        "transformada": transformada,
        "preditor": preditor,
        "codificador": codificador,
        "combo": f"{transformada}+{preditor}+{codificador}",
    }


def obter_candidatas_auto(espaco: str = DEFAULT_AUTO_ESPACO) -> list[tuple[str, str, str, str]]:
    """Devolve a lista a priori de candidatas (nome, transformada, preditor, codificador)."""
    if espaco == "suite":
        return list(AUTO_CANDIDATAS_SUITE)
    if espaco == "todos":
        return [
            (f"{tr}_{pr}_{cod}", tr, pr, cod)
            for tr in TRANSFORMADAS
            for pr in PREDITORES
            for cod in CODIFICADORES
        ]
    raise ValueError(f"Espaço AUTO inválido: '{espaco}'. Opções: {AUTO_ESPACOS}")


def _codificar_tic3_interno(
    img_norm: np.ndarray,
    transformada: str,
    preditor: str,
    codificador: str,
    tam_bloco: int = TAMANHO_BLOCO,
    planos_precalc: Optional[np.ndarray] = None,
    res_cache: Optional[dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray]]] = None,
) -> tuple[bytes, int, int, str]:
    """Executa a codificação TIC3 normalizando C=1 para RGB no cabeçalho."""
    h, w, c = img_norm.shape
    tr_efetiva = "RGB" if c == 1 else transformada

    header = struct.pack(
        TIC3_HEADER_FMT,
        TIC3_MAGIC,
        TIC3_VERSION,
        h,
        w,
        c,
        COLOR_ID[tr_efetiva],
        PRED_ID[preditor],
        ENT_ID[codificador],
    )

    planos = (
        planos_precalc
        if planos_precalc is not None
        else aplicar_transformada(img_norm, tr_efetiva)
    )
    bw = BitWriter()
    bits_auxiliares = 0

    if codificador == "GR_BLOCOS":
        bw.write_bits(tam_bloco, 8)
        bits_auxiliares += 8

    for ch in range(c):
        lo, hi = limites_canal(tr_efetiva, ch)
        nbits_esc = bits_escape_canal(tr_efetiva, ch)
        cache_key = (tr_efetiva, preditor, ch)
        if res_cache is not None and cache_key in res_cache:
            res, u_arr = res_cache[cache_key]
        else:
            plane = planos[:, :, ch]
            pred = prever_plano_vetorizado(plane, preditor, lo, hi)
            res = plane - pred
            u_arr = _zigzag_vetorizado(res)
            if res_cache is not None:
                res_cache[cache_key] = (res, u_arr)

        if codificador == "GR_GLOBAL":
            k_opt = _melhor_k_vetorizado(u_arr, nbits_esc)
            bw.write_bits(k_opt, 8)
            bits_auxiliares += 8
            _escrever_simbolos_gr(bw, u_arr.ravel().tolist(), k_opt, nbits_esc)

        elif codificador == "GR_BLOCOS":
            nby = (h + tam_bloco - 1) // tam_bloco
            nbx = (w + tam_bloco - 1) // tam_bloco
            k_table: list[int] = []
            for by in range(nby):
                y0 = by * tam_bloco
                y1 = min(y0 + tam_bloco, h)
                for bx in range(nbx):
                    x0 = bx * tam_bloco
                    x1 = min(x0 + tam_bloco, w)
                    k_table.append(_melhor_k_vetorizado(u_arr[y0:y1, x0:x1], nbits_esc))

            for k_blk in k_table:
                bw.write_bits(k_blk, 4)
            bits_auxiliares += 4 * len(k_table)

            acc, nbits, buf_append = bw.acc, bw.nbits, bw.buf.append
            u_rows = u_arr.tolist()
            for y in range(h):
                row_u = u_rows[y]
                row_base = (y // tam_bloco) * nbx
                for x in range(w):
                    k_blk = k_table[row_base + (x // tam_bloco)]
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

    pad_bits = bw.align_to_byte()
    bytes_tic3 = header + bytes(bw.buf)
    bytes_auxiliares = (bits_auxiliares + 7) // 8
    return bytes_tic3, bytes_auxiliares, pad_bits, tr_efetiva


def codificar_tic3(
    img: np.ndarray,
    transformada: str = "RCT",
    preditor: str = "AVERAGE",
    codificador: str = "GR_BLOCOS",
    tam_bloco: int = TAMANHO_BLOCO,
) -> tuple[bytes, int, int]:
    """
    Codifica imagem uint8 (H, W) ou (H, W, C) em bitstream TIC3.
    Devolve (bytes_tic3, bytes_auxiliares, bits_padding).

    Para imagens de 1 canal (C = 1), o cabeçalho grava sempre COLOR_ID = RGB (0).
    GR_BLOCOS       escreve símbolos em ordem raster (causal para o GAP).
    GR_CONTEXTO     usa limiar 0.75·μ (4*N*2^k < 3*A), P4 original.
    GR_CONTEXTO_OPT usa limiar 0.50·μ (2*N*2^k < 1*A), P4 otimizada.
    """
    if transformada not in COLOR_ID:
        raise ValueError(f"Transformada inválida: '{transformada}'. Opções: {TRANSFORMADAS}")
    if preditor not in PRED_ID:
        raise ValueError(f"Preditor inválido: '{preditor}'. Opções: {PREDITORES}")
    if codificador not in ENT_ID:
        raise ValueError(f"Codificador inválido: '{codificador}'. Opções: {CODIFICADORES}")
    if not (1 <= tam_bloco <= 255):
        raise ValueError(f"Tamanho de bloco deve estar em [1, 255] (recebeu {tam_bloco}).")

    img_norm = _normalizar_array_imagem(img)
    bytes_tic3, bytes_auxiliares, pad_bits, _ = _codificar_tic3_interno(
        img_norm, transformada, preditor, codificador, tam_bloco
    )
    return bytes_tic3, bytes_auxiliares, pad_bits


def codificar_tic3_auto(
    img: np.ndarray,
    *,
    candidatas: Optional[Sequence[tuple[str, str, str, str]]] = None,
    espaco: str = DEFAULT_AUTO_ESPACO,
    tam_bloco: int = TAMANHO_BLOCO,
) -> tuple[bytes, int, int, dict]:
    """
    Avalia as pipelines candidatas apenas sobre a própria imagem de entrada e
    escolhe o bitstream TIC3 de menor tamanho real em bytes (com cabeçalho,
    metadados de bloco e padding). Em empate exato, preserva a primeira na
    ordem canónica das candidatas.

    Agrupa a execução por (transformada_efetiva, preditor) para reutilizar
    planos e resíduos sem aumentar o pico de RAM.
    """
    if not (1 <= tam_bloco <= 255):
        raise ValueError(f"Tamanho de bloco deve estar em [1, 255] (recebeu {tam_bloco}).")

    img_norm = _normalizar_array_imagem(img)
    _, _, c = img_norm.shape
    n_orig = int(img_norm.size)

    lista_cand = list(candidatas) if candidatas is not None else obter_candidatas_auto(espaco)
    if not lista_cand:
        raise ValueError("Lista de candidatas para seleção automática está vazia.")

    # Deduplica combinações equivalentes (ex.: C=1 colapsa RGB/SG/RCT em RGB)
    dedup: dict[tuple[str, str, str], tuple[int, str, str, str, str]] = {}
    for ordem, (nome, tr, pr, cod) in enumerate(lista_cand):
        if tr not in COLOR_ID:
            raise ValueError(f"Transformada inválida: '{tr}'. Opções: {TRANSFORMADAS}")
        if pr not in PRED_ID:
            raise ValueError(f"Preditor inválido: '{pr}'. Opções: {PREDITORES}")
        if cod not in ENT_ID:
            raise ValueError(f"Codificador inválido: '{cod}'. Opções: {CODIFICADORES}")

        tr_ef = "RGB" if c == 1 else tr
        chave = (tr_ef, pr, cod)
        if chave not in dedup:
            nome_exib = nome if tr_ef == tr else f"{tr_ef}+{pr}+{cod}"
            dedup[chave] = (ordem, nome_exib, tr_ef, pr, cod)
        else:
            ord_ant, nome_ant, _, _, _ = dedup[chave]
            if tr_ef == tr and "+" in nome_ant:
                dedup[chave] = (ord_ant, nome, tr_ef, pr, cod)

    # Agrupa por transformada efetiva e depois por preditor (baixo pico de RAM)
    grupos: dict[str, dict[str, list[tuple[int, str, str, str, str]]]] = {}
    for item in dedup.values():
        _, _, tr_ef, pr, _ = item
        grupos.setdefault(tr_ef, {}).setdefault(pr, []).append(item)

    melhor_bytes: Optional[bytes] = None
    melhor_info: Optional[dict] = None
    resultados: list[dict] = []

    for tr_ef, por_pred in grupos.items():
        planos = aplicar_transformada(img_norm, tr_ef)
        for pr, itens in por_pred.items():
            res_cache: dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray]] = {}
            for ordem, nome_exib, _, _, cod in itens:
                t0 = time.perf_counter()
                bs, b_aux, p_bits, _ = _codificar_tic3_interno(
                    img_norm,
                    tr_ef,
                    pr,
                    cod,
                    tam_bloco=tam_bloco,
                    planos_precalc=planos,
                    res_cache=res_cache,
                )
                dt = time.perf_counter() - t0
                n_comp = len(bs)
                reg = {
                    "ordem": ordem,
                    "pipeline": nome_exib,
                    "combo": f"{tr_ef}+{pr}+{cod}",
                    "transformada": tr_ef,
                    "preditor": pr,
                    "codificador": cod,
                    "bytes_comprimidos": n_comp,
                    "bytes_auxiliares": b_aux,
                    "bits_padding": p_bits,
                    "bitrate_bpc": (n_comp * 8.0) / n_orig,
                    "tempo_enc_s": dt,
                }
                resultados.append(reg)

                if melhor_info is None or (n_comp, ordem) < (
                    melhor_info["bytes_comprimidos"],
                    melhor_info["ordem"],
                ):
                    melhor_bytes = bs
                    melhor_info = reg

    assert melhor_bytes is not None and melhor_info is not None
    resultados.sort(key=lambda r: (r["bytes_comprimidos"], r["ordem"]))

    info = {
        "auto_espaco": espaco if candidatas is None else "personalizado",
        "n_candidatas_definidas": len(lista_cand),
        "n_candidatas": len(resultados),
        "pipeline_vencedora": melhor_info["pipeline"],
        "combo": melhor_info["combo"],
        "transformada": melhor_info["transformada"],
        "preditor": melhor_info["preditor"],
        "codificador": melhor_info["codificador"],
        "candidatas": resultados,
    }
    return melhor_bytes, melhor_info["bytes_auxiliares"], melhor_info["bits_padding"], info


def descodificar_tic3(data: bytes) -> np.ndarray:
    """Descodifica um bitstream TIC3 e devolve array uint8 com shape (H, W, C)."""
    info = inspecionar_cabecalho_tic3(data)
    h = info["altura"]
    w = info["largura"]
    c = info["canais"]
    transformada = info["transformada"]
    preditor = info["preditor"]
    codificador = info["codificador"]
    pred_id = PRED_ID[preditor]

    br = BitReader(data, offset=TIC3_HEADER_SIZE)
    if codificador == "GR_BLOCOS":
        blk_size = br.read_bits(8)
        if blk_size == 0:
            raise ValueError("Tamanho de bloco inválido (0) no bitstream TIC3.")
    else:
        blk_size = TAMANHO_BLOCO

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

        planos_rec[:, :, ch] = np.array(plane, dtype=np.int32).reshape((h, w))

    return reverter_transformada(planos_rec, transformada)


# ==============================================================================
# 6. API Principal: Array <-> Bytes (.ticodec) e Ficheiros (Ponto 10)
# ==============================================================================

def comprimir_array_para_bytes(
    img: np.ndarray,
    transformada: str = "RCT",
    preditor: str = "AVERAGE",
    codificador: str = "GR_BLOCOS",
    tam_bloco: int = TAMANHO_BLOCO,
) -> bytes:
    """Atalho que comprime um array numpy uint8 para bytes TIC3 com pipeline fixa."""
    bitstream, _, _ = codificar_tic3(img, transformada, preditor, codificador, tam_bloco)
    return bitstream


def comprimir_array_auto_para_bytes(
    img: np.ndarray,
    espaco: str = DEFAULT_AUTO_ESPACO,
    tam_bloco: int = TAMANHO_BLOCO,
) -> tuple[bytes, dict]:
    """Atalho que seleciona automaticamente a melhor pipeline TIC3 por imagem."""
    bitstream, _, _, info = codificar_tic3_auto(img, espaco=espaco, tam_bloco=tam_bloco)
    return bitstream, info


def descomprimir_bytes_para_array(buf: bytes) -> np.ndarray:
    """Descomprime bytes TIC3 devolvendo (H, W) para cinzentos ou (H, W, 3) para RGB."""
    img_rec = descodificar_tic3(buf)
    if img_rec.shape[2] == 1:
        return img_rec[:, :, 0]
    return img_rec


def ler_imagem_para_tic3(caminho: str | Path) -> np.ndarray:
    """Lê uma imagem com Pillow e normaliza para uint8 (H, W, 1) ou (H, W, 3)."""
    with Image.open(caminho) as im:
        if im.mode == "L":
            arr = np.array(im, dtype=np.uint8)[:, :, None]
        elif im.mode == "RGB":
            arr = np.array(im, dtype=np.uint8)
        else:
            print(
                f"[AVISO] '{caminho}' tem modo '{im.mode}'; convertido para 'RGB' (8-bit).",
                file=sys.stderr,
            )
            arr = np.array(im.convert("RGB"), dtype=np.uint8)
    return _normalizar_array_imagem(arr)


def encode(
    filename_input: str | Path,
    filename_output: str | Path,
    pipeline: str = DEFAULT_PIPELINE,
    *,
    transformada: Optional[str] = None,
    preditor: Optional[str] = None,
    codificador: Optional[str] = None,
    tam_bloco: int = TAMANHO_BLOCO,
    auto_espaco: str = DEFAULT_AUTO_ESPACO,
) -> dict:
    """
    API de compressão de ficheiro (Ponto 10a do enunciado).
    Por omissão usa seleção automática ('AUTO') minimizando o tamanho real TIC3.
    Permite ainda selecionar uma pipeline fixa nomeada ou as 3 componentes manuais.
    """
    img = ler_imagem_para_tic3(filename_input)
    overrides = (transformada, preditor, codificador)

    if any(v is not None for v in overrides):
        if not all(v is not None for v in overrides):
            raise ValueError(
                "Para definir componentes manualmente, indica os três: "
                "transformada, preditor e codificador."
            )
        transf_req, pred, cod = transformada, preditor, codificador
        assert transf_req is not None and pred is not None and cod is not None
        bitstream, bytes_aux, pad_bits = codificar_tic3(img, transf_req, pred, cod, tam_bloco)
        transf = "RGB" if img.shape[2] == 1 else transf_req
        modo_selecao = "MANUAL"
        nome_pipe = f"{transf}+{pred}+{cod}"
        pipe_venc = nome_pipe
        espaco_usado = None
        n_candidatas = 1
        candidatas_info: list[dict] = []
    elif pipeline == "AUTO":
        bitstream, bytes_aux, pad_bits, auto_info = codificar_tic3_auto(
            img, espaco=auto_espaco, tam_bloco=tam_bloco
        )
        transf_req = None
        transf = auto_info["transformada"]
        pred = auto_info["preditor"]
        cod = auto_info["codificador"]
        modo_selecao = "AUTO"
        nome_pipe = "AUTO"
        pipe_venc = auto_info["pipeline_vencedora"]
        espaco_usado = auto_info["auto_espaco"]
        n_candidatas = auto_info["n_candidatas"]
        candidatas_info = auto_info["candidatas"]
    else:
        if pipeline not in PIPELINES:
            raise ValueError(
                f"Pipeline '{pipeline}' inválida. Opções: ['AUTO', *list(PIPELINES.keys())] -> "
                f"{['AUTO'] + list(PIPELINES.keys())}"
            )
        transf_req, pred, cod = PIPELINES[pipeline]
        bitstream, bytes_aux, pad_bits = codificar_tic3(img, transf_req, pred, cod, tam_bloco)
        transf = "RGB" if img.shape[2] == 1 else transf_req
        modo_selecao = "MANUAL"
        nome_pipe = pipeline
        pipe_venc = pipeline
        espaco_usado = None
        n_candidatas = 1
        candidatas_info = []

    Path(filename_output).write_bytes(bitstream)

    n_orig = int(img.size)
    n_comp = len(bitstream)
    return {
        "formato": "TIC3",
        "modo_selecao": modo_selecao,
        "pipeline": nome_pipe,
        "pipeline_vencedora": pipe_venc,
        "auto_espaco": espaco_usado,
        "n_candidatas": n_candidatas,
        "combo": f"{transf}+{pred}+{cod}",
        "transformada": transf,
        "transformada_solicitada": transf_req if transf_req is not None else transf,
        "preditor": pred,
        "codificador": cod,
        "tam_bloco": tam_bloco if cod == "GR_BLOCOS" else None,
        "bytes_originais": n_orig,
        "bytes_cabecalho": TIC3_HEADER_SIZE,
        "bytes_auxiliares": bytes_aux,
        "bits_padding": pad_bits,
        "bytes_comprimidos": n_comp,
        "bitrate_bpc": (n_comp * 8.0) / n_orig,
        "racio_compressao": n_orig / n_comp if n_comp > 0 else 0.0,
        "candidatas": candidatas_info,
    }


def decode(filename_input: str | Path, filename_output: str | Path) -> np.ndarray:
    """
    API de descompressão de ficheiro (Ponto 10b do enunciado).
    Bloqueia extensões com perdas para preservar reconstrução bit-a-bit.
    """
    out_path = Path(filename_output)
    ext = out_path.suffix.lower()
    if ext in EXTENSOES_PERDAS:
        detalhe = (
            " (o WebP por omissão no Pillow usa compressão com perdas e expande imagens L para RGB)"
            if ext == ".webp"
            else ""
        )
        raise ValueError(
            f"Extensão de saída '{ext}' não permitida em modo lossless{detalhe}. "
            "Usa .tiff, .tif, .png ou .bmp."
        )

    bitstream = Path(filename_input).read_bytes()
    img_rec = descomprimir_bytes_para_array(bitstream)
    Image.fromarray(img_rec).save(out_path)
    return img_rec