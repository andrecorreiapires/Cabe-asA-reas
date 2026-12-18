"""
codec_core.py — Núcleo do Codec Lossless por Planos de Cor (Fase 2 - Teoria da Informação)

Arquitetura Modular sobre Planos de Cor Independentes (R, G, B ou Grayscale):
  1. Separação em Planos de Cor Nativos:
     - Cada plano de cor (R, G, B) é processado de forma independente, sem transformadas
       de espaço de cor, preservando diretamente os valores inteiros uint8 originais.

  2. Predição Espacial 2D Causal (por plano de cor):
     - 'NONE'    : Sem predição espacial (codifica diretamente os valores do plano)
     - 'SUB'     : Preditor 1D Horizontal (W)
     - 'UP'      : Preditor 1D Vertical (N)
     - 'AVERAGE' : Preditor Linear 2D Média ((W + N) // 2)
     - 'PAETH'   : Preditor Não-Linear Paeth (padrão PNG)
     - 'MED'     : Median Edge Detector (padrão JPEG-LS / LOCO-I)
     - 'GAP'     : Gradient-Adjusted Prediction (padrão CALIC)

  3. Codificação Entrópica (com Mapeamento ZigZag de Rice para resíduos com sinal):
     - 'GR_GLOBAL'     : Golomb-Rice adaptativo com parâmetro k ótimo global por plano
     - 'GR_BLOCOS'     : Golomb-Rice adaptativo por blocos BxB (k ótimo local empacotado a 4 bits)
     - 'LZ77'          : Compressão baseada em dicionário deslizante (DEFLATE/zlib)
     - 'GR_CONTEXTO'   : Golomb-Rice adaptativo causal píxel a píxel (4 contextos de gradiente
                         dh + dv com média móvel de erros e esquecimento N_reset=64; zero overhead de k)
     - 'RLE_GR_BLOCOS' : Codificação de corridas de zeros (Zero-Run RLE) seguida de
                         Golomb-Rice adaptativo por blocos
"""

import struct
import zlib
from pathlib import Path
import numpy as np
from PIL import Image

MAGIC_BYTES = b"TIC2"
VERSION = 2

MODOS_PRED = {
    "NONE": 0,
    "SUB": 1,
    "UP": 2,
    "AVERAGE": 3,
    "PAETH": 4,
    "MED": 5,
    "GAP": 6,
}
MODOS_PRED_INV = {v: k for k, v in MODOS_PRED.items()}

MODOS_ENT = {
    "GR_GLOBAL": 0,
    "GR_BLOCOS": 1,
    "LZ77": 2,
    "GR_CONTEXTO": 3,
    "RLE_GR_BLOCOS": 4,
}
MODOS_ENT_INV = {v: k for k, v in MODOS_ENT.items()}

# Pipelines experimentais para a Fase 2 (operando sobre planos de cor independentes):
#   - P1: Baseline sem adaptação local (GAP + GR Global)
#   - P2: Compromisso velocidade/taxa (Average + GR Blocos 32x32)
#   - P3: Adaptação estática por blocos (GAP + GR Blocos 32x32 — antiga P4)
#   - P4: Adaptação causal píxel a píxel sem overhead de k (GAP + Context-Adaptive GR)
#   - P5: Candidata experimental com corridas de zeros (GAP + Zero-Run RLE + GR Blocos)
PIPELINES = {
    "P1": ("GAP", "GR_GLOBAL", 32),
    "P2": ("AVERAGE", "GR_BLOCOS", 32),
    "P3": ("GAP", "GR_BLOCOS", 32),
    "P4": ("GAP", "GR_CONTEXTO", 32),
    "P5": ("GAP", "RLE_GR_BLOCOS", 32),
}


# ==============================================================================
# 1. SEPARAÇÃO E RECONSTRUÇÃO DOS PLANOS DE COR NATIVOS (R, G, B / GRAYSCALE)
# ==============================================================================
def separar_planos_cor(img: np.ndarray) -> list[np.ndarray]:
    """Extrai os planos de cor nativos (R, G, B ou canal único) como matrizes int32."""
    if img.ndim == 2:
        return [img.astype(np.int32)]
    elif img.ndim == 3 and img.shape[2] == 3:
        return [
            img[:, :, 0].astype(np.int32),  # Plano R
            img[:, :, 1].astype(np.int32),  # Plano G
            img[:, :, 2].astype(np.int32),  # Plano B
        ]
    else:
        raise ValueError(f"Formato de imagem não suportado: {img.shape}")


def juntar_planos_cor(planos: list[np.ndarray]) -> np.ndarray:
    """Recompõe a imagem uint8 original a partir dos planos de cor reconstruídos."""
    if len(planos) == 1:
        return np.clip(planos[0], 0, 255).astype(np.uint8)
    elif len(planos) == 3:
        img_rec = np.stack(planos, axis=-1)
        return np.clip(img_rec, 0, 255).astype(np.uint8)
    else:
        raise ValueError(f"Número de planos inválido: {len(planos)}")


# ==============================================================================
# 2. PREDITORES ESPACIAIS 2D CAUSAIS (CODIFICAÇÃO VETORIZADA + DESCODIFICAÇÃO)
# ==============================================================================
def _construir_pad_causal(plano: np.ndarray) -> np.ndarray:
    """Cria a moldura causal (2 linhas no topo, 2 colunas à esquerda, 1 coluna replicada à direita)."""
    c = plano.astype(np.int32)
    H, W_dim = c.shape
    pad = np.zeros((H + 2, W_dim + 3), dtype=np.int32)
    pad[2:, 2:2 + W_dim] = c
    pad[2:, 2 + W_dim] = c[:, -1]
    return pad


def _calcular_gradientes_causais(pad: np.ndarray, H: int, W_dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Calcula os gradientes causais horizontal (dh) e vertical (dv) de cada píxel."""
    W = pad[2:, 1:1 + W_dim]
    WW = pad[2:, 0:W_dim]
    N = pad[1:1 + H, 2:2 + W_dim]
    NW = pad[1:1 + H, 1:1 + W_dim]
    NE = pad[1:1 + H, 3:3 + W_dim]
    NN = pad[0:H, 2:2 + W_dim]
    NNE = pad[0:H, 3:3 + W_dim]

    dh = np.abs(W - WW) + np.abs(N - NW) + np.abs(NE - N)
    dv = np.abs(W - NW) + np.abs(N - NN) + np.abs(NE - NNE)
    return dh, dv


def predizer_plano_encode(plano: np.ndarray, modo: str) -> np.ndarray:
    """
    Calcula os resíduos de predição e = x - x_hat para um plano de cor 2D (H, W).
    Usa fronteiras causais de zeros (topo e esquerda) e réplica da última coluna à direita
    para garantir reconstrução 100% determinística no descodificador.
    """
    c = plano.astype(np.int32)
    if modo == "NONE":
        return c.copy()

    H, W_dim = c.shape
    pad = _construir_pad_causal(c)

    W = pad[2:, 1:1 + W_dim]
    N = pad[1:1 + H, 2:2 + W_dim]
    NW = pad[1:1 + H, 1:1 + W_dim]
    NE = pad[1:1 + H, 3:3 + W_dim]

    if modo == "SUB":
        pred = W
    elif modo == "UP":
        pred = N
    elif modo == "AVERAGE":
        pred = (W + N) >> 1
    elif modo == "PAETH":
        p = W + N - NW
        pa = np.abs(p - W)
        pb = np.abs(p - N)
        pc = np.abs(p - NW)
        pred = np.where((pa <= pb) & (pa <= pc), W, np.where(pb <= pc, N, NW))
    elif modo == "MED":
        max_ab = np.maximum(W, N)
        min_ab = np.minimum(W, N)
        pred = np.where(NW >= max_ab, min_ab, np.where(NW <= min_ab, max_ab, W + N - NW))
    elif modo == "GAP":
        dh, dv = _calcular_gradientes_causais(pad, H, W_dim)
        diff = dv - dh

        pred_f = (W + N) * 0.5 + (NE - NW) * 0.25
        pred_f = np.where(diff > 32, (pred_f + W) * 0.5,
                 np.where(diff > 8, (3.0 * pred_f + W) * 0.25,
                 np.where(diff < -32, (pred_f + N) * 0.5,
                 np.where(diff < -8, (3.0 * pred_f + N) * 0.25, pred_f))))
        pred_f = np.where(diff > 80, W, np.where(diff < -80, N, pred_f))
        pred = np.round(pred_f).astype(np.int32)
    else:
        raise ValueError(f"Modo de preditor desconhecido: {modo}")

    return c - pred


def reconstruir_plano_decode(residuos: np.ndarray, modo: str) -> np.ndarray:
    """Reconstrói exatamente o plano de cor 2D (H, W) a partir dos resíduos e = x - x_hat."""
    res = residuos.astype(np.int32)
    if modo == "NONE":
        return res.copy()

    H, W_dim = res.shape
    pad = np.zeros((H + 2, W_dim + 3), dtype=np.int32)

    if modo == "UP":
        for y in range(H):
            py = y + 2
            linha = pad[py - 1, 2:2 + W_dim] + res[y]
            pad[py, 2:2 + W_dim] = linha
            pad[py, 2 + W_dim] = linha[-1]
        return pad[2:, 2:2 + W_dim]

    if modo == "SUB":
        for y in range(H):
            py = y + 2
            linha = np.cumsum(res[y])
            pad[py, 2:2 + W_dim] = linha
            pad[py, 2 + W_dim] = linha[-1]
        return pad[2:, 2:2 + W_dim]

    prev_row = [0] * (W_dim + 3)
    prev2_row = [0] * (W_dim + 3)
    rnd = round

    for y in range(H):
        row_res = res[y].tolist()
        cur_row = [0] * (W_dim + 3)

        if modo == "AVERAGE":
            for x in range(W_dim):
                cur_row[x + 2] = ((cur_row[x + 1] + prev_row[x + 2]) >> 1) + row_res[x]
        elif modo == "PAETH":
            for x in range(W_dim):
                a = cur_row[x + 1]
                b = prev_row[x + 2]
                c_val = prev_row[x + 1]
                p = a + b - c_val
                d1 = p - a
                pa = -d1 if d1 < 0 else d1
                d2 = p - b
                pb = -d2 if d2 < 0 else d2
                d3 = p - c_val
                pc = -d3 if d3 < 0 else d3
                pred = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c_val)
                cur_row[x + 2] = pred + row_res[x]
        elif modo == "MED":
            for x in range(W_dim):
                a = cur_row[x + 1]
                b = prev_row[x + 2]
                d = prev_row[x + 1]
                mx = a if a >= b else b
                mn = a if a <= b else b
                pred = mn if d >= mx else (mx if d <= mn else (a + b - d))
                cur_row[x + 2] = pred + row_res[x]
        elif modo == "GAP":
            for x in range(W_dim):
                w = cur_row[x + 1]
                ww = cur_row[x]
                n = prev_row[x + 2]
                nw = prev_row[x + 1]
                ne = prev_row[x + 3]
                nn = prev2_row[x + 2]
                nne = prev2_row[x + 3]

                t1 = w - ww
                t2 = n - nw
                t3 = ne - n
                dh = (-t1 if t1 < 0 else t1) + (-t2 if t2 < 0 else t2) + (-t3 if t3 < 0 else t3)

                t4 = w - nw
                t5 = n - nn
                t6 = ne - nne
                dv = (-t4 if t4 < 0 else t4) + (-t5 if t5 < 0 else t5) + (-t6 if t6 < 0 else t6)

                diff = dv - dh
                if diff > 80:
                    pred = w
                elif diff < -80:
                    pred = n
                else:
                    pf = (w + n) * 0.5 + (ne - nw) * 0.25
                    if diff > 32:
                        pf = (pf + w) * 0.5
                    elif diff > 8:
                        pf = (3.0 * pf + w) * 0.25
                    elif diff < -32:
                        pf = (pf + n) * 0.5
                    elif diff < -8:
                        pf = (3.0 * pf + n) * 0.25
                    pred = rnd(pf)
                cur_row[x + 2] = pred + row_res[x]

        cur_row[2 + W_dim] = cur_row[1 + W_dim]
        pad[y + 2] = cur_row
        prev2_row = prev_row
        prev_row = cur_row

    return pad[2:, 2:2 + W_dim]


# ==============================================================================
# 3. MAPEAMENTO ZIGZAG & EMPACOTAMENTO BINÁRIO GOLOMB-RICE / RLE / LZ77
# ==============================================================================
def mapear_zigzag(residuos: np.ndarray) -> np.ndarray:
    """Mapeamento bijetivo de Rice: converte inteiros com sinal em não-negativos [0, 1, 2, ...]."""
    r = residuos.astype(np.int32)
    return np.where(r >= 0, 2 * r, -2 * r - 1)


def reverter_zigzag(u: np.ndarray) -> np.ndarray:
    """Inversa exata do mapeamento ZigZag de Rice."""
    u32 = u.astype(np.int32)
    return np.where((u32 & 1) == 0, u32 >> 1, -((u32 + 1) >> 1))


def _empacotar_stream_golomb_rice(u_blocos: list[np.ndarray], ks: list[int]) -> bytes:
    """Empacota múltiplos blocos de inteiros u >= 0 com códigos Golomb-Rice (M = 2^k) num bitstream real."""
    listas_bits = []
    for u, k in zip(u_blocos, ks):
        q = u >> k
        r = u & ((1 << k) - 1)
        comprimentos = (q + 1 + k).astype(np.int32)
        total_bits = int(np.sum(comprimentos))
        bits = np.zeros(total_bits, dtype=np.uint8)

        finais = np.cumsum(comprimentos)
        inicios = finais - comprimentos

        diff_arr = np.zeros(total_bits + 1, dtype=np.int32)
        np.add.at(diff_arr, inicios, 1)
        np.add.at(diff_arr, inicios + q, -1)
        bits[:] = np.cumsum(diff_arr[:-1]).astype(np.uint8)

        for b_idx in range(k):
            shift = k - 1 - b_idx
            pos = inicios + q + 1 + b_idx
            bits[pos] = ((r >> shift) & 1).astype(np.uint8)

        listas_bits.append(bits)

    todos_bits = np.concatenate(listas_bits) if listas_bits else np.array([], dtype=np.uint8)
    return np.packbits(todos_bits).tobytes()


def _empacotar_stream_golomb_rice_pixelwise(u_flat: np.ndarray, k_flat: np.ndarray) -> bytes:
    """Empacota inteiros u >= 0 com um parâmetro k[i] individual por símbolo num bitstream real."""
    u_np = u_flat.astype(np.int32)
    k_np = k_flat.astype(np.int32)
    q = u_np >> k_np
    r = u_np & ((1 << k_np) - 1)
    comprimentos = q + 1 + k_np
    total_bits = int(np.sum(comprimentos))
    bits = np.zeros(total_bits, dtype=np.uint8)

    finais = np.cumsum(comprimentos)
    inicios = finais - comprimentos

    diff_arr = np.zeros(total_bits + 1, dtype=np.int32)
    np.add.at(diff_arr, inicios, 1)
    np.add.at(diff_arr, inicios + q, -1)
    bits[:] = np.cumsum(diff_arr[:-1]).astype(np.uint8)

    max_k = int(np.max(k_np)) if len(k_np) > 0 else 0
    for b_idx in range(max_k):
        mask = k_np > b_idx
        shift = k_np[mask] - 1 - b_idx
        pos = inicios[mask] + q[mask] + 1 + b_idx
        bits[pos] = ((r[mask] >> shift) & 1).astype(np.uint8)

    return np.packbits(bits).tobytes()


def _desempacotar_stream_golomb_rice(payload: bytes, tamanhos_blocos: list[int], ks: list[int]) -> list[np.ndarray]:
    """Desempacota exatamente os inteiros u >= 0 a partir do bitstream Golomb-Rice empacotado."""
    bits_list = np.unpackbits(np.frombuffer(payload, dtype=np.uint8)).tolist()
    idx_zero = bits_list.index
    ptr = 0
    blocos_u = []

    for n_simbolos, k in zip(tamanhos_blocos, ks):
        u_out = [0] * n_simbolos
        if k == 0:
            for i in range(n_simbolos):
                z = idx_zero(0, ptr)
                u_out[i] = z - ptr
                ptr = z + 1
        else:
            for i in range(n_simbolos):
                z = idx_zero(0, ptr)
                q = z - ptr
                ptr = z + 1
                r = 0
                for _ in range(k):
                    r = (r << 1) | bits_list[ptr]
                    ptr += 1
                u_out[i] = (q << k) | r
        blocos_u.append(np.array(u_out, dtype=np.int32))

    return blocos_u


def _codificar_zero_run_rle(u_flat: np.ndarray) -> np.ndarray:
    """
    Codifica corridas consecutivas de zeros em pares (0, run - 1), com run <= 256,
    preservando símbolos não-nulos (> 0) inalterados para descodificação unívoca.
    """
    u_list = u_flat.tolist()
    n = len(u_list)
    tokens = []
    i = 0
    while i < n:
        if u_list[i] == 0:
            run = 1
            while i + run < n and u_list[i + run] == 0 and run < 256:
                run += 1
            tokens.append(0)
            tokens.append(run - 1)
            i += run
        else:
            tokens.append(u_list[i])
            i += 1
    return np.array(tokens, dtype=np.int32)


def _descodificar_zero_run_rle(rle_seq: np.ndarray, total_pixels: int) -> np.ndarray:
    """Reverte a codificação Zero-Run RLE devolvendo exatamente os total_pixels símbolos ZigZag."""
    seq = rle_seq.tolist()
    n = len(seq)
    out = []
    i = 0
    while i < n:
        val = seq[i]
        if val == 0:
            run = seq[i + 1] + 1
            out.extend([0] * run)
            i += 2
        else:
            out.append(val)
            i += 1
    if len(out) != total_pixels:
        raise ValueError(f"Erro RLE: esperados {total_pixels} símbolos, obtidos {len(out)}.")
    return np.array(out, dtype=np.int32)


def _otimizar_ks_e_empacotar_blocos_1d(u_seq: np.ndarray, tam_bloco_1d: int) -> tuple[bytes, bytes]:
    """Divide uma sequência 1D em blocos, escolhe o melhor k in [0..10] por bloco e empacota."""
    n = len(u_seq)
    blocos = []
    ks = []
    for start in range(0, n, tam_bloco_1d):
        bloco = u_seq[start:start + tam_bloco_1d].astype(np.int64)
        melhor_k = 0
        melhor_bits = float("inf")
        for k in range(11):
            bits_k = int(np.sum((bloco >> k) + 1 + k))
            if bits_k < melhor_bits:
                melhor_bits = bits_k
                melhor_k = k
        blocos.append(bloco.astype(np.int32))
        ks.append(melhor_k)

    ks_arr = np.array(ks, dtype=np.uint8)
    if len(ks) % 2 == 1:
        ks_padded = np.append(ks_arr, np.uint8(0))
    else:
        ks_padded = ks_arr
    ks_bytes = ((ks_padded[0::2] << 4) | ks_padded[1::2]).astype(np.uint8).tobytes()
    stream = _empacotar_stream_golomb_rice(blocos, ks)
    return ks_bytes, stream


def codificar_plano_entropia(residuos: np.ndarray, modo_ent: str, tam_bloco: int = 32) -> bytes:
    """Codifica a matriz 2D de resíduos num bloco binário autocontido com cabeçalho próprio."""
    u_2d = mapear_zigzag(residuos)
    H, W = u_2d.shape

    if modo_ent == "LZ77":
        bruto = u_2d.astype("<u2").tobytes()
        comprimido = zlib.compress(bruto, level=6)
        return struct.pack(">I", len(comprimido)) + comprimido

    elif modo_ent == "GR_GLOBAL":
        u_flat = u_2d.ravel().astype(np.int64)
        melhor_k = 0
        melhor_bits = float("inf")
        for k in range(11):
            bits_k = int(np.sum((u_flat >> k) + 1 + k))
            if bits_k < melhor_bits:
                melhor_bits = bits_k
                melhor_k = k
        stream = _empacotar_stream_golomb_rice([u_flat.astype(np.int32)], [melhor_k])
        return struct.pack(">BI", melhor_k, len(stream)) + stream

    elif modo_ent == "GR_BLOCOS":
        blocos = []
        ks = []
        for y in range(0, H, tam_bloco):
            for x in range(0, W, tam_bloco):
                bloco = u_2d[y:y + tam_bloco, x:x + tam_bloco].ravel().astype(np.int64)
                melhor_k = 0
                melhor_bits = float("inf")
                for k in range(11):
                    bits_k = int(np.sum((bloco >> k) + 1 + k))
                    if bits_k < melhor_bits:
                        melhor_bits = bits_k
                        melhor_k = k
                blocos.append(bloco.astype(np.int32))
                ks.append(melhor_k)

        ks_arr = np.array(ks, dtype=np.uint8)
        if len(ks) % 2 == 1:
            ks_padded = np.append(ks_arr, np.uint8(0))
        else:
            ks_padded = ks_arr
        ks_bytes = ((ks_padded[0::2] << 4) | ks_padded[1::2]).astype(np.uint8).tobytes()

        stream = _empacotar_stream_golomb_rice(blocos, ks)
        return struct.pack(">HHI", tam_bloco, len(ks_bytes), len(stream)) + ks_bytes + stream

    elif modo_ent == "RLE_GR_BLOCOS":
        rle_seq = _codificar_zero_run_rle(u_2d.ravel())
        tam_bloco_1d = tam_bloco * tam_bloco
        ks_bytes, stream = _otimizar_ks_e_empacotar_blocos_1d(rle_seq, tam_bloco_1d)
        return (
            struct.pack(">HIII", tam_bloco, len(rle_seq), len(ks_bytes), len(stream))
            + ks_bytes
            + stream
        )

    else:
        raise ValueError(f"Modo entrópico desconhecido: {modo_ent}")


def descodificar_plano_entropia(buf: bytes, offset: int, H: int, W: int, modo_ent: str) -> tuple[np.ndarray, int]:
    """Descodifica um plano de resíduos a partir do buffer binário e devolve (residuos_2d, novo_offset)."""
    if modo_ent == "LZ77":
        (plen,) = struct.unpack_from(">I", buf, offset)
        offset += 4
        bruto = zlib.decompress(buf[offset:offset + plen])
        offset += plen
        u_2d = np.frombuffer(bruto, dtype="<u2").reshape((H, W))
        return reverter_zigzag(u_2d), offset

    elif modo_ent == "GR_GLOBAL":
        k, plen = struct.unpack_from(">BI", buf, offset)
        offset += 5
        payload = buf[offset:offset + plen]
        offset += plen
        u_flat = _desempacotar_stream_golomb_rice(payload, [H * W], [k])[0]
        return reverter_zigzag(u_flat.reshape((H, W))), offset

    elif modo_ent == "GR_BLOCOS":
        tam_bloco, klen, plen = struct.unpack_from(">HHI", buf, offset)
        offset += 8
        ks_bytes = np.frombuffer(buf[offset:offset + klen], dtype=np.uint8)
        offset += klen
        payload = buf[offset:offset + plen]
        offset += plen

        coords = []
        tamanhos = []
        for y in range(0, H, tam_bloco):
            for x in range(0, W, tam_bloco):
                bh = min(tam_bloco, H - y)
                bw = min(tam_bloco, W - x)
                coords.append((y, x, bh, bw))
                tamanhos.append(bh * bw)

        n_blocos = len(coords)
        ks_unpacked = np.empty(klen * 2, dtype=np.uint8)
        ks_unpacked[0::2] = (ks_bytes >> 4) & 0x0F
        ks_unpacked[1::2] = ks_bytes & 0x0F
        ks = ks_unpacked[:n_blocos].tolist()

        blocos_u = _desempacotar_stream_golomb_rice(payload, tamanhos, ks)
        u_2d = np.empty((H, W), dtype=np.int32)
        for (y, x, bh, bw), u_blk in zip(coords, blocos_u):
            u_2d[y:y + bh, x:x + bw] = u_blk.reshape((bh, bw))

        return reverter_zigzag(u_2d), offset

    elif modo_ent == "RLE_GR_BLOCOS":
        tam_bloco, n_rle, klen, plen = struct.unpack_from(">HIII", buf, offset)
        offset += 14
        ks_bytes = np.frombuffer(buf[offset:offset + klen], dtype=np.uint8)
        offset += klen
        payload = buf[offset:offset + plen]
        offset += plen

        tam_bloco_1d = tam_bloco * tam_bloco
        tamanhos = []
        for start in range(0, n_rle, tam_bloco_1d):
            tamanhos.append(min(tam_bloco_1d, n_rle - start))

        n_blocos = len(tamanhos)
        ks_unpacked = np.empty(klen * 2, dtype=np.uint8)
        ks_unpacked[0::2] = (ks_bytes >> 4) & 0x0F
        ks_unpacked[1::2] = ks_bytes & 0x0F
        ks = ks_unpacked[:n_blocos].tolist()

        blocos_rle = _desempacotar_stream_golomb_rice(payload, tamanhos, ks)
        rle_seq = np.concatenate(blocos_rle) if blocos_rle else np.array([], dtype=np.int32)
        u_flat = _descodificar_zero_run_rle(rle_seq, H * W)
        return reverter_zigzag(u_flat.reshape((H, W))), offset

    else:
        raise ValueError(f"Modo entrópico desconhecido: {modo_ent}")


# ==============================================================================
# 4. GOLOMB-RICE ADAPTATIVO CAUSAL PÍXEL A PÍXEL (CONTEXT-ADAPTIVE GR - P4)
# ==============================================================================
def codificar_plano_contexto_gr(plano: np.ndarray, modo_preditor: str) -> bytes:
    """
    Codifica um plano 2D com Context-Adaptive Golomb-Rice causal píxel a píxel:
      - 4 contextos de atividade local baseados em grad = dh + dv (<=8, <=24, <=64, >64).
      - Parâmetro k escolhido antes de cada píxel pela média causal A[c]/N[c] (N * 2^k >= A).
      - Esquecimento exponencial (halving) a cada N_reset = 64 amostras no contexto.
      - Zero overhead de parâmetros k no ficheiro comprimido.
    """
    H, W_dim = plano.shape
    pad = _construir_pad_causal(plano)
    dh, dv = _calcular_gradientes_causais(pad, H, W_dim)
    grad = dh + dv
    ctx_map = np.where(grad <= 8, 0, np.where(grad <= 24, 1, np.where(grad <= 64, 2, 3)))

    res = predizer_plano_encode(plano, modo_preditor)
    u_arr = mapear_zigzag(res)

    res_list = res.ravel().tolist()
    ctx_list = ctx_map.ravel().tolist()
    n_pix = len(res_list)
    k_list = [0] * n_pix

    A0, A1, A2, A3 = 2, 4, 8, 16
    N0, N1, N2, N3 = 1, 1, 1, 1

    for i in range(n_pix):
        ctx = ctx_list[i]
        e = res_list[i]
        ae = -e if e < 0 else e
        if ctx == 0:
            k = 0
            while (N0 << k) < A0 and k < 10:
                k += 1
            k_list[i] = k
            A0 += ae
            N0 += 1
            if N0 >= 64:
                A0 >>= 1
                N0 >>= 1
        elif ctx == 1:
            k = 0
            while (N1 << k) < A1 and k < 10:
                k += 1
            k_list[i] = k
            A1 += ae
            N1 += 1
            if N1 >= 64:
                A1 >>= 1
                N1 >>= 1
        elif ctx == 2:
            k = 0
            while (N2 << k) < A2 and k < 10:
                k += 1
            k_list[i] = k
            A2 += ae
            N2 += 1
            if N2 >= 64:
                A2 >>= 1
                N2 >>= 1
        else:
            k = 0
            while (N3 << k) < A3 and k < 10:
                k += 1
            k_list[i] = k
            A3 += ae
            N3 += 1
            if N3 >= 64:
                A3 >>= 1
                N3 >>= 1

    stream = _empacotar_stream_golomb_rice_pixelwise(u_arr.ravel(), np.array(k_list, dtype=np.int32))
    return struct.pack(">I", len(stream)) + stream


def descodificar_plano_contexto_gr(
    buf: bytes, offset: int, H: int, W_dim: int, modo_preditor: str
) -> tuple[np.ndarray, int]:
    """Descodifica e reconstrói exatamente um plano 2D codificado com Context-Adaptive GR causal."""
    (plen,) = struct.unpack_from(">I", buf, offset)
    offset += 4
    payload = buf[offset:offset + plen]
    offset += plen

    bits_list = np.unpackbits(np.frombuffer(payload, dtype=np.uint8)).tolist()
    idx_zero = bits_list.index
    ptr = 0

    A = [2, 4, 8, 16]
    N_cnt = [1, 1, 1, 1]

    plano_out = np.zeros((H, W_dim), dtype=np.int32)
    prev_row = [0] * (W_dim + 3)
    prev2_row = [0] * (W_dim + 3)
    rnd = round

    for y in range(H):
        cur_row = [0] * (W_dim + 3)
        for x in range(W_dim):
            w = cur_row[x + 1]
            ww = cur_row[x]
            n = prev_row[x + 2]
            nw = prev_row[x + 1]
            ne = prev_row[x + 3]
            nn = prev2_row[x + 2]
            nne = prev2_row[x + 3]

            t1 = w - ww
            t2 = n - nw
            t3 = ne - n
            dh = (-t1 if t1 < 0 else t1) + (-t2 if t2 < 0 else t2) + (-t3 if t3 < 0 else t3)

            t4 = w - nw
            t5 = n - nn
            t6 = ne - nne
            dv = (-t4 if t4 < 0 else t4) + (-t5 if t5 < 0 else t5) + (-t6 if t6 < 0 else t6)

            grad = dh + dv
            c = 0 if grad <= 8 else (1 if grad <= 24 else (2 if grad <= 64 else 3))

            ac = A[c]
            nc = N_cnt[c]
            k = 0
            while (nc << k) < ac and k < 10:
                k += 1

            z = idx_zero(0, ptr)
            q = z - ptr
            ptr = z + 1
            if k == 0:
                u = q
            else:
                r = 0
                for _ in range(k):
                    r = (r << 1) | bits_list[ptr]
                    ptr += 1
                u = (q << k) | r

            e = (u >> 1) if (u & 1) == 0 else -((u + 1) >> 1)

            if modo_preditor == "NONE":
                pred = 0
            elif modo_preditor == "SUB":
                pred = w
            elif modo_preditor == "UP":
                pred = n
            elif modo_preditor == "AVERAGE":
                pred = (w + n) >> 1
            elif modo_preditor == "PAETH":
                p = w + n - nw
                d1 = p - w
                pa = -d1 if d1 < 0 else d1
                d2 = p - n
                pb = -d2 if d2 < 0 else d2
                d3 = p - nw
                pc = -d3 if d3 < 0 else d3
                pred = w if (pa <= pb and pa <= pc) else (n if pb <= pc else nw)
            elif modo_preditor == "MED":
                mx = w if w >= n else n
                mn = w if w <= n else n
                pred = mn if nw >= mx else (mx if nw <= mn else (w + n - nw))
            elif modo_preditor == "GAP":
                diff = dv - dh
                if diff > 80:
                    pred = w
                elif diff < -80:
                    pred = n
                else:
                    pf = (w + n) * 0.5 + (ne - nw) * 0.25
                    if diff > 32:
                        pf = (pf + w) * 0.5
                    elif diff > 8:
                        pf = (3.0 * pf + w) * 0.25
                    elif diff < -32:
                        pf = (pf + n) * 0.5
                    elif diff < -8:
                        pf = (3.0 * pf + n) * 0.25
                    pred = rnd(pf)
            else:
                raise ValueError(f"Modo de preditor desconhecido: {modo_preditor}")

            val = pred + e
            cur_row[x + 2] = val

            A[c] += (-e if e < 0 else e)
            N_cnt[c] += 1
            if N_cnt[c] >= 64:
                A[c] >>= 1
                N_cnt[c] >>= 1

        cur_row[2 + W_dim] = cur_row[1 + W_dim]
        plano_out[y] = cur_row[2:2 + W_dim]
        prev2_row = prev_row
        prev_row = cur_row

    return plano_out, offset


# ==============================================================================
# 5. API PRINCIPAL DO CODEC: ARRAY <-> BYTES BINÁRIOS (.TICODEC) & FICHEIROS
# ==============================================================================
def comprimir_array_para_bytes(
    img: np.ndarray,
    modo_preditor: str = "GAP",
    modo_entropia: str = "GR_CONTEXTO",
    tam_bloco: int = 32,
) -> bytes:
    """Comprime uma imagem numpy uint8 por planos de cor independentes para um bitstream (.ticodec)."""
    planos = separar_planos_cor(img)
    H, W = planos[0].shape
    C = len(planos)

    # Cabeçalho de 12 bytes: MAGIC(4) + VERSION(1) + H(2) + W(2) + C(1) + PRED(1) + ENT(1)
    header = struct.pack(
        ">4sBHHBBB",
        MAGIC_BYTES,
        VERSION,
        H,
        W,
        C,
        MODOS_PRED[modo_preditor],
        MODOS_ENT[modo_entropia],
    )

    partes = [header]
    for p in planos:
        if modo_entropia == "GR_CONTEXTO":
            partes.append(codificar_plano_contexto_gr(p, modo_preditor))
        else:
            res = predizer_plano_encode(p, modo_preditor)
            partes.append(codificar_plano_entropia(res, modo_entropia, tam_bloco))

    return b"".join(partes)


def descomprimir_bytes_para_array(buf: bytes) -> np.ndarray:
    """Descomprime um bitstream binário (.ticodec) de volta para o array numpy uint8 exato."""
    magic, version, H, W, C, p_id, e_id = struct.unpack_from(">4sBHHBBB", buf, 0)
    if magic != MAGIC_BYTES:
        raise ValueError("Ficheiro inválido: assinatura mágica 'TIC2' ausente.")
    if version != VERSION:
        raise ValueError(f"Versão de formato não suportada: {version}")

    modo_preditor = MODOS_PRED_INV[p_id]
    modo_entropia = MODOS_ENT_INV[e_id]

    offset = 12
    planos_rec = []
    for _ in range(C):
        if modo_entropia == "GR_CONTEXTO":
            plano, offset = descodificar_plano_contexto_gr(buf, offset, H, W, modo_preditor)
        else:
            res, offset = descodificar_plano_entropia(buf, offset, H, W, modo_entropia)
            plano = reconstruir_plano_decode(res, modo_preditor)
        planos_rec.append(plano)

    return juntar_planos_cor(planos_rec)


def encode(filename_input: str | Path, filename_output: str | Path, pipeline: str = "P4") -> dict:
    """API de compressão de ficheiro (Ponto 10a do enunciado)."""
    if pipeline not in PIPELINES:
        raise ValueError(f"Pipeline '{pipeline}' inválida. Opções: {list(PIPELINES.keys())}")

    modo_pred, modo_ent, tam_bloco = PIPELINES[pipeline]
    img_pil = Image.open(filename_input)
    if img_pil.mode == "RGBA":
        img_pil = img_pil.convert("RGB")
    img = np.array(img_pil, dtype=np.uint8)

    bitstream = comprimir_array_para_bytes(img, modo_pred, modo_ent, tam_bloco)
    Path(filename_output).write_bytes(bitstream)

    return {
        "pipeline": pipeline,
        "bytes_originais": int(img.size),
        "bytes_comprimidos": len(bitstream),
        "bitrate_bpc": (len(bitstream) * 8.0) / img.size,
    }


def decode(filename_input: str | Path, filename_output: str | Path) -> np.ndarray:
    """API de descompressão de ficheiro (Ponto 10b do enunciado)."""
    bitstream = Path(filename_input).read_bytes()
    img_rec = descomprimir_bytes_para_array(bitstream)
    Image.fromarray(img_rec).save(filename_output)
    return img_rec