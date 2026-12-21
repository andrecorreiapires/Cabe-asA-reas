#!/usr/bin/env python3
"""
Programa CLI de descompressão TIC3 (Ponto 10b do Enunciado):
Sintaxe:
    python decode.py NomeficheiroEntrada NomeFicheiroSaida
"""
import argparse
import sys
import time

from codec_core import TIC3_HEADER_SIZE, decode, inspecionar_cabecalho_tic3


def main() -> None:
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

    parser = argparse.ArgumentParser(
        prog="decode",
        description="Descomprime um ficheiro .ticodec (formato TIC3) para imagem sem perdas.",
    )
    parser.add_argument("filename_input", help="Caminho do ficheiro comprimido (.ticodec)")
    parser.add_argument("filename_output", help="Caminho da imagem reconstruída de saída (.tiff, .png, .bmp)")
    args = parser.parse_args()

    # Lê apenas os 13 bytes do cabeçalho para não duplicar a leitura integral do ficheiro.
    with open(args.filename_input, "rb") as f:
        cabecalho = f.read(TIC3_HEADER_SIZE)
    info = inspecionar_cabecalho_tic3(cabecalho)

    t0 = time.perf_counter()
    img = decode(args.filename_input, args.filename_output)
    dt = time.perf_counter() - t0

    print(
        f"[DECODE OK] {args.filename_input} -> {args.filename_output} | "
        f"TIC3: {info['combo']} | Dimensões: {img.shape} | Tempo: {dt:.3f}s"
    )


if __name__ == "__main__":
    main()