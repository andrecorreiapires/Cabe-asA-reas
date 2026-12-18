#!/usr/bin/env python3
"""
Programa CLI de descompressão (Ponto 10b do Enunciado):
Sintaxe:
    python decode.py NomeficheiroEntrada NomeFicheiroSaida
"""
import argparse
import time
from codec_core import decode


def main():
    parser = argparse.ArgumentParser(
        prog="decode",
        description="Descomprime um ficheiro .ticodec para imagem sem perdas.",
    )
    parser.add_argument("filename_input", help="Caminho do ficheiro comprimido (.ticodec)")
    parser.add_argument("filename_output", help="Caminho da imagem reconstruída de saída (.tiff, .png)")
    args = parser.parse_args()

    t0 = time.perf_counter()
    img = decode(args.filename_input, args.filename_output)
    dt = time.perf_counter() - t0

    print(
        f"[DECODE OK] {args.filename_input} -> {args.filename_output} | "
        f"Dimensões: {img.shape} | Tempo: {dt:.3f}s"
    )


if __name__ == "__main__":
    main()
