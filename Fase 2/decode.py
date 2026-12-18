#!/usr/bin/env python3
"""
Programa CLI de descompressão TIC3 (Ponto 10b do Enunciado):
Sintaxe:
    python decode.py NomeficheiroEntrada NomeFicheiroSaida
"""
import argparse
import time
from pathlib import Path

from codec_core import decode, inspecionar_cabecalho_tic3


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="decode",
        description="Descomprime um ficheiro .ticodec (formato TIC3) para imagem sem perdas.",
    )
    parser.add_argument("filename_input", help="Caminho do ficheiro comprimido (.ticodec)")
    parser.add_argument("filename_output", help="Caminho da imagem reconstruída de saída (.tiff, .png, .bmp)")
    args = parser.parse_args()

    info = inspecionar_cabecalho_tic3(Path(args.filename_input).read_bytes())

    t0 = time.perf_counter()
    img = decode(args.filename_input, args.filename_output)
    dt = time.perf_counter() - t0

    print(
        f"[DECODE OK] {args.filename_input} -> {args.filename_output} | "
        f"TIC3: {info['combo']} | Dimensões: {img.shape} | Tempo: {dt:.3f}s"
    )


if __name__ == "__main__":
    main()