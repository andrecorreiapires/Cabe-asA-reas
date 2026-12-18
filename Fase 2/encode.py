#!/usr/bin/env python3
"""
Programa CLI de compressão (Ponto 10a do Enunciado):
Sintaxe:
    python encode.py NomeficheiroEntrada NomeFicheiroSaida [--pipeline P4]
"""
import argparse
import sys
import time
from codec_core import encode, PIPELINES


def main():
    parser = argparse.ArgumentParser(
        prog="encode",
        description="Comprime uma imagem sem perdas usando o codec da Fase 2.",
    )
    parser.add_argument("filename_input", help="Caminho da imagem de entrada (.tiff, .png, etc.)")
    parser.add_argument("filename_output", help="Caminho do ficheiro comprimido de saída (.ticodec)")
    parser.add_argument(
        "--pipeline",
        default="P4",
        choices=list(PIPELINES.keys()),
        help="Pipeline de compressão a utilizar (por omissão: P4)",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    stats = encode(args.filename_input, args.filename_output, pipeline=args.pipeline)
    dt = time.perf_counter() - t0

    print(
        f"[ENCODE OK] {args.filename_input} -> {args.filename_output} | "
        f"Pipeline: {stats['pipeline']} | Tamanho: {stats['bytes_comprimidos']} bytes "
        f"({stats['bitrate_bpc']:.3f} bpc) | Tempo: {dt:.3f}s"
    )


if __name__ == "__main__":
    main()
