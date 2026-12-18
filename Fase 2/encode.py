#!/usr/bin/env python3
"""
Programa CLI de compressão TIC3 (Ponto 10a do Enunciado):
Sintaxe:
    python encode.py NomeficheiroEntrada NomeFicheiroSaida [--pipeline RCT_AVG_BLK]
    python encode.py entrada.tiff saida.ticodec --transformada RCT --preditor AVERAGE --codificador GR_BLOCOS
"""
import argparse
import time

from codec_core import (
    CODIFICADORES,
    DEFAULT_PIPELINE,
    PIPELINES,
    PREDITORES,
    TAMANHO_BLOCO,
    TRANSFORMADAS,
    encode,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="encode",
        description="Comprime uma imagem sem perdas usando o codec TIC3.",
    )
    parser.add_argument("filename_input", help="Caminho da imagem de entrada (.tiff, .png, .bmp, etc.)")
    parser.add_argument("filename_output", help="Caminho do ficheiro comprimido de saída (.ticodec)")
    parser.add_argument(
        "--pipeline",
        default=DEFAULT_PIPELINE,
        choices=list(PIPELINES.keys()),
        help=f"Pipeline predefinida a utilizar (por omissão: {DEFAULT_PIPELINE} = RCT+AVERAGE+GR_BLOCOS).",
    )
    parser.add_argument(
        "--transformada",
        choices=TRANSFORMADAS,
        default=None,
        help="Substitui a transformada de cor (requer --preditor e --codificador).",
    )
    parser.add_argument(
        "--preditor",
        choices=PREDITORES,
        default=None,
        help="Substitui o preditor espacial (requer --transformada e --codificador).",
    )
    parser.add_argument(
        "--codificador",
        choices=CODIFICADORES,
        default=None,
        help="Substitui o codificador entrópico (requer --transformada e --preditor).",
    )
    parser.add_argument(
        "--bloco",
        type=int,
        default=TAMANHO_BLOCO,
        help=f"Tamanho de bloco BxB para GR_BLOCOS (1..255, por omissão: {TAMANHO_BLOCO}).",
    )
    args = parser.parse_args()

    manual = (args.transformada, args.preditor, args.codificador)
    if any(v is not None for v in manual) and not all(v is not None for v in manual):
        parser.error("Ao definir componentes manualmente, indica --transformada, --preditor e --codificador em conjunto.")

    t0 = time.perf_counter()
    stats = encode(
        args.filename_input,
        args.filename_output,
        pipeline=args.pipeline,
        transformada=args.transformada,
        preditor=args.preditor,
        codificador=args.codificador,
        tam_bloco=args.bloco,
    )
    dt = time.perf_counter() - t0

    bloco_info = f" ({stats['tam_bloco']}x{stats['tam_bloco']})" if stats["tam_bloco"] is not None else ""
    print(
        f"[ENCODE OK] {args.filename_input} -> {args.filename_output} | "
        f"TIC3: {stats['combo']}{bloco_info} | "
        f"Tamanho: {stats['bytes_comprimidos']} bytes "
        f"({stats['bitrate_bpc']:.3f} bpc, rácio {stats['racio_compressao']:.3f}x) | "
        f"Tempo: {dt:.3f}s"
    )


if __name__ == "__main__":
    main()