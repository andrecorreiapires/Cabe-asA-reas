#!/usr/bin/env python3
"""
Programa CLI de compressão TIC3 (Ponto 10a do Enunciado):
Sintaxe:
    python encode.py entrada.tiff saida.ticodec
    python encode.py entrada.tiff saida.ticodec --pipeline AUTO --auto-espaco todos --mostrar-candidatas
    python encode.py entrada.tiff saida.ticodec --pipeline RCT_AVG_BLK
    python encode.py entrada.tiff saida.ticodec --transformada RCT --preditor AVERAGE --codificador GR_BLOCOS
"""
import argparse
import sys
import time

from codec_core import (
    AUTO_ESPACOS,
    CODIFICADORES,
    DEFAULT_AUTO_ESPACO,
    DEFAULT_PIPELINE,
    PIPELINES,
    PREDITORES,
    TAMANHO_BLOCO,
    TRANSFORMADAS,
    encode,
)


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
        prog="encode",
        description="Comprime uma imagem sem perdas usando o codec TIC3 (seleção AUTO por omissão).",
    )
    parser.add_argument("filename_input", help="Caminho da imagem de entrada (.tiff, .png, .bmp, etc.)")
    parser.add_argument("filename_output", help="Caminho do ficheiro comprimido de saída (.ticodec)")
    parser.add_argument(
        "--pipeline",
        default=DEFAULT_PIPELINE,
        choices=["AUTO"] + list(PIPELINES.keys()),
        help=(
            f"Pipeline a utilizar (por omissão: {DEFAULT_PIPELINE}, seleção automática por imagem "
            "pelo menor tamanho real em bytes)."
        ),
    )
    parser.add_argument(
        "--auto-espaco",
        default=DEFAULT_AUTO_ESPACO,
        choices=AUTO_ESPACOS,
        help=(
            f"Conjunto de candidatas em modo AUTO (por omissão: {DEFAULT_AUTO_ESPACO} = 9 pipelines "
            "TIC3 [7 únicas se C=1]; 'todos' = 60 combinações [20 se C=1])."
        ),
    )
    parser.add_argument(
        "--mostrar-candidatas",
        action="store_true",
        help="Mostra a ordenação das candidatas avaliadas em modo AUTO.",
    )
    parser.add_argument(
        "--transformada",
        choices=TRANSFORMADAS,
        default=None,
        help="Substitui a transformada de cor (requer --preditor e --codificador; sobrepõe --pipeline).",
    )
    parser.add_argument(
        "--preditor",
        choices=PREDITORES,
        default=None,
        help="Substitui o preditor espacial (requer --transformada e --codificador; sobrepõe --pipeline).",
    )
    parser.add_argument(
        "--codificador",
        choices=CODIFICADORES,
        default=None,
        help="Substitui o codificador entrópico (requer --transformada e --preditor; sobrepõe --pipeline).",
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
        parser.error(
            "Ao definir componentes manualmente, indica --transformada, --preditor e --codificador em conjunto."
        )

    t0 = time.perf_counter()
    stats = encode(
        args.filename_input,
        args.filename_output,
        pipeline=args.pipeline,
        transformada=args.transformada,
        preditor=args.preditor,
        codificador=args.codificador,
        tam_bloco=args.bloco,
        auto_espaco=args.auto_espaco,
    )
    dt = time.perf_counter() - t0

    bloco_info = f" ({stats['tam_bloco']}x{stats['tam_bloco']})" if stats["tam_bloco"] is not None else ""
    if stats["modo_selecao"] == "AUTO":
        modo_info = f"AUTO[{stats['auto_espaco']}, {stats['n_candidatas']} avaliadas] -> "
    else:
        modo_info = ""

    print(
        f"[ENCODE OK] {args.filename_input} -> {args.filename_output} | "
        f"TIC3: {modo_info}{stats['combo']}{bloco_info} | "
        f"Tamanho: {stats['bytes_comprimidos']} bytes "
        f"({stats['bitrate_bpc']:.3f} bpc, rácio {stats['racio_compressao']:.3f}x) | "
        f"Tempo: {dt:.3f}s"
    )

    if args.mostrar_candidatas and stats["candidatas"]:
        best_bytes = stats["bytes_comprimidos"]
        print(f"\nRanking das {stats['n_candidatas']} candidatas avaliadas:")
        for idx, cnd in enumerate(stats["candidatas"], start=1):
            delta = cnd["bytes_comprimidos"] - best_bytes
            marca = " *" if idx == 1 else ""
            print(
                f"  {idx:>2}. {cnd['combo']:<28} | "
                f"{cnd['bytes_comprimidos']:>10,} B (+{delta:>8,} B) | "
                f"{cnd['bitrate_bpc']:.4f} bpc | {cnd['tempo_enc_s']:.3f}s{marca}"
            )


if __name__ == "__main__":
    main()