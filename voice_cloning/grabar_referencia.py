#!/usr/bin/env python3
"""
BASTON - Script para grabar la muestra de referencia de voz.
Graba ~15 segundos de audio del micrófono para usar como referencia
en la clonación de voz con XTTS-v2.

Uso:
  python grabar_referencia.py
  python grabar_referencia.py --duracion 20 --nombre mi_voz.wav
"""

import argparse
import sys
import numpy as np
from pathlib import Path

SAMPLE_RATE = 22050  # XTTS-v2 prefiere 22050 Hz


def grabar(duracion: int, output: str):
    try:
        import sounddevice as sd
        import soundfile as sf
    except ImportError:
        print("Instala dependencias: pip install sounddevice soundfile")
        sys.exit(1)

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 50)
    print("  BASTON - Grabación de muestra de voz")
    print("=" * 50)
    print()
    print("  INSTRUCCIONES para mejor clonación:")
    print("  - Habla de forma natural en español")
    print("  - Lee un párrafo cualquiera en voz alta")
    print("  - Evita ruido de fondo")
    print("  - Mantén distancia constante al micrófono")
    print()
    print(f"  Duración: {duracion} segundos")
    print(f"  Archivo:  {output_path}")
    print()

    input("  Presiona ENTER cuando estés listo para grabar...")
    print()
    print(f"  GRABANDO... (habla durante {duracion} segundos)")
    print("  " + "█" * 40)

    audio = sd.rec(
        int(duracion * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype='float32'
    )
    sd.wait()

    print("  GRABACIÓN COMPLETADA")
    print()

    # Normalizar
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max_val * 0.9

    # Eliminar silencios al inicio y final
    threshold = 0.01
    nonzero = np.where(np.abs(audio.flatten()) > threshold)[0]
    if len(nonzero) > 0:
        start = max(0, nonzero[0] - int(SAMPLE_RATE * 0.1))
        end = min(len(audio), nonzero[-1] + int(SAMPLE_RATE * 0.1))
        audio = audio[start:end]

    sf.write(str(output_path), audio, SAMPLE_RATE)

    duracion_real = len(audio) / SAMPLE_RATE
    print(f"  Guardado: {output_path} ({duracion_real:.1f}s)")
    print()
    print("  Siguiente paso:")
    print(f"    python clonar_voz.py --metodo xtts --referencia {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Grabar muestra de voz para clonación")
    parser.add_argument("--duracion", type=int, default=15,
                        help="Duración en segundos (default: 15)")
    parser.add_argument("--nombre", type=str, default="referencia_voz.wav",
                        help="Nombre del archivo (default: referencia_voz.wav)")
    args = parser.parse_args()

    grabar(args.duracion, args.nombre)


if __name__ == "__main__":
    main()
