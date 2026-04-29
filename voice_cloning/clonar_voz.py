#!/usr/bin/env python3
import argparse
import os
import sys
import subprocess
import numpy as np
from pathlib import Path
from datetime import datetime

# ============================================================
# Frases del bastón (DEBEN coincidir con tts_engine.h)
# ============================================================
FRASES = {
    "TTS_BIENVENIDO":      "Dispositivo activado",
    "TTS_CONECTANDO":      "Conectando",
    "TTS_CONECTADO":       "Conexión establecida",
    "TTS_BATERIA_INFO":    "Nivel de batería",
    "TTS_ESTADO_OK":       "Sistema funcionando correctamente",
    "TTS_ESTADO_ERROR":    "Se detectó un problema",
    "TTS_APAGANDO":        "Apagando sistema",
    "TTS_NO_ENTENDI":      "No entendí el comando",
    "TTS_OBSTACULO_CERCA": "Obstáculo detectado",
}

FRASES_BATERIA = {
    f"TTS_BAT_{p}": f"{p} por ciento"
    for p in [5, 10, 30, 50, 60, 80, 100]
}

OUTPUT_SAMPLE_RATE = 16000
OUTPUT_DIR = Path("output_audio")
CONVERTED_DIR = Path("converted_references")
METRICS_DIR = Path("metricas")
HEADER_OUTPUT = Path("../firmware/baston_ai/audio_data.h")

SUPPORTED_FORMATS = {
    '.ogg', '.mp3', '.m4a', '.flac', '.aac', '.wma', '.opus',
    '.wav', '.aiff', '.amr', '.webm', '.3gp', '.mp4'
}


def ensure_dirs():
    for d in [OUTPUT_DIR, CONVERTED_DIR, METRICS_DIR]:
        d.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONVERSIÓN UNIVERSAL DE AUDIO
# Acepta OGG, MP3, M4A, FLAC, AAC, WMA, OPUS, WAV, etc.
# ============================================================

def detectar_ffmpeg():
    """Verifica si ffmpeg está instalado."""
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        return True
    except (FileNotFoundError, subprocess.CalledProcessError):
        return False


def convertir_audio_universal(input_path: str, output_path: str = None,
                               sr: int = OUTPUT_SAMPLE_RATE) -> str:
    ## Acepta cualquier formato
    input_path = Path(input_path)
    
    if not input_path.exists():
        print(f"  ERROR: No se encuentra: {input_path}")
        sys.exit(1)
    
    ext = input_path.suffix.lower()
    if ext not in SUPPORTED_FORMATS:
        print(f"  AVISO: Formato '{ext}' no probado, intentando...")
    
    if output_path is None:
        output_path = CONVERTED_DIR / f"{input_path.stem}_converted.wav"
    else:
        output_path = Path(output_path)
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Si ya es WAV correcto
    if ext == '.wav' and verificar_wav(input_path, sr):
        print(f"  '{input_path.name}' ya es WAV {sr}Hz mono - OK")
        if str(input_path.resolve()) != str(output_path.resolve()):
            import shutil
            shutil.copy2(str(input_path), str(output_path))
        return str(output_path)
    
    print(f"  Convirtiendo '{input_path.name}' ({ext}) -> WAV {sr}Hz mono...")
    
    # Método 1: ffmpeg
    if detectar_ffmpeg():
        try:
            cmd = [
                "ffmpeg", "-y", "-i", str(input_path),
                "-ar", str(sr), "-ac", "1",
                "-sample_fmt", "s16", "-acodec", "pcm_s16le",
                str(output_path)
            ]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode == 0 and output_path.exists():
                dur = obtener_duracion(output_path)
                print(f"    OK (ffmpeg) - {dur:.1f}s")
                return str(output_path)
        except Exception as e:
            print(f"    ffmpeg error: {e}")
    
    # Método 2: pydub
    try:
        from pydub import AudioSegment
        sound = AudioSegment.from_file(str(input_path))
        sound = sound.set_frame_rate(sr).set_channels(1).set_sample_width(2)
        sound.export(str(output_path), format="wav")
        dur = obtener_duracion(output_path)
        print(f"    OK (pydub) - {dur:.1f}s")
        return str(output_path)
    except ImportError:
        pass
    except Exception as e:
        print(f"    pydub error: {e}")
    
    # Método 3: librosa
    try:
        import librosa
        import soundfile as sf
        audio, _ = librosa.load(str(input_path), sr=sr, mono=True)
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            audio = audio / max_val * 0.9
        sf.write(str(output_path), audio, sr, subtype='PCM_16')
        print(f"    OK (librosa) - {len(audio)/sr:.1f}s")
        return str(output_path)
    except ImportError:
        pass
    except Exception as e:
        print(f"    librosa error: {e}")
    
    print("  ERROR: No se pudo convertir.")
    print("    Windows: winget install ffmpeg")
    sys.exit(1)


def verificar_wav(path, sr_esperado):
    try:
        import wave
        with wave.open(str(path), 'rb') as wf:
            return (wf.getframerate() == sr_esperado and
                    wf.getnchannels() == 1 and wf.getsampwidth() == 2)
    except Exception:
        return False


def obtener_duracion(wav_path):
    try:
        import wave
        with wave.open(str(wav_path), 'rb') as wf:
            return wf.getnframes() / wf.getframerate()
    except Exception:
        return 0.0


def concatenar_audios(rutas_wav: list, output_path: str, sr: int = OUTPUT_SAMPLE_RATE):
    """Concatena múltiples WAVs en uno (para referencia XTTS con varios audios)."""
    import wave
    all_frames = b""
    for ruta in rutas_wav:
        with wave.open(str(ruta), 'rb') as wf:
            all_frames += wf.readframes(wf.getnframes())
    with wave.open(str(output_path), 'wb') as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(sr)
        out.writeframes(all_frames)
    dur = len(all_frames) / (2 * sr)
    print(f"  Concatenados -> {Path(output_path).name} ({dur:.1f}s)")
    return str(output_path)


# ============================================================
# MÉTODOS DE GENERACIÓN TTS
# ============================================================

def generar_con_xtts(frases: dict, referencia: str):
    """Clonación de voz real con XTTS-v2."""
    try:
        from TTS.api import TTS
    except ImportError:
        print("ERROR: pip install TTS (requiere Python 3.9-3.11, ~4GB VRAM)")
        sys.exit(1)

    print("[XTTS] Cargando modelo...")
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tts = tts.to(device)
    print(f"[XTTS] Dispositivo: {device} | Referencia: {referencia}")
    print(f"[XTTS] Generando {len(frases)} frases...\n")

    archivos = {}
    for nombre, texto in frases.items():
        out = OUTPUT_DIR / f"{nombre.lower()}.wav"
        print(f"  \"{texto}\" -> {out.name}", end=" ... ")
        tts.tts_to_file(text=texto, speaker_wav=referencia,
                        language="es", file_path=str(out))
        convertir_audio_universal(str(out), str(out))
        archivos[nombre] = out
        print("OK")
    return archivos


def generar_con_edge_tts(frases: dict, voz: str = "es-CO-GonzaloNeural"):
    """Microsoft Edge TTS (gratis, sin GPU)."""
    try:
        import edge_tts
        import asyncio
    except ImportError:
        print("ERROR: pip install edge-tts")
        sys.exit(1)

    print(f"[EDGE-TTS] Voz: {voz}")
    print(f"[EDGE-TTS] Generando {len(frases)} frases...\n")
    archivos = {}

    async def generar():
        for nombre, texto in frases.items():
            out = OUTPUT_DIR / f"{nombre.lower()}.wav"
            mp3 = OUTPUT_DIR / f"{nombre.lower()}.mp3"
            print(f"  \"{texto}\" -> {out.name}", end=" ... ")
            communicate = edge_tts.Communicate(texto, voz)
            await communicate.save(str(mp3))
            convertir_audio_universal(str(mp3), str(out))
            mp3.unlink(missing_ok=True)
            archivos[nombre] = out
            print("OK")

    asyncio.run(generar())
    return archivos


def generar_con_gtts(frases: dict):
    """Google TTS (backup)."""
    try:
        from gtts import gTTS
    except ImportError:
        print("ERROR: pip install gTTS")
        sys.exit(1)

    print(f"[gTTS] Generando {len(frases)} frases...\n")
    archivos = {}
    for nombre, texto in frases.items():
        mp3 = OUTPUT_DIR / f"{nombre.lower()}.mp3"
        out = OUTPUT_DIR / f"{nombre.lower()}.wav"
        print(f"  \"{texto}\" -> {out.name}", end=" ... ")
        tts = gTTS(text=texto, lang='es', tld='com.co')
        tts.save(str(mp3))
        convertir_audio_universal(str(mp3), str(out))
        mp3.unlink(missing_ok=True)
        archivos[nombre] = out
        print("OK")
    return archivos


# ============================================================
# MÉTRICAS DE EVALUACIÓN
# ============================================================

def cargar_audio_float(wav_path):
    """Carga WAV como float32 normalizado."""
    try:
        import soundfile as sf
        audio, sr = sf.read(str(wav_path), dtype='float32')
        if len(audio.shape) > 1:
            audio = audio[:, 0]
        if sr != OUTPUT_SAMPLE_RATE:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=OUTPUT_SAMPLE_RATE)
        return audio
    except ImportError:
        import wave
        with wave.open(str(wav_path), 'rb') as wf:
            raw = wf.readframes(wf.getnframes())
            return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def calcular_snr(audio):
    frame_len = 512
    n_frames = len(audio) // frame_len
    if n_frames < 4:
        return 0.0
    energias = np.array([np.mean(audio[i*frame_len:(i+1)*frame_len]**2) for i in range(n_frames)])
    umbral = np.percentile(energias, 20)
    ruido = np.mean(energias[energias <= umbral]) + 1e-10
    senal = np.mean(energias[energias > umbral]) + 1e-10
    return float(10 * np.log10(senal / ruido))


def calcular_silencio(audio, umbral=0.01):
    return float(np.sum(np.abs(audio) < umbral) / len(audio) * 100)


def calcular_rango_dinamico(audio):
    frame_len = 512
    rms_frames = []
    for i in range(0, len(audio) - frame_len, frame_len):
        rms = np.sqrt(np.mean(audio[i:i+frame_len]**2))
        if rms > 0.001:
            rms_frames.append(rms)
    if len(rms_frames) < 2:
        return 0.0
    arr = np.array(rms_frames)
    return float(20 * np.log10(np.max(arr) / (np.min(arr) + 1e-10)))


def calcular_zcr(audio):
    return float(np.mean(np.sign(audio[:-1]) != np.sign(audio[1:])))


def evaluar_audio(archivos: dict, referencia_wav: str = None):
    """
    Evaluación completa de calidad con métricas e informe gráfico.
    """
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.gridspec import GridSpec
    except ImportError:
        print("AVISO: pip install matplotlib para gráficas")
        plt = None

    print("\n" + "=" * 60)
    print("  INFORME DE EVALUACIÓN DE CALIDAD")
    print("=" * 60)

    resultados = {}
    for nombre, wav_path in archivos.items():
        audio = cargar_audio_float(wav_path)
        if audio is None:
            continue
        m = {
            'duracion_s': len(audio) / OUTPUT_SAMPLE_RATE,
            'snr_db': calcular_snr(audio),
            'rms': float(np.sqrt(np.mean(audio**2))),
            'silencio_pct': calcular_silencio(audio),
            'rango_dinamico_db': calcular_rango_dinamico(audio),
            'zcr': calcular_zcr(audio),
        }
        resultados[nombre] = m
        texto = FRASES.get(nombre, nombre)
        print(f"\n  [{nombre}] \"{texto}\"")
        print(f"    Duración:  {m['duracion_s']:.2f}s | SNR: {m['snr_db']:.1f}dB | "
              f"RMS: {m['rms']:.4f} | Silencio: {m['silencio_pct']:.1f}%")

    # Resumen
    snrs = [m['snr_db'] for m in resultados.values()]
    durs = [m['duracion_s'] for m in resultados.values()]
    calidad = ("EXCELENTE" if np.mean(snrs) > 30 else "BUENA" if np.mean(snrs) > 20
               else "ACEPTABLE" if np.mean(snrs) > 10 else "BAJA")

    print(f"\n{'─'*60}")
    print(f"  RESUMEN: {len(resultados)} frases | SNR prom: {np.mean(snrs):.1f}dB | "
          f"Total: {np.sum(durs):.1f}s | Flash: {np.sum(durs)*OUTPUT_SAMPLE_RATE*2/1024:.1f}KB")
    print(f"  Calidad: {calidad}")

    if plt is not None:
        _generar_graficas(archivos, resultados, referencia_wav, plt)

    _guardar_reporte(resultados)
    return resultados


def _generar_graficas(archivos, resultados, referencia_wav, plt):
    nombres = list(archivos.keys())
    n_frases = len(nombres)
    ncols = min(3, n_frases)
    nrows = (n_frases + ncols - 1) // ncols

    # 1. Espectrogramas
    fig, axes = plt.subplots(nrows, ncols, figsize=(5*ncols, 3.5*nrows))
    fig.suptitle("Espectrogramas Mel – Frases Generadas", fontsize=13, fontweight='bold')
    if n_frases == 1:
        axes = np.array([axes])
    axes_flat = axes.flat if hasattr(axes, 'flat') else [axes]
    for idx, ax in enumerate(axes_flat):
        if idx < n_frases:
            audio = cargar_audio_float(archivos[nombres[idx]])
            if audio is not None:
                ax.specgram(audio, NFFT=512, Fs=OUTPUT_SAMPLE_RATE, noverlap=256, cmap='magma')
                ax.set_title(FRASES.get(nombres[idx], nombres[idx])[:28], fontsize=8)
                ax.tick_params(labelsize=6)
        else:
            ax.set_visible(False)
    plt.tight_layout()
    plt.savefig(str(METRICS_DIR / "espectrogramas.png"), dpi=150)
    plt.close()
    print(f"  Gráfica: {METRICS_DIR / 'espectrogramas.png'}")

    # 2. Métricas de calidad por frase (barras)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Métricas de Calidad por Frase", fontsize=13, fontweight='bold')
    labels = [FRASES.get(n, n)[:22] for n in resultados]

    ax = axes[0, 0]
    vals = [m['snr_db'] for m in resultados.values()]
    cols = ['#27ae60' if v > 20 else '#f39c12' if v > 10 else '#e74c3c' for v in vals]
    ax.barh(labels, vals, color=cols)
    ax.axvline(20, color='green', linestyle='--', alpha=.5, label='Bueno >20dB')
    ax.set_xlabel("SNR (dB)"); ax.set_title("Signal-to-Noise Ratio"); ax.legend(fontsize=7)

    ax = axes[0, 1]
    ax.barh(labels, [m['duracion_s'] for m in resultados.values()], color='#3498db')
    ax.set_xlabel("Segundos"); ax.set_title("Duración por Frase")

    ax = axes[1, 0]
    vals = [m['silencio_pct'] for m in resultados.values()]
    cols = ['#27ae60' if v < 40 else '#f39c12' if v < 60 else '#e74c3c' for v in vals]
    ax.barh(labels, vals, color=cols)
    ax.set_xlabel("Silencio (%)"); ax.set_title("Porcentaje de Silencio")

    ax = axes[1, 1]
    ax.barh(labels, [m['rango_dinamico_db'] for m in resultados.values()], color='#9b59b6')
    ax.set_xlabel("dB"); ax.set_title("Rango Dinámico")

    for ax in axes.flat:
        ax.tick_params(labelsize=7)
    plt.tight_layout()
    plt.savefig(str(METRICS_DIR / "metricas_calidad.png"), dpi=150)
    plt.close()
    print(f"  Gráfica: {METRICS_DIR / 'metricas_calidad.png'}")

    # 3. Formas de onda
    fig, axes = plt.subplots(nrows, ncols, figsize=(5*ncols, 2.5*nrows))
    fig.suptitle("Formas de Onda", fontsize=13, fontweight='bold')
    if n_frases == 1:
        axes = np.array([axes])
    axes_flat = axes.flat if hasattr(axes, 'flat') else [axes]
    for idx, ax in enumerate(axes_flat):
        if idx < n_frases:
            audio = cargar_audio_float(archivos[nombres[idx]])
            if audio is not None:
                t = np.arange(len(audio)) / OUTPUT_SAMPLE_RATE
                ax.plot(t, audio, color='#2c3e50', linewidth=0.3)
                ax.set_title(FRASES.get(nombres[idx], nombres[idx])[:28], fontsize=8)
                ax.set_ylim(-1, 1)
                ax.tick_params(labelsize=6)
        else:
            ax.set_visible(False)
    plt.tight_layout()
    plt.savefig(str(METRICS_DIR / "formas_de_onda.png"), dpi=150)
    plt.close()
    print(f"  Gráfica: {METRICS_DIR / 'formas_de_onda.png'}")

    # 4. Similitud MFCC con referencia
    if referencia_wav:
        _grafica_similitud(archivos, referencia_wav, plt)


def _grafica_similitud(archivos, referencia_wav, plt):
    ref = cargar_audio_float(referencia_wav)
    if ref is None:
        return
    try:
        import librosa
        ref_mfcc = np.mean(librosa.feature.mfcc(y=ref, sr=OUTPUT_SAMPLE_RATE, n_mfcc=13), axis=1)
        sims = {}
        for nombre, wav_path in archivos.items():
            audio = cargar_audio_float(wav_path)
            if audio is not None:
                gen_mfcc = np.mean(librosa.feature.mfcc(y=audio, sr=OUTPUT_SAMPLE_RATE, n_mfcc=13), axis=1)
                cos = np.dot(ref_mfcc, gen_mfcc) / (np.linalg.norm(ref_mfcc) * np.linalg.norm(gen_mfcc) + 1e-10)
                sims[nombre] = float(cos)
        if sims:
            fig, ax = plt.subplots(figsize=(12, max(4, len(sims)*0.5)))
            labels = [FRASES.get(n, n)[:25] for n in sims]
            vals = list(sims.values())
            cols = ['#27ae60' if v > .8 else '#f39c12' if v > .5 else '#e74c3c' for v in vals]
            ax.barh(labels, vals, color=cols)
            ax.set_xlim(0, 1)
            ax.axvline(.8, color='green', linestyle='--', alpha=.5, label='Bueno >0.8')
            ax.set_xlabel("Similitud MFCC (coseno)")
            ax.set_title("Similitud de Voz: Referencia vs Generado", fontweight='bold')
            ax.legend()
            plt.tight_layout()
            plt.savefig(str(METRICS_DIR / "similitud_voz.png"), dpi=150)
            plt.close()
            print(f"  Gráfica: {METRICS_DIR / 'similitud_voz.png'}")
    except ImportError:
        print("  AVISO: pip install librosa para similitud MFCC")


def _guardar_reporte(resultados):
    # CSV
    csv_path = METRICS_DIR / "reporte_calidad.csv"
    with open(csv_path, 'w', encoding='utf-8') as f:
        f.write("Frase,Texto,Duracion_s,SNR_dB,RMS,Silencio_pct,Rango_Dinamico_dB,ZCR\n")
        for nombre, m in resultados.items():
            texto = FRASES.get(nombre, nombre).replace(",", ";")
            f.write(f"{nombre},{texto},{m['duracion_s']:.3f},{m['snr_db']:.2f},"
                    f"{m['rms']:.5f},{m['silencio_pct']:.1f},"
                    f"{m['rango_dinamico_db']:.2f},{m['zcr']:.5f}\n")

    # TXT
    txt_path = METRICS_DIR / "reporte_calidad.txt"
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("  BASTON V2 - Reporte de Calidad de Audio\n")
        f.write(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 60 + "\n\n")
        for nombre, m in resultados.items():
            f.write(f"[{nombre}] \"{FRASES.get(nombre, nombre)}\"\n")
            for k, v in m.items():
                f.write(f"  {k:20s}: {v:.4f}\n")
            f.write("\n")
        snrs = [m['snr_db'] for m in resultados.values()]
        durs = [m['duracion_s'] for m in resultados.values()]
        f.write(f"{'─'*60}\nRESUMEN\n")
        f.write(f"  Frases: {len(resultados)} | SNR prom: {np.mean(snrs):.1f}dB\n")
        f.write(f"  Duración total: {np.sum(durs):.1f}s | Flash: {np.sum(durs)*OUTPUT_SAMPLE_RATE*2/1024:.1f}KB\n")

    print(f"  Reporte: {csv_path}")
    print(f"  Reporte: {txt_path}")


# ============================================================
# HEADER C PARA ESP32
# ============================================================

def wav_a_pcm_array(wav_path):
    try:
        import soundfile as sf
        audio, sr = sf.read(str(wav_path), dtype='int16')
        if sr != OUTPUT_SAMPLE_RATE:
            import librosa
            af = audio.astype(np.float32) / 32768.0
            af = librosa.resample(af, orig_sr=sr, target_sr=OUTPUT_SAMPLE_RATE)
            audio = (af * 32767).astype(np.int16)
        return audio
    except ImportError:
        import wave
        with wave.open(str(wav_path), 'rb') as wf:
            return np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)


def generar_header_c(archivos: dict, output_path: Path):
    print(f"\n[HEADER C] Generando: {output_path}")
    total_bytes = 0
    datos = {}
    for nombre, wav_path in archivos.items():
        pcm = wav_a_pcm_array(wav_path)
        datos[nombre] = pcm
        total_bytes += len(pcm) * 2
        print(f"  {nombre}: {len(pcm)} muestras ({len(pcm)*2/1024:.1f} KB)")
    print(f"  Total Flash: {total_bytes/1024:.1f} KB")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(f"/**\n * BASTON V2 - Audio Pregrabado\n * {datetime.now():%Y-%m-%d %H:%M}\n")
        f.write(f" * {total_bytes/1024:.1f} KB Flash | NO EDITAR\n */\n\n")
        f.write("#ifndef AUDIO_DATA_H\n#define AUDIO_DATA_H\n\n")
        f.write("#include <Arduino.h>\n#include <pgmspace.h>\n\n")
        for nombre, pcm in datos.items():
            var = f"audio_{nombre.lower()}"
            f.write(f"// \"{FRASES.get(nombre,nombre)}\" {len(pcm)*2/1024:.1f}KB\n")
            f.write(f"const int16_t {var}[] PROGMEM = {{\n")
            for i in range(0, len(pcm), 16):
                chunk = pcm[i:i+16]
                vals = ", ".join(f"{v:6d}" for v in chunk)
                f.write(f"  {vals}{',' if i+16 < len(pcm) else ''}\n")
            f.write(f"}};\nconst size_t {var}_len = {len(pcm)};\n\n")
        f.write("const int16_t* const audio_phrases[] PROGMEM = {\n")
        for n in FRASES:
            f.write(f"  audio_{n.lower()},\n")
        f.write("};\nconst size_t audio_phrases_len[] = {\n")
        for n in FRASES:
            f.write(f"  {len(datos[n]) if n in datos else 0},\n")
        f.write(f"}};\n#define NUM_AUDIO_PHRASES {len(FRASES)}\n\n#endif\n")
    print(f"  Generado: {output_path}")


# ============================================================
# LISTAR VOCES
# ============================================================

def listar_voces_edge():
    try:
        import edge_tts, asyncio
    except ImportError:
        print("pip install edge-tts"); return
    async def listar():
        voices = await edge_tts.list_voices()
        es = [v for v in voices if v["Locale"].startswith("es-")]
        print(f"\nVoces en español ({len(es)}):")
        print("─" * 60)
        for v in es:
            print(f"  {v['ShortName']:30s} {v['Gender']:10s} {v['Locale']}")
    asyncio.run(listar())


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="BASTON V2 - Clonación de voz para ESP32",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
    # Subir OGG y clonar voz (GPU / Colab):
    python clonar_voz.py --referencia voz1.ogg voz2.ogg --metodo xtts --evaluar

    # Edge TTS colombiano + métricas:
    python clonar_voz.py --metodo edge --voz es-CO-SalomeNeural --evaluar

    # Solo convertir a WAV:
    python clonar_voz.py --solo-convertir audio.ogg grabacion.m4a

    # Regenerar header C:
    python clonar_voz.py --solo-header
        """
    )
    parser.add_argument("--referencia", nargs='+',
                        help="Audio(s) de referencia: OGG, MP3, M4A, WAV, etc.")
    parser.add_argument("--metodo", choices=["xtts", "edge", "gtts"], default="edge")
    parser.add_argument("--voz", default="es-CO-GonzaloNeural")
    parser.add_argument("--evaluar", action="store_true",
                        help="Evaluar calidad con métricas y gráficas")
    parser.add_argument("--incluir-bateria", action="store_true")
    parser.add_argument("--listar-voces", action="store_true")
    parser.add_argument("--solo-header", action="store_true")
    parser.add_argument("--solo-convertir", nargs='+',
                        help="Solo convertir archivos a WAV 16kHz")
    parser.add_argument("--output-dir", default="output_audio")
    args = parser.parse_args()

    global OUTPUT_DIR
    OUTPUT_DIR = Path(args.output_dir)

    if args.listar_voces:
        listar_voces_edge(); return

    ensure_dirs()

    # Solo convertir
    if args.solo_convertir:
        print("=" * 60)
        print("  Conversión de Audio (cualquier formato -> WAV 16kHz)")
        print("=" * 60)
        for f in args.solo_convertir:
            convertir_audio_universal(f)
        print(f"\nArchivos en: {CONVERTED_DIR}/")
        return

    frases = dict(FRASES)
    if args.incluir_bateria:
        frases.update(FRASES_BATERIA)

    print("=" * 60)
    print("  BASTON V2 - Pipeline de Clonación de Voz")
    print("  Gina Alvarado & Samuel Cuta Barrera")
    print("  Universidad de Cundinamarca - 2026")
    print("=" * 60)
    print(f"  Método:     {args.metodo}")
    print(f"  Frases:     {len(frases)}")
    print(f"  Evaluación: {'SÍ' if args.evaluar else 'NO (usar --evaluar)'}")

    # Convertir referencias
    referencia_wav = None
    if args.referencia:
        print(f"\n── Convirtiendo {len(args.referencia)} referencia(s) ──")
        wavs = [convertir_audio_universal(r) for r in args.referencia]
        if len(wavs) > 1:
            referencia_wav = str(CONVERTED_DIR / "referencia_combinada.wav")
            concatenar_audios(wavs, referencia_wav)
        else:
            referencia_wav = wavs[0]

    # Solo header
    if args.solo_header:
        archivos = {n: OUTPUT_DIR / f"{n.lower()}.wav" for n in frases
                     if (OUTPUT_DIR / f"{n.lower()}.wav").exists()}
        generar_header_c(archivos, HEADER_OUTPUT)
        return

    # Generar
    print(f"\n── Generando frases ──")
    if args.metodo == "xtts":
        if not referencia_wav:
            print("ERROR: --referencia obligatorio con --metodo xtts")
            sys.exit(1)
        archivos = generar_con_xtts(frases, referencia_wav)
    elif args.metodo == "edge":
        archivos = generar_con_edge_tts(frases, args.voz)
    else:
        archivos = generar_con_gtts(frases)

    # Evaluar
    if args.evaluar:
        evaluar_audio(archivos, referencia_wav)

    # Header C
    generar_header_c(archivos, HEADER_OUTPUT)

    print("\n" + "=" * 60)
    print("  COMPLETADO")
    print("=" * 60)
    print(f"  Audios:   {OUTPUT_DIR}/")
    print(f"  Header C: {HEADER_OUTPUT}")
    if args.evaluar:
        print(f"  Métricas: {METRICS_DIR}/")


if __name__ == "__main__":
    main()
