#!/usr/bin/env python3
"""
BASTON V2 - Entrenamiento del Modelo de Voz (Fine-Tuning TTS)
Universidad de Cundinamarca - 2026
Gina Alvarado & Samuel Cuta Barrera

Pipeline completo:
  1. Recibe audio(s) de entrada (OGG, MP3, WAV, cualquier formato)
     → No necesitan ser frases del bastón, cualquier habla sirve
  2. Procesa: convierte, segmenta en clips, transcribe con Whisper
  3. Fine-tune de XTTS-v2 para aprender esa voz
  4. Genera las frases del bastón con la voz entrenada
  5. Evalúa: curvas de aprendizaje, similitud de voz, calidad por frase

Uso:
  # Pipeline completo (GPU recomendado):
  python entrenar_modelo.py --audios mi_voz.ogg --epocas 20 --evaluar

  # Varios audios de referencia:
  python entrenar_modelo.py --audios voz1.ogg voz2.mp3 habla.wav --epocas 30 --evaluar

  # Solo preparar dataset (sin entrenar):
  python entrenar_modelo.py --audios voz.ogg --solo-dataset

  # Solo evaluar modelo ya entrenado:
  python entrenar_modelo.py --solo-evaluar --modelo modelo_finetuned/
"""

import argparse
import os
import sys
import json
import subprocess
import shutil
import csv
import wave
import numpy as np
from pathlib import Path
from datetime import datetime

# ============================================================
# CONSTANTES
# ============================================================

FRASES_BASTON = {
    "bienvenido":       "Bastón inteligente activado",
    "conectando":       "Conectando",
    "conectado":        "Conexión establecida",
    "bateria_info":     "Nivel de batería",
    "estado_ok":        "Sistema funcionando correctamente",
    "estado_error":     "Se detectó un problema",
    "apagando":         "Apagando sistema",
    "no_entendi":       "No entendí el comando",
    "obstaculo_cerca":  "Obstáculo detectado",
}

FRASES_BATERIA = {
    f"bat_{p}": f"{p} por ciento"
    for p in [5, 10, 30, 50, 80, 100]
}

XTTS_SAMPLE_RATE = 22050   # XTTS trabaja a 22050 Hz
ESP32_SAMPLE_RATE = 16000   # ESP32 reproduce a 16000 Hz

DATASET_DIR = Path("dataset_voz")
MODEL_DIR = Path("modelo_finetuned")
OUTPUT_DIR = Path("output_audio")
METRICS_DIR = Path("metricas")
HEADER_OUTPUT = Path("../firmware/baston_ai/audio_data.h")

SUPPORTED_FORMATS = {
    '.ogg', '.mp3', '.m4a', '.flac', '.aac', '.wma', '.opus',
    '.wav', '.aiff', '.amr', '.webm', '.3gp', '.mp4'
}


def ensure_dirs():
    for d in [DATASET_DIR, DATASET_DIR / "wavs", MODEL_DIR, OUTPUT_DIR, METRICS_DIR]:
        d.mkdir(parents=True, exist_ok=True)


# ============================================================
# PASO 1: PROCESAMIENTO DE AUDIO
# ============================================================

def detectar_ffmpeg():
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        return True
    except (FileNotFoundError, subprocess.CalledProcessError):
        return False


def convertir_audio(input_path, output_path=None, sr=XTTS_SAMPLE_RATE):
    """Convierte cualquier formato de audio a WAV mono."""
    input_path = Path(input_path)
    if not input_path.exists():
        print(f"  ERROR: No se encuentra: {input_path}")
        sys.exit(1)

    if output_path is None:
        output_path = DATASET_DIR / f"{input_path.stem}_convertido.wav"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"  Convirtiendo '{input_path.name}' -> WAV {sr}Hz mono...")

    # ffmpeg (mejor)
    if detectar_ffmpeg():
        try:
            cmd = [
                "ffmpeg", "-y", "-i", str(input_path),
                "-ar", str(sr), "-ac", "1",
                "-sample_fmt", "s16", "-acodec", "pcm_s16le",
                str(output_path)
            ]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode == 0 and output_path.exists():
                dur = _duracion_wav(output_path)
                print(f"    OK (ffmpeg) - {dur:.1f}s")
                return str(output_path)
        except Exception as e:
            print(f"    ffmpeg falló: {e}")

    # pydub
    try:
        from pydub import AudioSegment
        sound = AudioSegment.from_file(str(input_path))
        sound = sound.set_frame_rate(sr).set_channels(1).set_sample_width(2)
        sound.export(str(output_path), format="wav")
        print(f"    OK (pydub) - {_duracion_wav(output_path):.1f}s")
        return str(output_path)
    except ImportError:
        pass

    # librosa
    try:
        import librosa
        import soundfile as sf
        audio, _ = librosa.load(str(input_path), sr=sr, mono=True)
        sf.write(str(output_path), audio, sr, subtype='PCM_16')
        print(f"    OK (librosa) - {len(audio)/sr:.1f}s")
        return str(output_path)
    except ImportError:
        pass

    print("  ERROR: Instala ffmpeg, pydub o librosa para convertir audio")
    sys.exit(1)


def _duracion_wav(path):
    try:
        with wave.open(str(path), 'rb') as wf:
            return wf.getnframes() / wf.getframerate()
    except Exception:
        return 0.0


def _cargar_audio_float(wav_path, sr=None):
    """Carga WAV como array float32."""
    try:
        import soundfile as sf
        audio, file_sr = sf.read(str(wav_path), dtype='float32')
        if len(audio.shape) > 1:
            audio = audio[:, 0]
        if sr and file_sr != sr:
            import librosa
            audio = librosa.resample(audio, orig_sr=file_sr, target_sr=sr)
        return audio, file_sr if not sr else sr
    except ImportError:
        with wave.open(str(wav_path), 'rb') as wf:
            raw = wf.readframes(wf.getnframes())
            audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            return audio, wf.getframerate()


# ============================================================
# PASO 2: SEGMENTAR AUDIO EN CLIPS PARA ENTRENAMIENTO
# ============================================================

def segmentar_audio(wav_path, output_dir, min_dur=2.0, max_dur=12.0,
                    silencio_umbral=0.01, min_silencio_ms=300):
    """
    Segmenta un audio largo en clips cortos usando detección de silencio.
    Cada clip tendrá entre min_dur y max_dur segundos.
    Retorna lista de rutas de clips generados.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    audio, sr = _cargar_audio_float(wav_path)
    duracion_total = len(audio) / sr
    print(f"  Audio: {duracion_total:.1f}s @ {sr}Hz")

    # Calcular energía por frame
    frame_ms = 20
    frame_len = int(sr * frame_ms / 1000)
    n_frames = len(audio) // frame_len

    energias = np.array([
        np.sqrt(np.mean(audio[i*frame_len:(i+1)*frame_len]**2))
        for i in range(n_frames)
    ])

    # Detectar frames de silencio
    es_silencio = energias < silencio_umbral
    min_silencio_frames = int(min_silencio_ms / frame_ms)

    # Encontrar regiones de silencio continuo
    puntos_corte = []  # En samples
    silencio_count = 0
    for i in range(n_frames):
        if es_silencio[i]:
            silencio_count += 1
        else:
            if silencio_count >= min_silencio_frames:
                # Punto de corte en el medio del silencio
                mid = (i - silencio_count // 2) * frame_len
                puntos_corte.append(mid)
            silencio_count = 0

    # Si no se detectan silencios, cortar por duración fija
    if len(puntos_corte) == 0:
        print(f"    No se detectaron silencios claros, cortando cada {max_dur:.0f}s")
        step = int(max_dur * sr)
        puntos_corte = list(range(step, len(audio), step))

    # Agregar inicio y fin
    puntos_corte = [0] + sorted(puntos_corte) + [len(audio)]

    # Generar clips
    clips = []
    clip_idx = 0
    i = 0
    while i < len(puntos_corte) - 1:
        inicio = puntos_corte[i]
        fin = puntos_corte[i + 1]

        # Si el clip es muy corto, fusionar con el siguiente
        while (fin - inicio) / sr < min_dur and i + 2 < len(puntos_corte):
            i += 1
            fin = puntos_corte[i + 1]

        # Si el clip es muy largo, cortarlo
        if (fin - inicio) / sr > max_dur:
            fin = inicio + int(max_dur * sr)

        dur = (fin - inicio) / sr
        if dur >= min_dur:
            clip = audio[inicio:fin]
            # Normalizar
            peak = np.max(np.abs(clip))
            if peak > 0:
                clip = clip / peak * 0.9

            clip_name = f"clip_{clip_idx:04d}.wav"
            clip_path = output_dir / clip_name
            import soundfile as sf
            sf.write(str(clip_path), clip, sr, subtype='PCM_16')
            clips.append(clip_path)
            clip_idx += 1

        i += 1

    print(f"    {len(clips)} clips generados ({min_dur:.0f}-{max_dur:.0f}s c/u)")
    return clips


# ============================================================
# PASO 3: TRANSCRIBIR CON WHISPER
# ============================================================

def transcribir_clips(clip_paths, idioma="es"):
    """
    Transcribe los clips de audio usando Whisper.
    Retorna dict: {clip_path: "transcripción"}
    """
    # Intentar faster-whisper primero (más rápido)
    try:
        from faster_whisper import WhisperModel
        print(f"  Transcribiendo {len(clip_paths)} clips con faster-whisper...")
        model = WhisperModel("base", device="auto", compute_type="auto")
        transcripciones = {}
        for i, clip in enumerate(clip_paths):
            segments, _ = model.transcribe(str(clip), language=idioma)
            texto = " ".join(s.text.strip() for s in segments).strip()
            if texto:
                transcripciones[clip] = texto
                print(f"    [{i+1}/{len(clip_paths)}] \"{texto[:60]}\"")
            else:
                print(f"    [{i+1}/{len(clip_paths)}] (silencio, descartado)")
        return transcripciones
    except ImportError:
        pass

    # Whisper original
    try:
        import whisper
        print(f"  Transcribiendo {len(clip_paths)} clips con Whisper...")
        model = whisper.load_model("base")
        transcripciones = {}
        for i, clip in enumerate(clip_paths):
            result = model.transcribe(str(clip), language=idioma)
            texto = result["text"].strip()
            if texto:
                transcripciones[clip] = texto
                print(f"    [{i+1}/{len(clip_paths)}] \"{texto[:60]}\"")
            else:
                print(f"    [{i+1}/{len(clip_paths)}] (silencio, descartado)")
        return transcripciones
    except ImportError:
        pass

    print("  ERROR: Instala whisper para transcripción automática:")
    print("    pip install openai-whisper   (o)   pip install faster-whisper")
    sys.exit(1)


# ============================================================
# PASO 4: CREAR DATASET (formato LJSpeech)
# ============================================================

def preparar_dataset(audio_paths, idioma="es"):
    """
    Pipeline completo: audio(s) → convertir → segmentar → transcribir → metadata.csv

    Estructura final:
      dataset_voz/
        wavs/
          clip_0000.wav
          clip_0001.wav
          ...
        metadata.csv   (formato: wavs/clip_0000.wav|transcripción|transcripción)
    """
    print("\n" + "=" * 60)
    print("  PASO 1: PREPARAR DATASET")
    print("=" * 60)

    wavs_dir = DATASET_DIR / "wavs"
    ensure_dirs()

    # 1. Convertir todos los audios de entrada
    wav_convertidos = []
    for audio_path in audio_paths:
        wav_out = DATASET_DIR / f"{Path(audio_path).stem}_full.wav"
        wav = convertir_audio(audio_path, wav_out, sr=XTTS_SAMPLE_RATE)
        wav_convertidos.append(wav)

    # 2. Segmentar cada audio en clips
    todos_los_clips = []
    for wav in wav_convertidos:
        clips = segmentar_audio(wav, wavs_dir)
        todos_los_clips.extend(clips)

    if len(todos_los_clips) == 0:
        print("  ERROR: No se generaron clips válidos")
        sys.exit(1)

    # 3. Transcribir
    transcripciones = transcribir_clips(todos_los_clips, idioma)

    if len(transcripciones) == 0:
        print("  ERROR: No se pudo transcribir ningún clip")
        sys.exit(1)

    # 4. Generar metadata.csv
    metadata_path = DATASET_DIR / "metadata.csv"
    with open(metadata_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f, delimiter='|')
        for clip_path, texto in transcripciones.items():
            rel = f"wavs/{Path(clip_path).name}"
            writer.writerow([rel, texto, texto])

    dur_total = sum(_duracion_wav(p) for p in transcripciones.keys())
    print(f"\n  DATASET LISTO:")
    print(f"    Clips:    {len(transcripciones)}")
    print(f"    Duración: {dur_total:.1f}s ({dur_total/60:.1f} min)")
    print(f"    Metadata: {metadata_path}")
    print(f"    Carpeta:  {DATASET_DIR}/")

    return metadata_path, list(transcripciones.keys())


# ============================================================
# PASO 5: FINE-TUNE XTTS-v2
# ============================================================

def entrenar_voz(dataset_dir, output_dir, epocas=20, batch_size=2, lr=5e-6):
    """
    Fine-tune de XTTS-v2 con los datos de voz preparados.
    Guarda métricas de entrenamiento para graficar curvas de aprendizaje.
    """
    print("\n" + "=" * 60)
    print("  PASO 2: ENTRENAMIENTO (Fine-Tune XTTS-v2)")
    print("=" * 60)

    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"  Dispositivo: {device}")
        if device == "cpu":
            print("  AVISO: Sin GPU el entrenamiento será MUY lento.")
            print("  Considera usar Google Colab con GPU T4/A100.")
    except ImportError:
        print("  ERROR: pip install torch")
        sys.exit(1)

    # Archivo para capturar métricas
    metrics_log = Path(output_dir) / "training_metrics.json"
    metrics = {
        "config": {
            "epocas": epocas,
            "batch_size": batch_size,
            "learning_rate": lr,
            "dispositivo": device,
            "fecha": datetime.now().isoformat(),
        },
        "steps": []
    }

    try:
        from TTS.tts.configs.xtts_config import XttsConfig
        from TTS.tts.models.xtts import Xtts
        from TTS.config.shared_configs import BaseDatasetConfig
        from TTS.tts.datasets import load_tts_samples
        from trainer import Trainer, TrainerArgs
    except ImportError:
        print("  ERROR: Instala Coqui TTS:")
        print("    pip install TTS trainer")
        print("\n  Alternativa rápida (sin fine-tune):")
        print("    python clonar_voz.py --referencia audio.ogg --metodo xtts")
        sys.exit(1)

    # Configuración del dataset
    dataset_config = BaseDatasetConfig(
        formatter="ljspeech",
        dataset_name="baston_voice",
        path=str(Path(dataset_dir).resolve()),
        meta_file_train="metadata.csv",
        language="es",
    )

    # Configuración del modelo para fine-tuning
    config = XttsConfig(
        output_path=str(Path(output_dir).resolve()),
        run_name="baston_voz",
        batch_size=batch_size,
        eval_batch_size=batch_size,
        num_loader_workers=2 if device == "cuda" else 0,
        epochs=epocas,
        lr=lr,
        datasets=[dataset_config],
    )

    # Cargar muestras
    train_samples, eval_samples = load_tts_samples(
        [dataset_config],
        eval_split=True,
        eval_split_size=0.1,
    )

    print(f"  Train: {len(train_samples)} muestras | Eval: {len(eval_samples)} muestras")
    print(f"  Épocas: {epocas} | Batch: {batch_size} | LR: {lr}")

    # Cargar modelo pre-entrenado
    print("  Cargando XTTS-v2 base (puede descargar ~1.8GB la primera vez)...")
    model = Xtts.init_from_config(config)

    # Buscar el checkpoint descargado por defecto
    from TTS.utils.manage import ModelManager
    manager = ModelManager()
    model_path, config_path, _ = manager.download_model(
        "tts_models/multilingual/multi-dataset/xtts_v2"
    )
    model.load_checkpoint(config, checkpoint_dir=str(Path(model_path).parent))

    # Congelar capas que no necesitan fine-tuning
    # Solo entrenamos el conditioning encoder y el GPT adapter
    for name, param in model.named_parameters():
        param.requires_grad = False  # Congelar todo

    # Descongelar solo capas clave para adaptar la voz
    capas_a_entrenar = [
        "gpt.gpt_inference",
        "gpt.mel_head",
        "gpt.text_head",
        "gpt.conditioning_encoder",
    ]
    params_entrenables = 0
    for name, param in model.named_parameters():
        for capa in capas_a_entrenar:
            if capa in name:
                param.requires_grad = True
                params_entrenables += param.numel()
                break

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Parámetros: {params_entrenables:,} entrenables / {total_params:,} total "
          f"({100*params_entrenables/total_params:.1f}%)")

    # Configurar Trainer
    trainer_args = TrainerArgs(
        restore_path=None,
        skip_train_epoch=False,
    )

    trainer = Trainer(
        trainer_args,
        config,
        output_path=str(Path(output_dir).resolve()),
        model=model,
        train_samples=train_samples,
        eval_samples=eval_samples,
    )

    print(f"\n  Iniciando entrenamiento...")
    print(f"  {'─'*50}")

    # Entrenar
    trainer.fit()

    # Capturar métricas del trainer
    metrics["steps"] = _parsear_logs_trainer(output_dir)

    # Guardar métricas
    with open(metrics_log, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"\n  Métricas guardadas: {metrics_log}")

    # Buscar el mejor checkpoint
    best_model = _encontrar_mejor_modelo(output_dir)
    print(f"  Mejor modelo: {best_model}")

    return str(output_dir), metrics


def _parsear_logs_trainer(output_dir):
    """
    Lee los logs del Coqui Trainer y extrae métricas por step.
    Busca archivos de log en el directorio de salida.
    """
    output_dir = Path(output_dir)
    steps = []

    # Buscar archivos de log del trainer
    log_files = list(output_dir.rglob("trainer_*_log.txt")) + \
                list(output_dir.rglob("training_log.txt"))

    for log_file in log_files:
        try:
            with open(log_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    if "loss:" in line.lower() or "step:" in line.lower():
                        entry = _parsear_linea_log(line)
                        if entry:
                            steps.append(entry)
        except Exception:
            continue

    # Si no hay logs del trainer, buscar en el dashboard
    if not steps:
        dashboard_files = list(output_dir.rglob("*.json"))
        for df in dashboard_files:
            if "metric" in df.name.lower() or "dashboard" in df.name.lower():
                try:
                    with open(df) as f:
                        data = json.load(f)
                    if isinstance(data, list):
                        steps.extend(data)
                    elif isinstance(data, dict) and "steps" in data:
                        steps.extend(data["steps"])
                except Exception:
                    continue

    return steps


def _parsear_linea_log(line):
    """Parsea una línea de log del trainer para extraer métricas."""
    entry = {}
    # Formato típico: " > Step: 100 | Loss: 0.45 | Mel Loss: 0.32 ..."
    import re
    nums = re.findall(r'(\w+[\s_]*\w*)\s*[:=]\s*([\d.e+-]+)', line, re.IGNORECASE)
    for key, val in nums:
        key = key.strip().lower().replace(' ', '_')
        try:
            entry[key] = float(val)
        except ValueError:
            pass
    return entry if entry else None


def _encontrar_mejor_modelo(output_dir):
    """Busca el mejor checkpoint en el directorio de entrenamiento."""
    output_dir = Path(output_dir)
    candidates = (
        list(output_dir.rglob("best_model*.pth")) +
        list(output_dir.rglob("checkpoint_*.pth")) +
        list(output_dir.rglob("*.pth"))
    )
    if candidates:
        # Preferir best_model, luego el más reciente
        for c in candidates:
            if "best" in c.name.lower():
                return str(c)
        return str(max(candidates, key=lambda p: p.stat().st_mtime))
    return None


# ============================================================
# PASO 6: GENERAR FRASES DEL BASTÓN
# ============================================================

def generar_frases(model_dir, referencia_wav, incluir_bateria=False):
    """
    Genera todas las frases del bastón con el modelo fine-tuned.
    """
    print("\n" + "=" * 60)
    print("  PASO 3: GENERAR FRASES DEL BASTÓN")
    print("=" * 60)

    frases = dict(FRASES_BASTON)
    if incluir_bateria:
        frases.update(FRASES_BATERIA)

    print(f"  Frases a generar: {len(frases)}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    try:
        import torch
        from TTS.tts.models.xtts import Xtts
        from TTS.tts.configs.xtts_config import XttsConfig
    except ImportError:
        print("  ERROR: pip install TTS")
        sys.exit(1)

    # Cargar modelo fine-tuned
    model_dir = Path(model_dir)
    checkpoint = _encontrar_mejor_modelo(model_dir)

    if checkpoint is None:
        print("  No se encontró modelo fine-tuned. Usando XTTS-v2 base (zero-shot)...")
        from TTS.api import TTS
        tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tts = tts.to(device)

        archivos = {}
        for nombre, texto in frases.items():
            out_path = OUTPUT_DIR / f"{nombre}.wav"
            print(f"  \"{texto}\" -> {out_path.name}", end=" ... ")
            tts.tts_to_file(
                text=texto,
                speaker_wav=str(referencia_wav),
                language="es",
                file_path=str(out_path),
            )
            # Convertir a 16kHz para ESP32
            _convertir_a_esp32(out_path)
            archivos[nombre] = out_path
            print("OK")
        return archivos

    # Cargar modelo fine-tuned
    print(f"  Cargando modelo: {checkpoint}")
    config = XttsConfig()
    config_path = model_dir / "config.json"
    if config_path.exists():
        config.load_json(str(config_path))

    model = Xtts.init_from_config(config)
    model.load_checkpoint(config, checkpoint_path=checkpoint)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()

    # Calcular speaker embedding de referencia
    print(f"  Referencia: {referencia_wav}")
    gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(
        audio_path=[str(referencia_wav)]
    )

    archivos = {}
    for nombre, texto in frases.items():
        out_path = OUTPUT_DIR / f"{nombre}.wav"
        print(f"  \"{texto}\" -> {out_path.name}", end=" ... ")

        out = model.inference(
            text=texto,
            language="es",
            gpt_cond_latent=gpt_cond_latent,
            speaker_embedding=speaker_embedding,
        )

        import torchaudio
        wav = torch.tensor(out["wav"]).unsqueeze(0)
        torchaudio.save(str(out_path), wav, XTTS_SAMPLE_RATE)

        _convertir_a_esp32(out_path)
        archivos[nombre] = out_path
        print("OK")

    total_kb = sum(f.stat().st_size for f in archivos.values()) / 1024
    print(f"\n  {len(archivos)} frases generadas ({total_kb:.1f} KB)")
    return archivos


def _convertir_a_esp32(wav_path):
    """Re-muestrea un WAV a 16kHz mono 16-bit para el ESP32."""
    wav_path = Path(wav_path)
    try:
        import librosa
        import soundfile as sf
        audio, _ = librosa.load(str(wav_path), sr=ESP32_SAMPLE_RATE, mono=True)
        peak = np.max(np.abs(audio))
        if peak > 0:
            audio = audio / peak * 0.9
        sf.write(str(wav_path), audio, ESP32_SAMPLE_RATE, subtype='PCM_16')
    except ImportError:
        if detectar_ffmpeg():
            tmp = wav_path.with_suffix('.tmp.wav')
            shutil.move(str(wav_path), str(tmp))
            subprocess.run([
                "ffmpeg", "-y", "-i", str(tmp),
                "-ar", str(ESP32_SAMPLE_RATE), "-ac", "1",
                "-sample_fmt", "s16", "-acodec", "pcm_s16le",
                str(wav_path)
            ], capture_output=True)
            tmp.unlink(missing_ok=True)


# ============================================================
# PASO 7: EVALUACIÓN COMPLETA
# ============================================================

def evaluar_completo(archivos, referencia_wav, metrics=None):
    """
    Evaluación completa del modelo entrenado:
      1. Curvas de aprendizaje (loss vs steps/épocas)
      2. Matriz de similitud de voz (referencia vs generado)
      3. Calidad por frase (SNR, RMS, duración, silencio)
      4. Distribución de confianza (similitud MFCC)
      5. Reporte completo
    """
    print("\n" + "=" * 60)
    print("  PASO 4: EVALUACIÓN DEL MODELO")
    print("=" * 60)

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("  ERROR: pip install matplotlib")
        return

    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Curvas de aprendizaje
    if metrics and len(metrics.get("steps", [])) > 0:
        _plot_curvas_aprendizaje(metrics, plt)
    else:
        # Intentar cargar desde disco
        metrics_file = MODEL_DIR / "training_metrics.json"
        if metrics_file.exists():
            with open(metrics_file) as f:
                metrics = json.load(f)
            if len(metrics.get("steps", [])) > 0:
                _plot_curvas_aprendizaje(metrics, plt)
            else:
                print("  Sin datos de entrenamiento para curvas de aprendizaje")
        else:
            print("  Sin datos de entrenamiento para curvas de aprendizaje")

    # 2. Similitud de voz
    _plot_matriz_similitud(archivos, referencia_wav, plt)

    # 3. Calidad por frase
    resultados = _plot_calidad_por_frase(archivos, plt)

    # 4. Distribución de similitud
    _plot_distribucion_similitud(archivos, referencia_wav, plt)

    # 5. Espectrogramas comparativos
    _plot_espectrogramas(archivos, referencia_wav, plt)

    # 6. Reporte
    sims = _calcular_similitudes(archivos, referencia_wav)
    _guardar_reporte(resultados, sims, metrics)

    print(f"\n  MÉTRICAS GUARDADAS EN: {METRICS_DIR}/")
    for f in sorted(METRICS_DIR.iterdir()):
        print(f"    {f.name}")


def _plot_curvas_aprendizaje(metrics, plt):
    """Grafica loss vs steps/épocas del entrenamiento."""
    steps_data = metrics["steps"]
    if not steps_data:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Curvas de Aprendizaje del Entrenamiento de Voz",
                 fontsize=14, fontweight='bold')

    # Extraer métricas disponibles
    loss_keys = set()
    for s in steps_data:
        loss_keys.update(k for k in s.keys() if 'loss' in k.lower())

    # Si hay 'loss' o 'total_loss'
    main_loss_key = None
    for k in ['loss', 'total_loss', 'train_loss']:
        if k in loss_keys:
            main_loss_key = k
            break
    if main_loss_key is None and loss_keys:
        main_loss_key = list(loss_keys)[0]

    step_nums = list(range(len(steps_data)))

    # Panel izquierdo: Loss total
    if main_loss_key:
        vals = [s.get(main_loss_key, np.nan) for s in steps_data]
        axes[0].plot(step_nums, vals, 'b-', linewidth=1.5, alpha=0.7, label='Loss')
        # Media móvil
        if len(vals) > 10:
            window = min(20, len(vals) // 5)
            smooth = np.convolve(vals, np.ones(window)/window, mode='valid')
            axes[0].plot(range(window-1, len(vals)), smooth, 'r-',
                        linewidth=2.5, label=f'Media móvil ({window})')
        axes[0].set_xlabel('Step', fontsize=11)
        axes[0].set_ylabel('Loss', fontsize=11)
        axes[0].set_title('Función de Pérdida (Total)')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Anotar mínimo
        min_idx = np.nanargmin(vals)
        axes[0].annotate(f'Mín: {vals[min_idx]:.4f}\nStep {min_idx}',
                        xy=(min_idx, vals[min_idx]),
                        fontsize=9, color='green',
                        arrowprops=dict(arrowstyle='->', color='green'),
                        xytext=(min_idx + len(vals)*0.1, vals[min_idx] + np.nanstd(vals)*0.5))

    # Panel derecho: Otras losses (mel, kl, etc.)
    other_keys = [k for k in loss_keys if k != main_loss_key]
    colors = ['#e74c3c', '#2ecc71', '#9b59b6', '#f39c12', '#1abc9c']
    for i, key in enumerate(other_keys[:5]):
        vals = [s.get(key, np.nan) for s in steps_data]
        c = colors[i % len(colors)]
        axes[1].plot(step_nums, vals, color=c, linewidth=1.2, alpha=0.7, label=key)
    axes[1].set_xlabel('Step', fontsize=11)
    axes[1].set_ylabel('Loss', fontsize=11)
    axes[1].set_title('Componentes de Loss')
    if other_keys:
        axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(str(METRICS_DIR / "curvas_aprendizaje.png"), dpi=150)
    plt.close()
    print(f"  Gráfica: curvas_aprendizaje.png")


def _calcular_similitudes(archivos, referencia_wav):
    """Calcula similitudes MFCC entre referencia y cada frase generada."""
    try:
        import librosa
    except ImportError:
        return {}

    ref_audio, _ = _cargar_audio_float(str(referencia_wav), sr=ESP32_SAMPLE_RATE)
    ref_mfcc = np.mean(librosa.feature.mfcc(y=ref_audio, sr=ESP32_SAMPLE_RATE, n_mfcc=13), axis=1)

    sims = {}
    for nombre, wav_path in archivos.items():
        audio, _ = _cargar_audio_float(str(wav_path), sr=ESP32_SAMPLE_RATE)
        gen_mfcc = np.mean(librosa.feature.mfcc(y=audio, sr=ESP32_SAMPLE_RATE, n_mfcc=13), axis=1)
        cos = np.dot(ref_mfcc, gen_mfcc) / (np.linalg.norm(ref_mfcc) * np.linalg.norm(gen_mfcc) + 1e-10)
        sims[nombre] = float(cos)
    return sims


def _plot_matriz_similitud(archivos, referencia_wav, plt):
    """
    Matriz de similitud de voz:
    Compara la voz de referencia contra cada frase generada,
    y cada frase contra cada otra (consistencia de voz).
    """
    try:
        import librosa
    except ImportError:
        print("  AVISO: pip install librosa para similitud de voz")
        return

    nombres = list(archivos.keys())
    n = len(nombres) + 1  # +1 para la referencia
    labels = ["REF (original)"] + [FRASES_BASTON.get(n, n)[:20] for n in nombres]

    # Calcular MFCC de todos los audios
    mfccs = []
    ref_audio, _ = _cargar_audio_float(str(referencia_wav), sr=ESP32_SAMPLE_RATE)
    mfccs.append(np.mean(librosa.feature.mfcc(y=ref_audio, sr=ESP32_SAMPLE_RATE, n_mfcc=13), axis=1))

    for nombre in nombres:
        audio, _ = _cargar_audio_float(str(archivos[nombre]), sr=ESP32_SAMPLE_RATE)
        mfccs.append(np.mean(librosa.feature.mfcc(y=audio, sr=ESP32_SAMPLE_RATE, n_mfcc=13), axis=1))

    # Matriz de similitud coseno
    sim_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            cos = np.dot(mfccs[i], mfccs[j]) / (
                np.linalg.norm(mfccs[i]) * np.linalg.norm(mfccs[j]) + 1e-10)
            sim_matrix[i, j] = cos

    # Graficar
    fig, ax = plt.subplots(figsize=(max(8, n * 0.8), max(7, n * 0.7)))
    im = ax.imshow(sim_matrix, cmap='RdYlGn', vmin=-0.2, vmax=1.0, interpolation='nearest')

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_title("Matriz de Similitud de Voz (Coseno MFCC)\n"
                 "Verde = voz similar | Rojo = voz diferente",
                 fontsize=12, fontweight='bold')
    plt.colorbar(im, ax=ax, fraction=0.046, label='Similitud coseno')

    # Valores en celdas
    for i in range(n):
        for j in range(n):
            color = 'white' if sim_matrix[i, j] < 0.3 or sim_matrix[i, j] > 0.85 else 'black'
            ax.text(j, i, f"{sim_matrix[i,j]:.2f}", ha='center', va='center',
                    color=color, fontsize=7, fontweight='bold')

    # Resaltar la columna/fila de referencia
    ax.axhline(0.5, color='blue', linewidth=2, alpha=0.3)
    ax.axvline(0.5, color='blue', linewidth=2, alpha=0.3)

    plt.tight_layout()
    plt.savefig(str(METRICS_DIR / "matriz_similitud_voz.png"), dpi=150)
    plt.close()
    print(f"  Gráfica: matriz_similitud_voz.png")

    # Promedio de similitud con referencia
    ref_sims = sim_matrix[0, 1:]
    print(f"    Similitud promedio con ref: {np.mean(ref_sims):.3f} "
          f"(min={np.min(ref_sims):.3f}, max={np.max(ref_sims):.3f})")


def _calcular_metricas_audio(audio):
    """Calcula métricas de calidad de un audio."""
    rms = float(np.sqrt(np.mean(audio**2)))
    silencio = float(np.sum(np.abs(audio) < 0.01) / len(audio) * 100)
    zcr = float(np.mean(np.sign(audio[:-1]) != np.sign(audio[1:])))

    # SNR
    frame_len = 512
    n_frames = len(audio) // frame_len
    if n_frames >= 4:
        energias = np.array([np.mean(audio[i*frame_len:(i+1)*frame_len]**2) for i in range(n_frames)])
        umbral = np.percentile(energias, 20)
        ruido = np.mean(energias[energias <= umbral]) + 1e-10
        senal = np.mean(energias[energias > umbral]) + 1e-10
        snr = float(10 * np.log10(senal / ruido))
    else:
        snr = 0.0

    # Rango dinámico
    rms_frames = []
    for i in range(0, len(audio) - frame_len, frame_len):
        r = np.sqrt(np.mean(audio[i:i+frame_len]**2))
        if r > 0.001:
            rms_frames.append(r)
    rango = float(20 * np.log10(max(rms_frames) / (min(rms_frames) + 1e-10))) if len(rms_frames) >= 2 else 0.0

    return {
        'duracion_s': len(audio) / ESP32_SAMPLE_RATE,
        'snr_db': snr,
        'rms': rms,
        'silencio_pct': silencio,
        'rango_dinamico_db': rango,
        'zcr': zcr,
    }


def _plot_calidad_por_frase(archivos, plt):
    """Barras de calidad por cada frase generada."""
    resultados = {}
    for nombre, wav_path in archivos.items():
        audio, _ = _cargar_audio_float(str(wav_path), sr=ESP32_SAMPLE_RATE)
        resultados[nombre] = _calcular_metricas_audio(audio)

    labels = [FRASES_BASTON.get(n, n)[:22] for n in resultados]
    n = len(labels)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Calidad de Audio por Frase Generada", fontsize=14, fontweight='bold')

    # SNR
    vals = [m['snr_db'] for m in resultados.values()]
    cols = ['#27ae60' if v > 20 else '#f39c12' if v > 10 else '#e74c3c' for v in vals]
    axes[0, 0].barh(labels, vals, color=cols)
    axes[0, 0].axvline(20, color='green', linestyle='--', alpha=0.5, label='Bueno >20dB')
    axes[0, 0].set_xlabel("SNR (dB)")
    axes[0, 0].set_title("Signal-to-Noise Ratio")
    axes[0, 0].legend(fontsize=8)

    # Duración
    axes[0, 1].barh(labels, [m['duracion_s'] for m in resultados.values()], color='#3498db')
    axes[0, 1].set_xlabel("Segundos")
    axes[0, 1].set_title("Duración")

    # Silencio
    vals = [m['silencio_pct'] for m in resultados.values()]
    cols = ['#27ae60' if v < 40 else '#f39c12' if v < 60 else '#e74c3c' for v in vals]
    axes[1, 0].barh(labels, vals, color=cols)
    axes[1, 0].set_xlabel("Silencio (%)")
    axes[1, 0].set_title("Porcentaje de Silencio")

    # Rango dinámico
    axes[1, 1].barh(labels, [m['rango_dinamico_db'] for m in resultados.values()], color='#9b59b6')
    axes[1, 1].set_xlabel("dB")
    axes[1, 1].set_title("Rango Dinámico")

    for ax in axes.flat:
        ax.tick_params(labelsize=7)
        ax.grid(axis='x', alpha=0.3)

    plt.tight_layout()
    plt.savefig(str(METRICS_DIR / "calidad_por_frase.png"), dpi=150)
    plt.close()
    print(f"  Gráfica: calidad_por_frase.png")

    return resultados


def _plot_distribucion_similitud(archivos, referencia_wav, plt):
    """Histograma de similitudes con la voz de referencia."""
    sims = _calcular_similitudes(archivos, referencia_wav)
    if not sims:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Análisis de Similitud con Voz Original",
                 fontsize=13, fontweight='bold')

    # Barras por frase
    labels = [FRASES_BASTON.get(n, n)[:20] for n in sims]
    vals = list(sims.values())
    cols = ['#27ae60' if v > 0.8 else '#f39c12' if v > 0.5 else '#e74c3c' for v in vals]
    ax1.barh(labels, vals, color=cols)
    ax1.axvline(0.8, color='green', linestyle='--', alpha=0.5, label='Bueno >0.8')
    ax1.axvline(0.5, color='orange', linestyle='--', alpha=0.5, label='Aceptable >0.5')
    ax1.set_xlim(0, 1)
    ax1.set_xlabel("Similitud MFCC (coseno)")
    ax1.set_title("Similitud por Frase vs Referencia")
    ax1.legend(fontsize=8)
    ax1.tick_params(labelsize=7)

    # Histograma
    ax2.hist(vals, bins=min(20, len(vals)), color='#3498db', edgecolor='white', alpha=0.8)
    ax2.axvline(np.mean(vals), color='red', linewidth=2, linestyle='--',
                label=f'Media: {np.mean(vals):.3f}')
    ax2.set_xlabel("Similitud coseno")
    ax2.set_ylabel("Nº de frases")
    ax2.set_title("Distribución de Similitud")
    ax2.legend()

    # Calificación
    media = np.mean(vals)
    calif = "EXCELENTE" if media > 0.85 else "BUENA" if media > 0.7 else \
            "ACEPTABLE" if media > 0.5 else "BAJA"
    ax2.text(0.5, 0.9, f"Calidad de clonación: {calif}",
             transform=ax2.transAxes, fontsize=11, fontweight='bold',
             ha='center', color='#2c3e50',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    plt.tight_layout()
    plt.savefig(str(METRICS_DIR / "similitud_distribucion.png"), dpi=150)
    plt.close()
    print(f"  Gráfica: similitud_distribucion.png")


def _plot_espectrogramas(archivos, referencia_wav, plt):
    """Espectrogramas comparativos: referencia vs frases generadas."""
    nombres = list(archivos.keys())[:6]  # Max 6 para legibilidad
    n = len(nombres) + 1
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.5 * nrows))
    fig.suptitle("Espectrogramas: Referencia vs Generadas", fontsize=13, fontweight='bold')
    axes_flat = np.array(axes).flat

    # Referencia
    ax = axes_flat[0]
    ref_audio, _ = _cargar_audio_float(str(referencia_wav), sr=ESP32_SAMPLE_RATE)
    ax.specgram(ref_audio, NFFT=512, Fs=ESP32_SAMPLE_RATE, noverlap=256, cmap='magma')
    ax.set_title("REFERENCIA (original)", fontsize=9, fontweight='bold', color='blue')
    ax.tick_params(labelsize=6)

    # Generadas
    for idx, nombre in enumerate(nombres):
        if idx + 1 < len(list(axes_flat)):
            ax = axes_flat[idx + 1]
            audio, _ = _cargar_audio_float(str(archivos[nombre]), sr=ESP32_SAMPLE_RATE)
            ax.specgram(audio, NFFT=512, Fs=ESP32_SAMPLE_RATE, noverlap=256, cmap='magma')
            ax.set_title(FRASES_BASTON.get(nombre, nombre)[:25], fontsize=8)
            ax.tick_params(labelsize=6)

    # Ocultar ejes vacíos
    for idx in range(n, len(list(np.array(axes).flat))):
        np.array(axes).flat[idx].set_visible(False)

    plt.tight_layout()
    plt.savefig(str(METRICS_DIR / "espectrogramas_comparativo.png"), dpi=150)
    plt.close()
    print(f"  Gráfica: espectrogramas_comparativo.png")


def _guardar_reporte(resultados, similitudes, metrics):
    """Genera reportes TXT y JSON."""
    # JSON
    reporte = {
        "fecha": datetime.now().isoformat(),
        "frases": {},
        "resumen": {},
    }

    for nombre, m in resultados.items():
        sim = similitudes.get(nombre, 0)
        reporte["frases"][nombre] = {
            "texto": FRASES_BASTON.get(nombre, nombre),
            "calidad": m,
            "similitud_voz": sim,
        }

    if similitudes:
        vals = list(similitudes.values())
        reporte["resumen"]["similitud_promedio"] = float(np.mean(vals))
        reporte["resumen"]["similitud_min"] = float(np.min(vals))
        reporte["resumen"]["similitud_max"] = float(np.max(vals))

    snrs = [m['snr_db'] for m in resultados.values()]
    durs = [m['duracion_s'] for m in resultados.values()]
    reporte["resumen"]["snr_promedio"] = float(np.mean(snrs))
    reporte["resumen"]["duracion_total"] = float(np.sum(durs))
    reporte["resumen"]["flash_kb"] = float(np.sum(durs) * ESP32_SAMPLE_RATE * 2 / 1024)

    if metrics:
        reporte["entrenamiento"] = metrics.get("config", {})

    with open(METRICS_DIR / "reporte_completo.json", 'w', encoding='utf-8') as f:
        json.dump(reporte, f, indent=2, ensure_ascii=False)

    # TXT
    with open(METRICS_DIR / "reporte_completo.txt", 'w', encoding='utf-8') as f:
        f.write("=" * 65 + "\n")
        f.write("  BASTON V2 - Evaluación del Modelo de Voz\n")
        f.write(f"  {datetime.now():%Y-%m-%d %H:%M:%S}\n")
        f.write("=" * 65 + "\n\n")

        if metrics and metrics.get("config"):
            cfg = metrics["config"]
            f.write(f"  ENTRENAMIENTO:\n")
            f.write(f"    Épocas: {cfg.get('epocas', '?')} | LR: {cfg.get('learning_rate', '?')}\n")
            f.write(f"    Dispositivo: {cfg.get('dispositivo', '?')}\n\n")

        f.write(f"  {'Frase':<25} {'SNR':>6} {'Dur':>6} {'Sil%':>6} {'Sim':>6}\n")
        f.write(f"  {'─' * 55}\n")
        for nombre, m in resultados.items():
            sim = similitudes.get(nombre, 0)
            texto = FRASES_BASTON.get(nombre, nombre)[:24]
            f.write(f"  {texto:<25} {m['snr_db']:>5.1f} {m['duracion_s']:>5.2f} "
                    f"{m['silencio_pct']:>5.1f} {sim:>5.3f}\n")

        f.write(f"\n{'─' * 65}\n  RESUMEN:\n")
        f.write(f"    Frases: {len(resultados)} | SNR prom: {np.mean(snrs):.1f}dB\n")
        f.write(f"    Duración total: {np.sum(durs):.1f}s\n")
        f.write(f"    Flash ESP32: {np.sum(durs)*ESP32_SAMPLE_RATE*2/1024:.1f} KB\n")
        if similitudes:
            vals = list(similitudes.values())
            f.write(f"    Similitud voz: {np.mean(vals):.3f} promedio\n")
            calif = "EXCELENTE" if np.mean(vals) > 0.85 else "BUENA" if np.mean(vals) > 0.7 else \
                    "ACEPTABLE" if np.mean(vals) > 0.5 else "BAJA"
            f.write(f"    Calidad clonación: {calif}\n")

    print(f"  Reporte: reporte_completo.json")
    print(f"  Reporte: reporte_completo.txt")


# ============================================================
# HEADER C PARA ESP32
# ============================================================

def generar_header_c(archivos):
    """Genera audio_data.h con los audios como arrays C para Flash."""
    print(f"\n  Generando header C: {HEADER_OUTPUT}")
    HEADER_OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    datos = {}
    total_bytes = 0
    for nombre, wav_path in archivos.items():
        audio, _ = _cargar_audio_float(str(wav_path), sr=ESP32_SAMPLE_RATE)
        pcm = (audio * 32767).astype(np.int16)
        datos[nombre] = pcm
        total_bytes += len(pcm) * 2
        print(f"    {nombre}: {len(pcm)} muestras ({len(pcm)*2/1024:.1f} KB)")

    print(f"    Total Flash: {total_bytes/1024:.1f} KB")

    with open(HEADER_OUTPUT, 'w', encoding='utf-8') as f:
        f.write(f"/**\n * BASTON V2 - Audio Pregrabado (Voz Clonada)\n")
        f.write(f" * Generado: {datetime.now():%Y-%m-%d %H:%M}\n")
        f.write(f" * Flash: {total_bytes/1024:.1f} KB | NO EDITAR\n */\n\n")
        f.write("#ifndef AUDIO_DATA_H\n#define AUDIO_DATA_H\n\n")
        f.write("#include <Arduino.h>\n#include <pgmspace.h>\n\n")

        for nombre, pcm in datos.items():
            texto = FRASES_BASTON.get(nombre, nombre)
            f.write(f"// \"{texto}\" - {len(pcm)*2/1024:.1f} KB\n")
            f.write(f"const int16_t audio_{nombre}[] PROGMEM = {{\n")
            for i in range(0, len(pcm), 16):
                chunk = pcm[i:i+16]
                vals = ", ".join(f"{v:6d}" for v in chunk)
                f.write(f"  {vals}{',' if i+16 < len(pcm) else ''}\n")
            f.write(f"}};\nconst size_t audio_{nombre}_len = {len(pcm)};\n\n")

        # Tabla de frases
        f.write("// Tabla de acceso rápido\n")
        nombres_list = list(datos.keys())
        f.write("const int16_t* const audio_phrases[] PROGMEM = {\n")
        for n in nombres_list:
            f.write(f"  audio_{n},\n")
        f.write("};\nconst size_t audio_phrases_len[] = {\n")
        for n in nombres_list:
            f.write(f"  audio_{n}_len,\n")
        f.write(f"}};\n#define NUM_AUDIO_PHRASES {len(nombres_list)}\n\n#endif\n")

    print(f"    Header: {HEADER_OUTPUT}")


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="BASTON V2 - Entrenamiento de modelo de voz",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  # Pipeline completo (con GPU):
  python entrenar_modelo.py --audios mi_voz.ogg --epocas 20 --evaluar

  # Varios audios de entrada:
  python entrenar_modelo.py --audios voz1.ogg voz2.mp3 --epocas 30 --evaluar

  # Solo preparar dataset:
  python entrenar_modelo.py --audios voz.ogg --solo-dataset

  # Solo evaluar modelo existente (audios ya generados):
  python entrenar_modelo.py --solo-evaluar --referencia voz_original.wav

  # Incluir frases de batería (10%..100%):
  python entrenar_modelo.py --audios voz.ogg --incluir-bateria --evaluar
        """
    )
    parser.add_argument("--audios", nargs='+',
                        help="Audio(s) de entrada con la voz a clonar (OGG, MP3, WAV, etc.)")
    parser.add_argument("--epocas", type=int, default=20,
                        help="Épocas de fine-tuning (default: 20)")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-6,
                        help="Learning rate (default: 5e-6)")
    parser.add_argument("--idioma", default="es",
                        help="Idioma para transcripción Whisper (default: es)")
    parser.add_argument("--evaluar", action="store_true",
                        help="Generar métricas y gráficas de evaluación")
    parser.add_argument("--incluir-bateria", action="store_true",
                        help="Incluir frases de nivel de batería")
    parser.add_argument("--solo-dataset", action="store_true",
                        help="Solo preparar dataset, no entrenar")
    parser.add_argument("--solo-evaluar", action="store_true",
                        help="Solo evaluar audios ya generados")
    parser.add_argument("--referencia", type=str, default=None,
                        help="Audio de referencia para evaluación (la voz original)")
    parser.add_argument("--modelo", type=str, default=None,
                        help="Directorio del modelo fine-tuned")
    args = parser.parse_args()

    print("=" * 60)
    print("  BASTON V2 - Entrenamiento del Modelo de Voz")
    print("  Gina Alvarado & Samuel Cuta Barrera")
    print("  Universidad de Cundinamarca - 2026")
    print("=" * 60)

    ensure_dirs()

    # ── Solo evaluar ──
    if args.solo_evaluar:
        # Buscar audios generados
        archivos = {}
        for nombre in FRASES_BASTON:
            wav = OUTPUT_DIR / f"{nombre}.wav"
            if wav.exists():
                archivos[nombre] = wav
        if not archivos:
            print(f"  ERROR: No hay audios en {OUTPUT_DIR}/")
            sys.exit(1)

        # Buscar referencia
        ref = args.referencia
        if ref is None:
            refs = list(DATASET_DIR.glob("*_full.wav")) + list(DATASET_DIR.glob("*_convertido.wav"))
            if refs:
                ref = str(refs[0])
                print(f"  Referencia auto-detectada: {ref}")
            else:
                print("  ERROR: Especifica --referencia con el audio de la voz original")
                sys.exit(1)

        evaluar_completo(archivos, ref)
        return

    # ── Necesitamos audios de entrada ──
    if not args.audios:
        parser.error("Se requiere --audios con al menos un archivo de audio")

    # Verificar que existan
    for a in args.audios:
        if not Path(a).exists():
            print(f"  ERROR: No se encuentra: {a}")
            sys.exit(1)

    # ── PASO 1: Preparar dataset ──
    metadata, clips = preparar_dataset(args.audios, args.idioma)

    if args.solo_dataset:
        print(f"\n  Dataset listo en: {DATASET_DIR}/")
        print(f"  Para entrenar: python entrenar_modelo.py --epocas {args.epocas} --evaluar")
        return

    # Referencia = primer audio convertido
    refs = list(DATASET_DIR.glob("*_full.wav"))
    referencia_wav = str(refs[0]) if refs else str(clips[0])

    # ── PASO 2: Entrenar ──
    model_path, metrics = entrenar_voz(
        dataset_dir=str(DATASET_DIR),
        output_dir=str(args.modelo or MODEL_DIR),
        epocas=args.epocas,
        batch_size=args.batch_size,
        lr=args.lr,
    )

    # ── PASO 3: Generar frases ──
    archivos = generar_frases(model_path, referencia_wav, args.incluir_bateria)

    # ── PASO 4: Header C ──
    generar_header_c(archivos)

    # ── PASO 5: Evaluar ──
    if args.evaluar:
        evaluar_completo(archivos, referencia_wav, metrics)

    print("\n" + "=" * 60)
    print("  COMPLETADO")
    print("=" * 60)
    print(f"  Dataset:  {DATASET_DIR}/")
    print(f"  Modelo:   {MODEL_DIR}/")
    print(f"  Audios:   {OUTPUT_DIR}/")
    print(f"  Header C: {HEADER_OUTPUT}")
    if args.evaluar:
        print(f"  Métricas: {METRICS_DIR}/")
        print(f"    - curvas_aprendizaje.png     (loss vs steps)")
        print(f"    - matriz_similitud_voz.png   (ref vs generadas)")
        print(f"    - calidad_por_frase.png      (SNR, duración, etc.)")
        print(f"    - similitud_distribucion.png  (histograma similitud)")
        print(f"    - espectrogramas_comparativo.png")
        print(f"    - reporte_completo.json / .txt")


if __name__ == "__main__":
    main()
