# Clonación de Voz - BASTON V2

## Guía rápida

### Opción A: Edge TTS (recomendada, sin GPU)

```bash
cd voice_cloning
pip install -r requirements.txt

# Generar con voz colombiana masculina
python clonar_voz.py --metodo edge --voz es-CO-GonzaloNeural

# O voz colombiana femenina
python clonar_voz.py --metodo edge --voz es-CO-SalomeNeural

# Ver todas las voces disponibles
python clonar_voz.py --listar-voces
```

### Opción B: Clonación real (necesita GPU / Google Colab)

```bash
# 1. Grabar 15 segundos de tu voz
python grabar_referencia.py

# 2. Clonar voz y generar frases
python clonar_voz.py --metodo xtts --referencia referencia_voz.wav
```

### Para Google Colab (XTTS sin GPU local)

```python
# En una celda de Colab:
!pip install TTS soundfile numpy

from TTS.api import TTS
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cuda")

frases = {
    "tts_bienvenido": "Bastón inteligente activado",
    "tts_conectando": "Conectando",
    "tts_conectado": "Conexión establecida",
    "tts_bateria_info": "Nivel de batería",
    "tts_estado_ok": "Sistema funcionando correctamente",
    "tts_estado_error": "Se detectó un problema",
    "tts_apagando": "Apagando sistema",
    "tts_no_entendi": "No entendí el comando",
    "tts_obstaculo_cerca": "Obstáculo detectado",
}

# Subir tu audio de referencia a Colab primero
for nombre, texto in frases.items():
    tts.tts_to_file(text=texto, speaker_wav="mi_voz.wav",
                     language="es", file_path=f"{nombre}.wav")
```

Luego descarga los WAVs y ejecuta localmente:
```bash
python clonar_voz.py --solo-header
```

### Resultado

El script genera:
- `output_audio/*.wav` - Archivos de audio para verificar
- `firmware/baston_ai/audio_data.h` - Header C con los audios en PROGMEM

El firmware detecta automáticamente si `audio_data.h` existe. Si no, usa tonos de fallback.
