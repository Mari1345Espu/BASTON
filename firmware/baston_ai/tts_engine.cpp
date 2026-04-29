/**
 * BASTON - Motor de Síntesis de Voz (Implementación)
 * Bastón V2 - Gina Alvarado & Samuel Cuta Barrera
 * Universidad de Cundinamarca - 2026
 *
 * Reproduce audio pregrabado con voz clonada (desde audio_data.h).
 * Si audio_data.h no existe, usa tonos de síntesis como fallback.
 * Los audios se generan con: voice_cloning/clonar_voz.py
 */

#include "tts_engine.h"
#include <driver/i2s.h>
#include <math.h>

// --- Audio pregrabado (generado por clonar_voz.py) ---
#if __has_include("audio_data.h")
  #include "audio_data.h"
  #define HAS_PRERECORDED_AUDIO 1
#else
  #define HAS_PRERECORDED_AUDIO 0
#endif

static uint8_t current_volume = 80;

static const char* phrase_text[] = {
  "Bastón inteligente activado",
  "Conectando",
  "Conexión establecida",
  "Nivel de batería",
  "Sistema funcionando correctamente",
  "Se detectó un problema",
  "Apagando sistema",
  "No entendí el comando",
  "Obstáculo detectado"
};

// Tonos fallback
static const uint16_t phrase_freq[] = {
  880, 660, 880, 440, 523, 330, 220, 294, 1047
};
static const uint16_t phrase_duration_ms[] = {
  500, 300, 400, 400, 400, 600, 800, 300, 200
};

// =====================================================
// I2S Speaker
// =====================================================

static bool init_i2s_speaker() {
  i2s_config_t cfg = {
    .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_TX),
    .sample_rate = TTS_SAMPLE_RATE,
    .bits_per_sample = (i2s_bits_per_sample_t)TTS_BITS_PER_SAMPLE,
    .channel_format = I2S_CHANNEL_FMT_ONLY_LEFT,
    .communication_format = I2S_COMM_FORMAT_STAND_I2S,
    .intr_alloc_flags = ESP_INTR_FLAG_LEVEL1,
    .dma_buf_count = 4,
    .dma_buf_len = 1024,
    .use_apll = false,
    .tx_desc_auto_clear = true,
    .fixed_mclk = 0
  };
  i2s_pin_config_t pins = {
    .bck_io_num = I2S_SPK_SCK_PIN,
    .ws_io_num = I2S_SPK_WS_PIN,
    .data_out_num = I2S_SPK_SD_PIN,
    .data_in_num = I2S_PIN_NO_CHANGE
  };

  esp_err_t err = i2s_driver_install(I2S_SPK_PORT, &cfg, 0, NULL);
  if (err != ESP_OK) return false;
  err = i2s_set_pin(I2S_SPK_PORT, &pins);
  return err == ESP_OK;
}

// =====================================================
// Reproducción de audio pregrabado desde PROGMEM
// =====================================================

#if HAS_PRERECORDED_AUDIO

#define PLAYBACK_CHUNK 512
static int16_t playback_buffer[PLAYBACK_CHUNK];

static void play_progmem_audio(const int16_t* pgm_data, size_t num_samples) {
  float vol = current_volume / 100.0f;
  size_t offset = 0;

  while (offset < num_samples) {
    size_t chunk = min((size_t)PLAYBACK_CHUNK, num_samples - offset);

    // Leer desde Flash (PROGMEM) y aplicar volumen
    for (size_t i = 0; i < chunk; i++) {
      int16_t sample = (int16_t)pgm_read_word(&pgm_data[offset + i]);
      playback_buffer[i] = (int16_t)(sample * vol);
    }

    size_t bytes_written;
    i2s_write(I2S_SPK_PORT, playback_buffer, chunk * sizeof(int16_t),
              &bytes_written, portMAX_DELAY);
    offset += chunk;
  }

  // Silencio breve al final para evitar clicks
  memset(playback_buffer, 0, 256 * sizeof(int16_t));
  size_t bw;
  i2s_write(I2S_SPK_PORT, playback_buffer, 256 * sizeof(int16_t), &bw, portMAX_DELAY);
}

#endif  // HAS_PRERECORDED_AUDIO

// =====================================================
// Generación de tonos (fallback + beeps)
// =====================================================

#define TONE_BUFFER_SIZE 512
static int16_t tone_buffer[TONE_BUFFER_SIZE];

static void generate_and_play_tone(uint16_t frequency, uint16_t duration_ms) {
  uint32_t total = (uint32_t)TTS_SAMPLE_RATE * duration_ms / 1000;
  float vol = current_volume / 100.0f;
  float phase = 0.0f;
  float inc = 2.0f * M_PI * frequency / TTS_SAMPLE_RATE;

  uint32_t written = 0;
  while (written < total) {
    uint32_t chunk = min((uint32_t)TONE_BUFFER_SIZE, total - written);
    uint32_t fade = TTS_SAMPLE_RATE / 100;

    for (uint32_t i = 0; i < chunk; i++) {
      uint32_t pos = written + i;
      float env = 1.0f;
      if (pos < fade) env = (float)pos / fade;
      else if (pos > total - fade) env = (float)(total - pos) / fade;

      tone_buffer[i] = (int16_t)(sinf(phase) * vol * env * 16000);
      phase += inc;
      if (phase >= 2.0f * M_PI) phase -= 2.0f * M_PI;
    }

    size_t bw;
    i2s_write(I2S_SPK_PORT, tone_buffer, chunk * sizeof(int16_t), &bw, portMAX_DELAY);
    written += chunk;
  }

  memset(tone_buffer, 0, 256 * sizeof(int16_t));
  size_t bw;
  i2s_write(I2S_SPK_PORT, tone_buffer, 256 * sizeof(int16_t), &bw, portMAX_DELAY);
}

static void play_descending_tone(uint16_t start_f, uint16_t end_f, uint16_t dur_ms) {
  uint32_t total = (uint32_t)TTS_SAMPLE_RATE * dur_ms / 1000;
  float vol = current_volume / 100.0f;
  float phase = 0.0f;

  uint32_t written = 0;
  while (written < total) {
    uint32_t chunk = min((uint32_t)TONE_BUFFER_SIZE, total - written);
    for (uint32_t i = 0; i < chunk; i++) {
      uint32_t pos = written + i;
      float t = (float)pos / total;
      float freq = start_f + (end_f - start_f) * t;
      float inc = 2.0f * M_PI * freq / TTS_SAMPLE_RATE;

      float env = 1.0f;
      uint32_t fade = TTS_SAMPLE_RATE / 100;
      if (pos < fade) env = (float)pos / fade;
      else if (pos > total - fade) env = (float)(total - pos) / fade;

      tone_buffer[i] = (int16_t)(sinf(phase) * vol * env * 16000);
      phase += inc;
      if (phase >= 2.0f * M_PI) phase -= 2.0f * M_PI;
    }
    size_t bw;
    i2s_write(I2S_SPK_PORT, tone_buffer, chunk * sizeof(int16_t), &bw, portMAX_DELAY);
    written += chunk;
  }
}

// =====================================================
// API Pública
// =====================================================

bool tts_init() {
  Serial.println("[TTS] Inicializando...");
  if (!init_i2s_speaker()) return false;

#if HAS_PRERECORDED_AUDIO
  Serial.println("[TTS] Audio pregrabado con voz clonada ACTIVO");
#else
  Serial.println("[TTS] AVISO: Sin audio_data.h - usando tonos de fallback");
  Serial.println("[TTS] Genera audios con: python voice_cloning/clonar_voz.py");
#endif

  Serial.println("[TTS] Listo.");
  return true;
}

void tts_speak(TTSPhrase phrase) {
  if (phrase >= TTS_PHRASE_COUNT) return;
  Serial.printf("[TTS] \"%s\"\n", phrase_text[phrase]);

#if HAS_PRERECORDED_AUDIO
  // --- Reproducir audio pregrabado con voz clonada ---
  if (phrase < NUM_AUDIO_PHRASES && audio_phrases_len[phrase] > 0) {
    play_progmem_audio(audio_phrases[phrase], audio_phrases_len[phrase]);
    return;
  }
#endif

  // --- Fallback: tonos de síntesis ---
  switch (phrase) {
    case TTS_APAGANDO:
      play_descending_tone(880, 110, phrase_duration_ms[phrase]);
      break;
    case TTS_ESTADO_ERROR:
      generate_and_play_tone(330, 200);
      delay(100);
      generate_and_play_tone(220, 300);
      break;
    case TTS_BIENVENIDO:
      generate_and_play_tone(523, 150);
      generate_and_play_tone(659, 150);
      generate_and_play_tone(784, 300);
      break;
    case TTS_OBSTACULO_CERCA:
      generate_and_play_tone(1047, 100);
      delay(50);
      generate_and_play_tone(1047, 100);
      break;
    default:
      generate_and_play_tone(phrase_freq[phrase], phrase_duration_ms[phrase]);
      break;
  }
}

void tts_beep(uint16_t frequency, uint16_t duration_ms) {
  generate_and_play_tone(frequency, duration_ms);
}

void tts_play_raw(const int16_t* samples, size_t length) {
  float vol = current_volume / 100.0f;
  size_t offset = 0;
  while (offset < length) {
    size_t chunk = min((size_t)TONE_BUFFER_SIZE, length - offset);
    for (size_t i = 0; i < chunk; i++)
      tone_buffer[i] = (int16_t)(samples[offset + i] * vol);
    size_t bw;
    i2s_write(I2S_SPK_PORT, tone_buffer, chunk * sizeof(int16_t), &bw, portMAX_DELAY);
    offset += chunk;
  }
}

void tts_set_volume(uint8_t volume) {
  current_volume = (volume > 100) ? 100 : volume;
  Serial.printf("[TTS] Volumen: %d%%\n", current_volume);
}

void tts_deinit() {
  memset(tone_buffer, 0, TONE_BUFFER_SIZE * sizeof(int16_t));
  size_t bw;
  i2s_write(I2S_SPK_PORT, tone_buffer, TONE_BUFFER_SIZE * sizeof(int16_t), &bw, portMAX_DELAY);
  i2s_driver_uninstall(I2S_SPK_PORT);
}
