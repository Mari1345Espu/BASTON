/**
 * BASTON - Motor de Síntesis de Voz
 * Bastón V2 - Gina Alvarado & Samuel Cuta Barrera
 * Universidad de Cundinamarca - 2026
 */

#ifndef TTS_ENGINE_H
#define TTS_ENGINE_H

#include <Arduino.h>

// --- Speaker I2S ---
#define I2S_SPK_PORT        I2S_NUM_1
#define I2S_SPK_WS_PIN      12
#define I2S_SPK_SCK_PIN     14
#define I2S_SPK_SD_PIN      27

#define TTS_SAMPLE_RATE     16000
#define TTS_BITS_PER_SAMPLE 16

// --- Frases predefinidas ---
enum TTSPhrase {
  TTS_BIENVENIDO = 0,
  TTS_CONECTANDO,
  TTS_CONECTADO,
  TTS_BATERIA_INFO,
  TTS_ESTADO_OK,
  TTS_ESTADO_ERROR,
  TTS_APAGANDO,
  TTS_NO_ENTENDI,
  TTS_OBSTACULO_CERCA,
  TTS_PHRASE_COUNT
};

bool tts_init();
void tts_speak(TTSPhrase phrase);
void tts_beep(uint16_t frequency, uint16_t duration_ms);
void tts_play_raw(const int16_t* samples, size_t length);
void tts_set_volume(uint8_t volume);
void tts_deinit();

#endif
