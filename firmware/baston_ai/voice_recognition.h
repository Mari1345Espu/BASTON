/**
 * BASTON - Módulo de Reconocimiento de Voz
 * Bastón V2 - Gina Alvarado & Samuel Cuta Barrera
 * Universidad de Cundinamarca - 2026
 * 
 * Reconocimiento de comandos en español usando TensorFlow Lite Micro.
 * Comandos soportados: "conectar", "batería", "estado", "apagar"
 */

#ifndef VOICE_RECOGNITION_H
#define VOICE_RECOGNITION_H

#include <Arduino.h>

// --- Configuración de audio I2S (micrófono INMP441) ---
#define I2S_MIC_PORT        I2S_NUM_0
#define I2S_MIC_WS_PIN      25
#define I2S_MIC_SCK_PIN     26
#define I2S_MIC_SD_PIN      33

// --- Parámetros de audio ---
#define SAMPLE_RATE         16000
#define AUDIO_LENGTH_MS     1000
#define AUDIO_SAMPLES       (SAMPLE_RATE * AUDIO_LENGTH_MS / 1000)
#define NUM_MFCC_FEATURES   13
#define NUM_MFCC_FRAMES     32

// --- Comandos reconocidos ---
enum VoiceCommand {
  CMD_NONE = -1,
  CMD_CONECTAR = 0,
  CMD_BATERIA = 1,
  CMD_ESTADO = 2,
  CMD_APAGAR = 3,
  CMD_UNKNOWN = 4
};

#define NUM_COMMANDS 5

extern const char* COMMAND_LABELS[NUM_COMMANDS];

bool voice_recognition_init();
VoiceCommand voice_recognition_listen();
float voice_recognition_confidence();
bool voice_activity_detected(const int16_t* samples, size_t length);
void voice_recognition_deinit();

#endif
