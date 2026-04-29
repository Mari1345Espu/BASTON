/**
 * BASTON - Módulo de Reconocimiento de Voz (Implementación)
 * Bastón V2 - Gina Alvarado & Samuel Cuta Barrera
 * Universidad de Cundinamarca - 2026
 *
 * Pipeline: I2S Mic -> VAD -> MFCC -> CNN -> Comando
 */

#include "voice_recognition.h"
#include "model_data.h"

#include <driver/i2s.h>
#include <tensorflow/lite/micro/all_ops_resolver.h>
#include <tensorflow/lite/micro/micro_interpreter.h>
#include <tensorflow/lite/schema/schema_generated.h>
#include <math.h>

const char* COMMAND_LABELS[NUM_COMMANDS] = {
  "conectar", "bateria", "estado", "apagar", "desconocido"
};

// --- TFLite Micro ---
static const tflite::Model* model = nullptr;
static tflite::MicroInterpreter* interpreter = nullptr;
static TfLiteTensor* input_tensor = nullptr;
static TfLiteTensor* output_tensor = nullptr;

constexpr int kTensorArenaSize = 32 * 1024;
static uint8_t tensor_arena[kTensorArenaSize] __attribute__((aligned(16)));

// --- Buffers ---
static int16_t audio_buffer[AUDIO_SAMPLES];
static float mfcc_features[NUM_MFCC_FRAMES * NUM_MFCC_FEATURES];
static float last_confidence = 0.0f;

static const float CONFIDENCE_THRESHOLD = 0.70f;
static const int16_t VAD_THRESHOLD = 500;

// =====================================================
// MFCC simplificada para ESP32
// =====================================================

static float hamming_window[512];
static bool hamming_initialized = false;

static void init_hamming_window(int size) {
  if (hamming_initialized) return;
  for (int i = 0; i < size; i++) {
    hamming_window[i] = 0.54f - 0.46f * cosf(2.0f * M_PI * i / (size - 1));
  }
  hamming_initialized = true;
}

#define NUM_MEL_FILTERS 26
#define FFT_SIZE 512

static void compute_power_spectrum(const float* frame, int frame_size, float* power, int fft_size) {
  int half = fft_size / 2 + 1;
  for (int k = 0; k < half; k++) {
    float real_sum = 0.0f, imag_sum = 0.0f;
    for (int n = 0; n < frame_size; n++) {
      float angle = 2.0f * M_PI * k * n / fft_size;
      real_sum += frame[n] * cosf(angle);
      imag_sum -= frame[n] * sinf(angle);
    }
    power[k] = (real_sum * real_sum + imag_sum * imag_sum) / fft_size;
  }
}

static float hz_to_mel(float hz) { return 2595.0f * log10f(1.0f + hz / 700.0f); }
static float mel_to_hz(float mel) { return 700.0f * (powf(10.0f, mel / 2595.0f) - 1.0f); }

static void compute_mfcc_frame(const float* power_spectrum, int spectrum_size, float* mfcc_out, int num_coeffs) {
  float mel_low = hz_to_mel(300.0f);
  float mel_high = hz_to_mel(SAMPLE_RATE / 2.0f);

  float mel_points[NUM_MEL_FILTERS + 2];
  for (int i = 0; i < NUM_MEL_FILTERS + 2; i++)
    mel_points[i] = mel_low + (mel_high - mel_low) * i / (NUM_MEL_FILTERS + 1);

  float hz_points[NUM_MEL_FILTERS + 2];
  for (int i = 0; i < NUM_MEL_FILTERS + 2; i++)
    hz_points[i] = mel_to_hz(mel_points[i]);

  int bin_points[NUM_MEL_FILTERS + 2];
  for (int i = 0; i < NUM_MEL_FILTERS + 2; i++)
    bin_points[i] = (int)floorf((FFT_SIZE + 1) * hz_points[i] / SAMPLE_RATE);

  float filter_energies[NUM_MEL_FILTERS];
  for (int m = 0; m < NUM_MEL_FILTERS; m++) {
    filter_energies[m] = 0.0f;
    for (int k = bin_points[m]; k < bin_points[m + 1]; k++) {
      if (k < spectrum_size) {
        float w = (float)(k - bin_points[m]) / (bin_points[m + 1] - bin_points[m]);
        filter_energies[m] += power_spectrum[k] * w;
      }
    }
    for (int k = bin_points[m + 1]; k < bin_points[m + 2]; k++) {
      if (k < spectrum_size) {
        float w = (float)(bin_points[m + 2] - k) / (bin_points[m + 2] - bin_points[m + 1]);
        filter_energies[m] += power_spectrum[k] * w;
      }
    }
    filter_energies[m] = logf(filter_energies[m] + 1e-10f);
  }

  for (int i = 0; i < num_coeffs; i++) {
    mfcc_out[i] = 0.0f;
    for (int j = 0; j < NUM_MEL_FILTERS; j++)
      mfcc_out[i] += filter_energies[j] * cosf(M_PI * i * (j + 0.5f) / NUM_MEL_FILTERS);
  }
}

static void extract_mfcc(const int16_t* audio, int audio_len, float* features, int num_frames, int num_coeffs) {
  init_hamming_window(FFT_SIZE);
  int hop_length = (audio_len - FFT_SIZE) / (num_frames - 1);
  if (hop_length < 1) hop_length = 1;

  float frame_buffer[FFT_SIZE];
  float power_spectrum[FFT_SIZE / 2 + 1];

  for (int f = 0; f < num_frames; f++) {
    int start = f * hop_length;
    for (int i = 0; i < FFT_SIZE; i++) {
      int idx = start + i;
      frame_buffer[i] = (idx < audio_len) ? ((float)audio[idx] / 32768.0f) * hamming_window[i] : 0.0f;
    }
    compute_power_spectrum(frame_buffer, FFT_SIZE, power_spectrum, FFT_SIZE);
    compute_mfcc_frame(power_spectrum, FFT_SIZE / 2 + 1, &features[f * num_coeffs], num_coeffs);
  }
}

// =====================================================
// I2S
// =====================================================

static bool init_i2s_mic() {
  i2s_config_t i2s_config = {
    .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX),
    .sample_rate = SAMPLE_RATE,
    .bits_per_sample = I2S_BITS_PER_SAMPLE_16BIT,
    .channel_format = I2S_CHANNEL_FMT_ONLY_LEFT,
    .communication_format = I2S_COMM_FORMAT_STAND_I2S,
    .intr_alloc_flags = ESP_INTR_FLAG_LEVEL1,
    .dma_buf_count = 4,
    .dma_buf_len = 1024,
    .use_apll = false,
    .tx_desc_auto_clear = false,
    .fixed_mclk = 0
  };
  i2s_pin_config_t pin_config = {
    .bck_io_num = I2S_MIC_SCK_PIN,
    .ws_io_num = I2S_MIC_WS_PIN,
    .data_out_num = I2S_PIN_NO_CHANGE,
    .data_in_num = I2S_MIC_SD_PIN
  };

  esp_err_t err = i2s_driver_install(I2S_MIC_PORT, &i2s_config, 0, NULL);
  if (err != ESP_OK) { Serial.printf("Error I2S install: %d\n", err); return false; }
  err = i2s_set_pin(I2S_MIC_PORT, &pin_config);
  if (err != ESP_OK) { Serial.printf("Error I2S pin: %d\n", err); return false; }
  return true;
}

static bool read_audio() {
  size_t total_bytes = AUDIO_SAMPLES * sizeof(int16_t);
  size_t offset = 0;
  while (offset < total_bytes) {
    size_t to_read = min((size_t)1024, total_bytes - offset);
    size_t bytes_read = 0;
    esp_err_t err = i2s_read(I2S_MIC_PORT, ((uint8_t*)audio_buffer) + offset, to_read, &bytes_read, portMAX_DELAY);
    if (err != ESP_OK) return false;
    offset += bytes_read;
  }
  return true;
}

bool voice_activity_detected(const int16_t* samples, size_t length) {
  int64_t sum_sq = 0;
  for (size_t i = 0; i < length; i++)
    sum_sq += (int32_t)samples[i] * (int32_t)samples[i];
  return sqrtf((float)sum_sq / length) > VAD_THRESHOLD;
}

// =====================================================
// API
// =====================================================

bool voice_recognition_init() {
  Serial.println("[VR] Inicializando...");
  if (!init_i2s_mic()) return false;

  model = tflite::GetModel(g_model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) return false;

  static tflite::AllOpsResolver resolver;
  static tflite::MicroInterpreter static_interpreter(model, resolver, tensor_arena, kTensorArenaSize);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) return false;
  input_tensor = interpreter->input(0);
  output_tensor = interpreter->output(0);

  Serial.printf("[VR] Listo. Arena: %d bytes\n", interpreter->arena_used_bytes());
  return true;
}

VoiceCommand voice_recognition_listen() {
  if (!read_audio()) return CMD_NONE;
  if (!voice_activity_detected(audio_buffer, AUDIO_SAMPLES)) return CMD_NONE;

  extract_mfcc(audio_buffer, AUDIO_SAMPLES, mfcc_features, NUM_MFCC_FRAMES, NUM_MFCC_FEATURES);

  for (int i = 0; i < NUM_MFCC_FRAMES * NUM_MFCC_FEATURES; i++)
    input_tensor->data.f[i] = mfcc_features[i];

  if (interpreter->Invoke() != kTfLiteOk) return CMD_NONE;

  float max_score = -1.0f;
  int max_index = -1;
  for (int i = 0; i < NUM_COMMANDS; i++) {
    float score = output_tensor->data.f[i];
    if (score > max_score) { max_score = score; max_index = i; }
  }
  last_confidence = max_score;

  if (max_score < CONFIDENCE_THRESHOLD) return CMD_UNKNOWN;
  Serial.printf("[VR] '%s' (%.2f)\n", COMMAND_LABELS[max_index], max_score);
  return (VoiceCommand)max_index;
}

float voice_recognition_confidence() { return last_confidence; }

void voice_recognition_deinit() {
  i2s_driver_uninstall(I2S_MIC_PORT);
}
