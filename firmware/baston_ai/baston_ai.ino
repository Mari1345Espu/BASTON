/**
 * ============================================================
 *  BASTON V2 - Bastón Inteligente con IA
 *  Gina Alvarado & Samuel Cuta Barrera
 *  Universidad de Cundinamarca - 2026
 * ============================================================
 *
 * Módulos:
 *   - Reconocimiento de voz (TinyML / TFLite Micro)
 *   - Síntesis de voz con audio pregrabado (voz clonada)
 *   - Detección de obstáculos con filtro Kalman
 *   - Alertas sonoras inteligentes por proximidad
 *
 * Hardware:
 *   - ESP32 WROOM-32
 *   - Micrófono I2S: INMP441  (pines 25/26/33)
 *   - DAC I2S: MAX98357A       (pines 12/14/27)
 *   - Sensor ultrasónico HC-SR04
 *   - Buzzer / Altavoz 8Ω 1W
 */

#include "voice_recognition.h"
#include "tts_engine.h"

// ============================================================
// Configuración de pines
// ============================================================
#define LED_STATUS_PIN    2
#define BATTERY_ADC_PIN   34

// Sensor ultrasónico HC-SR04
#define TRIG_PIN          4
#define ECHO_PIN          5

// Buzzer para alertas Kalman (puede ser el mismo speaker I2S)
#define BUZZER_PIN        15

// ============================================================
// Constantes de detección
// ============================================================
#define DISTANCIA_PELIGRO 300    // mm - zona roja
#define DISTANCIA_PRECAU  800    // mm - zona amarilla
#define DISTANCIA_MAX     4000   // mm - rango máximo del sensor

#define LISTEN_INTERVAL   100    // ms entre escuchas de voz
#define SENSOR_INTERVAL   50     // ms entre lecturas del sensor

// ============================================================
// Filtro de Kalman para sensor de distancia
// ============================================================
struct Kalman {
  float Q = 0.1f;   // ruido del proceso
  float R = 2.0f;   // ruido del sensor
  float P = 1.0f;   // incertidumbre
  float x = 0.0f;   // estimación actual

  float update(float z) {
    P = P + Q;
    float K = P / (P + R);
    x = x + K * (z - x);
    P = (1 - K) * P;
    return x;
  }
};

Kalman kalman;

// ============================================================
// Estado del sistema
// ============================================================
enum SystemState {
  STATE_IDLE,
  STATE_LISTENING,
  STATE_PROCESSING,
  STATE_RESPONDING,
  STATE_SHUTDOWN
};

static SystemState current_state = STATE_IDLE;
static bool system_active = true;
static unsigned long last_listen_time = 0;
static unsigned long last_sensor_time = 0;

// Variables de alerta (para buzzer/tono)
static float   tono_hz       = 0;
static uint16_t patron_on_ms  = 0;
static uint16_t patron_off_ms = 0;
static bool    buzzer_on      = false;
static unsigned long buzzer_toggle_time = 0;

// Variables Kalman
static float distanciaAnteriorK = 0;
static unsigned long tAnteriorK = 0;

// ============================================================
// Sensor ultrasónico HC-SR04
// ============================================================
float leer_distancia_mm() {
  digitalWrite(TRIG_PIN, LOW);
  delayMicroseconds(2);
  digitalWrite(TRIG_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG_PIN, LOW);

  long duracion = pulseIn(ECHO_PIN, HIGH, 30000);  // timeout 30ms
  if (duracion == 0) return DISTANCIA_MAX;

  // Velocidad del sonido: ~343 m/s = 0.343 mm/µs
  // Ida y vuelta: distancia = duracion * 0.343 / 2
  float distancia = duracion * 0.1715f;

  if (distancia > DISTANCIA_MAX) distancia = DISTANCIA_MAX;
  return distancia;
}

// ============================================================
// Detección inteligente con Kalman
// ============================================================
void setAlertaKalman(int distanciaRaw, bool hayObstaculo) {
  if (!hayObstaculo) {
    tono_hz = 0;
    patron_on_ms = 0;
    patron_off_ms = 0;
    return;
  }

  // Kalman filtra el ruido
  float distanciaLimpia = kalman.update((float)distanciaRaw);

  // Velocidad de acercamiento
  unsigned long ahora = millis();
  float dt = ahora - tAnteriorK;
  float velocidad = 0;

  if (dt > 0 && distanciaAnteriorK > 0) {
    velocidad = (distanciaAnteriorK - distanciaLimpia) / dt;
  }

  distanciaAnteriorK = distanciaLimpia;
  tAnteriorK = ahora;

  // Predicción de tiempo de impacto
  float tiempoImpacto = (velocidad > 0.01f)
                        ? distanciaLimpia / velocidad
                        : 99999;

  Serial.printf("  [KALMAN] dist:%.0fmm  vel:%.2fmm/ms  impacto:%.0fms\n",
                distanciaLimpia, velocidad, tiempoImpacto);

  // Alerta según distancia limpia y velocidad de acercamiento
  if (tiempoImpacto < 500 || distanciaLimpia < DISTANCIA_PELIGRO) {
    // PELIGRO: objeto muy cerca o acercándose rápido
    tono_hz       = 1200.0f;
    patron_on_ms  = 100;
    patron_off_ms = 80;
  } else if (tiempoImpacto < 1500 || distanciaLimpia < DISTANCIA_PRECAU) {
    // PRECAUCIÓN: objeto a distancia media
    tono_hz       = 800.0f;
    patron_on_ms  = 200;
    patron_off_ms = 600;
  } else {
    // Seguro
    tono_hz = 0;
    patron_on_ms = 0;
    patron_off_ms = 0;
  }
}

// ============================================================
// Control del buzzer con patrón on/off
// ============================================================
void actualizar_buzzer() {
  if (tono_hz <= 0 || patron_on_ms == 0) {
    if (buzzer_on) {
      noTone(BUZZER_PIN);
      buzzer_on = false;
    }
    return;
  }

  unsigned long ahora = millis();
  if (buzzer_on) {
    if (ahora - buzzer_toggle_time >= patron_on_ms) {
      noTone(BUZZER_PIN);
      buzzer_on = false;
      buzzer_toggle_time = ahora;
    }
  } else {
    if (ahora - buzzer_toggle_time >= patron_off_ms) {
      tone(BUZZER_PIN, (unsigned int)tono_hz);
      buzzer_on = true;
      buzzer_toggle_time = ahora;
    }
  }
}

// ============================================================
// Lectura de batería
// ============================================================
float read_battery_percentage() {
  int raw = analogRead(BATTERY_ADC_PIN);
  float voltage = raw * 2.0f * 3.3f / 4095.0f;
  float pct = (voltage - 3.0f) / (4.2f - 3.0f) * 100.0f;
  return constrain(pct, 0.0f, 100.0f);
}

// ============================================================
// Procesamiento de comandos de voz
// ============================================================
void process_command(VoiceCommand cmd) {
  current_state = STATE_RESPONDING;

  // Pausar alertas del buzzer mientras habla el asistente
  float saved_tono = tono_hz;
  tono_hz = 0;
  noTone(BUZZER_PIN);

  switch (cmd) {
    case CMD_CONECTAR:
      Serial.println("[MAIN] Comando: CONECTAR");
      tts_speak(TTS_CONECTANDO);
      delay(500);
      tts_speak(TTS_CONECTADO);
      break;

    case CMD_BATERIA: {
      Serial.println("[MAIN] Comando: BATERIA");
      float bat = read_battery_percentage();
      Serial.printf("[MAIN] Batería: %.1f%%\n", bat);
      tts_speak(TTS_BATERIA_INFO);
      // Tono indicativo: agudo=alta, grave=baja
      uint16_t freq = 220 + (uint16_t)(bat * 6.6f);
      tts_beep(freq, 300);
      break;
    }

    case CMD_ESTADO:
      Serial.println("[MAIN] Comando: ESTADO");
      tts_speak(TTS_ESTADO_OK);
      break;

    case CMD_APAGAR:
      Serial.println("[MAIN] Comando: APAGAR");
      tts_speak(TTS_APAGANDO);
      system_active = false;
      current_state = STATE_SHUTDOWN;
      return;

    case CMD_UNKNOWN:
      Serial.println("[MAIN] Comando no reconocido");
      tts_speak(TTS_NO_ENTENDI);
      break;

    default:
      break;
  }

  // Restaurar alertas
  tono_hz = saved_tono;
  current_state = STATE_IDLE;
}

// ============================================================
// Setup
// ============================================================
void setup() {
  Serial.begin(115200);
  delay(1000);

  Serial.println("============================================================");
  Serial.println("  BASTON V2 - Bastón Inteligente con IA");
  Serial.println("  Gina Alvarado & Samuel Cuta Barrera");
  Serial.println("  Universidad de Cundinamarca - 2026");
  Serial.println("============================================================");

  // Pines
  pinMode(LED_STATUS_PIN, OUTPUT);
  pinMode(BATTERY_ADC_PIN, INPUT);
  pinMode(TRIG_PIN, OUTPUT);
  pinMode(ECHO_PIN, INPUT);
  pinMode(BUZZER_PIN, OUTPUT);
  analogReadResolution(12);

  digitalWrite(LED_STATUS_PIN, HIGH);

  // Inicializar reconocimiento de voz
  if (!voice_recognition_init()) {
    Serial.println("[MAIN] ERROR: voice_recognition_init() falló");
    while (true) {
      digitalWrite(LED_STATUS_PIN, !digitalRead(LED_STATUS_PIN));
      delay(200);
    }
  }

  // Inicializar TTS
  if (!tts_init()) {
    Serial.println("[MAIN] ERROR: tts_init() falló");
    while (true) {
      digitalWrite(LED_STATUS_PIN, !digitalRead(LED_STATUS_PIN));
      delay(200);
    }
  }

  // Saludo
  tts_speak(TTS_BIENVENIDO);
  digitalWrite(LED_STATUS_PIN, LOW);

  float bat = read_battery_percentage();
  Serial.printf("[MAIN] Listo. Batería: %.1f%%\n", bat);
  Serial.println("[MAIN] Escuchando comandos + sensor activo...");
}

// ============================================================
// Loop principal
// ============================================================
void loop() {
  if (!system_active) {
    Serial.println("[MAIN] Deep sleep...");
    noTone(BUZZER_PIN);
    voice_recognition_deinit();
    tts_deinit();
    esp_deep_sleep_start();
    return;
  }

  unsigned long ahora = millis();

  // --- Lectura del sensor de distancia (cada 50ms) ---
  if (ahora - last_sensor_time >= SENSOR_INTERVAL) {
    last_sensor_time = ahora;

    float distancia = leer_distancia_mm();
    bool hayObstaculo = (distancia < DISTANCIA_MAX - 100);

    setAlertaKalman((int)distancia, hayObstaculo);

    // Alerta por voz si entra en zona de peligro (una vez)
    static bool ya_alerto_peligro = false;
    float distKalman = kalman.x;

    if (distKalman < DISTANCIA_PELIGRO && !ya_alerto_peligro) {
      tts_speak(TTS_OBSTACULO_CERCA);
      ya_alerto_peligro = true;
    } else if (distKalman > DISTANCIA_PRECAU) {
      ya_alerto_peligro = false;
    }
  }

  // --- Actualizar buzzer (patrón on/off) ---
  actualizar_buzzer();

  // --- Reconocimiento de voz (cada 100ms) ---
  if (ahora - last_listen_time >= LISTEN_INTERVAL) {
    last_listen_time = ahora;

    VoiceCommand cmd = voice_recognition_listen();
    if (cmd != CMD_NONE) {
      digitalWrite(LED_STATUS_PIN, HIGH);
      Serial.printf("[MAIN] Detectado: %s (%.2f)\n",
                    COMMAND_LABELS[cmd], voice_recognition_confidence());
      process_command(cmd);
      digitalWrite(LED_STATUS_PIN, LOW);
    }
  }
}
