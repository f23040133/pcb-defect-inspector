/*
 * PCB Defect Inspector — ESP32-CAM capture client (untested firmware draft)
 *
 * Captures a JPEG, sends it to the FastAPI /api/inspect/device endpoint as
 * multipart form data, and lights the onboard LED when the API returns a defect.
 * Copy config.example.h to config.h and fill in local values. Never commit
 * config.h or real Wi-Fi credentials.
 */

#include <WiFi.h>
#include <HTTPClient.h>
#include "esp_camera.h"
#include "config.h"

// AI-Thinker ESP32-CAM pin map.
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27
#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22
#define STATUS_LED         33

#ifndef WIFI_CONNECT_TIMEOUT_MS
#define WIFI_CONNECT_TIMEOUT_MS 20000
#endif

static bool cameraReady = false;

bool startCamera() {
  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk = XCLK_GPIO_NUM;
  config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;
  config.frame_size = FRAMESIZE_VGA;
  config.jpeg_quality = 12;
  config.fb_count = 1;
  return esp_camera_init(&config) == ESP_OK;
}

bool connectWiFiWithTimeout(unsigned long timeoutMs) {
  if (WiFi.status() == WL_CONNECTED) {
    return true;
  }
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  unsigned long started = millis();
  while (WiFi.status() != WL_CONNECTED && (millis() - started) < timeoutMs) {
    delay(500);
    Serial.print(".");
  }
  if (WiFi.status() == WL_CONNECTED) {
    Serial.printf("\nConnected: %s\n", WiFi.localIP().toString().c_str());
    return true;
  }
  Serial.println("\nWi-Fi connection timed out");
  return false;
}

// Matches both compact ("verdict":"defect") and spaced ("verdict": "defect") JSON.
bool isDefectVerdict(const String& response) {
  int keyPos = response.indexOf("\"verdict\"");
  if (keyPos < 0) {
    return false;
  }
  int colonPos = response.indexOf(':', keyPos + 9);
  if (colonPos < 0) {
    return false;
  }
  int pos = colonPos + 1;
  while (pos < (int)response.length() &&
         (response[pos] == ' ' || response[pos] == '\t' ||
          response[pos] == '\r' || response[pos] == '\n')) {
    pos++;
  }
  return response.substring(pos, pos + 8) == "\"defect\"";
}

bool captureAndInspect() {
  if (!cameraReady) {
    Serial.println("Camera not ready; skipping capture");
    return false;
  }
  camera_fb_t* frame = esp_camera_fb_get();
  if (!frame) {
    Serial.println("Camera capture failed");
    return false;
  }

  const String boundary = "----PCBDefectInspectorBoundary";
  String prefix = "--" + boundary + "\r\n";
  prefix += "Content-Disposition: form-data; name=\"image\"; filename=\"board.jpg\"\r\n";
  prefix += "Content-Type: image/jpeg\r\n\r\n";
  String suffix = "\r\n--" + boundary + "--\r\n";

  size_t bodyLength = prefix.length() + frame->len + suffix.length();
  uint8_t* body = (uint8_t*)malloc(bodyLength);
  if (!body) {
    esp_camera_fb_return(frame);
    Serial.println("Not enough memory for request body");
    return false;
  }
  memcpy(body, prefix.c_str(), prefix.length());
  memcpy(body + prefix.length(), frame->buf, frame->len);
  memcpy(body + prefix.length() + frame->len, suffix.c_str(), suffix.length());
  esp_camera_fb_return(frame);

  HTTPClient http;
  http.setTimeout(15000);
  http.begin(INSPECT_URL);
  http.addHeader("Content-Type", "multipart/form-data; boundary=" + boundary);
  int status = http.POST(body, bodyLength);
  String response = http.getString();
  http.end();
  free(body);

  Serial.printf("Inspection HTTP status: %d\n", status);
  Serial.println(response);
  bool defect = status == 200 && isDefectVerdict(response);
  digitalWrite(STATUS_LED, defect ? LOW : HIGH);  // AI-Thinker LED is active-low.
  return status == 200;
}

void setup() {
  Serial.begin(115200);
  pinMode(STATUS_LED, OUTPUT);
  digitalWrite(STATUS_LED, HIGH);
  cameraReady = startCamera();
  if (!cameraReady) {
    Serial.println("Camera initialisation failed");
    return;
  }
  connectWiFiWithTimeout(WIFI_CONNECT_TIMEOUT_MS);
}

void loop() {
  if (!cameraReady) {
    delay(CAPTURE_INTERVAL_MS);
    return;
  }
  if (WiFi.status() != WL_CONNECTED) {
    connectWiFiWithTimeout(WIFI_CONNECT_TIMEOUT_MS);
  }
  if (WiFi.status() == WL_CONNECTED) {
    captureAndInspect();
  }
  delay(CAPTURE_INTERVAL_MS);
}
