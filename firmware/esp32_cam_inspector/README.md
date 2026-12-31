# ESP32-CAM Inspection Client

This firmware turns an AI-Thinker ESP32-CAM into a capture client for the PCB Defect Inspector API.

## Status

**Untested firmware draft.** This sketch has not been compiled against the ESP32 Arduino core or validated on physical hardware yet; hardware validation requires Myan's ESP32-CAM board, a fixed camera mount, controlled lighting, and real PCB photographs. No hardware latency or accuracy claim is made.

## Setup

1. Install the ESP32 board package in Arduino IDE.
2. Select **AI Thinker ESP32-CAM**.
3. Copy `config.example.h` to `config.h`.
4. Set Wi-Fi credentials and the API computer's LAN address in `config.h`.
5. Start the API on the computer:

   ```bash
   pip install -e '.[api]'
   uvicorn pcb_defect_inspector.api:app --host 0.0.0.0 --port 8000
   ```

6. Upload the sketch and open Serial Monitor at 115200 baud.
7. Fix the camera and board in a repeatable position before collecting evaluation data.

## Safety and privacy

- Never commit `config.h`.
- Use a trusted local network for the prototype.
- Do not upload proprietary board images to a public service.
- The LED is an indicator only; it is not a safety-rated reject mechanism.
