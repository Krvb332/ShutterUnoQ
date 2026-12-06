// STM32U585 side of the UNO Q: drives the shutter servos.
// The Linux side (python/main.py) calls set_shutter(shutter, angle) over the Bridge.
// Servo pulses are generated here (50 Hz, 0.6-2.4 ms) so the App needs no extra library.
#include <Arduino_RouterBridge.h>

// One pin per shutter, left to right as the camera sees them.
const int PINS[] = {5, 6, 9};
const int N = sizeof(PINS) / sizeof(PINS[0]);
// Calibration knobs: SG90 pulse for 0 and 180 deg. If one buzzes at an end, shrink the range (e.g. 700..2300).
const int MIN_US = 600;
const int MAX_US = 2400;
// Mechanical mounting: on this build the shutters are closed at 90 deg and open at 0 deg.
const int CLOSED_ANGLE = 90;
const int OPEN_ANGLE = 0;

// After a move, pulse only this long, then go quiet: the SG90 holds the light flap by its gears.
// Software pulses jitter by a few us whenever Zephyr's Bridge thread interrupts them, and a pulsed
// servo chases that jitter (= it vibrates in place). Not pulsing = nothing to chase. 0 = pulse forever.
const uint32_t HOLD_MS = 700;

volatile int pulseUs[N];
volatile uint32_t activeUntil[N];

// shutter: 1..N, 0 = all; angle: 0..180 (see CLOSED_ANGLE / OPEN_ANGLE)
void set_shutter(int shutter, int angle) {
  angle = constrain(angle, 0, 180);
  int us = map(angle, 0, 180, MIN_US, MAX_US);
  for (int i = 0; i < N; i++) {
    if (shutter == 0 || shutter == i + 1) {
      pulseUs[i] = us;
      activeUntil[i] = millis() + HOLD_MS;
    }
  }
  Serial.print("Oblon ");
  Serial.print(shutter);
  Serial.print(" -> ");
  Serial.println(angle);
}

void sendPulses(bool all) {
  for (int i = 0; i < N; i++) {
    if (!all && HOLD_MS && (int32_t)(millis() - activeUntil[i]) >= 0) continue;  // settled: stay quiet
    digitalWrite(PINS[i], HIGH);
    delayMicroseconds(pulseUs[i]);
    digitalWrite(PINS[i], LOW);
  }
}

void holdFor(int ms) {
  for (int t = 0; t < ms; t += 20) { sendPulses(true); delay(20 - (MAX_US * N) / 1000); }
}

void setup() {
  Serial.begin(115200);
  for (int i = 0; i < N; i++) {
    pinMode(PINS[i], OUTPUT);
    pulseUs[i] = map(OPEN_ANGLE, 0, 180, MIN_US, MAX_US);  // start open (shutters close only on an object)
  }
  // Boot self-test, no camera involved: each servo open -> closed -> open in turn.
  // If one doesn't move here, it's wiring/power/pin, not the detection.
  holdFor(500);
  for (int i = 0; i < N; i++) {
    Serial.print("Test servo pe pinul D"); Serial.println(PINS[i]);
    pulseUs[i] = map(CLOSED_ANGLE, 0, 180, MIN_US, MAX_US); holdFor(800);
    pulseUs[i] = map(OPEN_ANGLE, 0, 180, MIN_US, MAX_US);   holdFor(800);
  }
  for (int i = 0; i < N; i++) activeUntil[i] = millis() + HOLD_MS;  // settle at OPEN, then quiet
  Bridge.begin();
  Bridge.provide("set_shutter", set_shutter);
}

// ponytail: software pulses, one servo after another (max ~7 ms of the 20 ms frame), only while moving
// (see HOLD_MS). If a flap droops when unpowered, use hardware timer PWM and pulse forever.
void loop() {
  static uint32_t frame = 0;
  if (micros() - frame < 20000) return;
  frame = micros();
  sendPulses(false);
}
