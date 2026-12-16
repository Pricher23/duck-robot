#include <Servo.h>

const int SERVO_PIN = 9;
const unsigned long STEP_MS = 3000;

Servo testServo;

void runStep(int value, const __FlashStringHelper *hint) {
  Serial.print(F("write("));
  Serial.print(value);
  Serial.print(F(")  "));
  Serial.println(hint);
  testServo.write(value);
  delay(STEP_MS);
}

void runTest() {
  Serial.print(F("--- servo type test on pin "));
  Serial.print(SERVO_PIN);
  Serial.println(F(": watch the servo horn ---"));
  runStep(90, F("centre / stop"));
  runStep(60, F("positional: moves 30 deg and HOLDS | continuous: SPINS one way"));
  runStep(90, F("back to centre / stop"));
  runStep(120, F("positional: moves 30 deg the other way and HOLDS | continuous: SPINS the other way"));
  runStep(90, F("centre / stop"));
  Serial.println(F("--- done. Spun continuously? -> continuous. Held still? -> positional. Send any key to repeat ---"));
}

void setup() {
  Serial.begin(115200);
  testServo.attach(SERVO_PIN);
  testServo.write(90);
  delay(1000);
  runTest();
}

void loop() {
  if (Serial.available() > 0) {
    while (Serial.available() > 0) Serial.read();
    runTest();
  }
}
