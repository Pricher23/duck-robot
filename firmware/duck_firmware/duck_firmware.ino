#include <Servo.h>

const long SERIAL_BAUD            = 115200;
const unsigned long WATCHDOG_MS   = 500;
const int PWM1_PIN = 5;
const int PWM2_PIN = 6;
const int SHCP_PIN = 2;
const int EN_PIN   = 7;
const int DATA_PIN = 8;
const int STCP_PIN = 4;
const int MAX_SPEED  = 180;
const int MIN_SPEED  = 90;
const int TEST_SPEED = 120;
const int NECK_PIN    = 9;
const int NECK_CENTER = 90;
const int NECK_MIN    = 30;
const int NECK_MAX    = 150;
const int NECKV_MIN   = 60;
const int NECKV_MAX   = 120;
const bool ULTRASONIC_ENABLED_AT_BOOT = false;
const int TRIG_PIN = 12;
const int ECHO_PIN = 13;
const int SAFETY_STOP_CM_DEFAULT = 20;
const unsigned long ULTRASONIC_PERIOD_MS = 60;
const unsigned long ECHO_TIMEOUT_US = 25000;

const byte DIR_FORWARD      = 92;
const byte DIR_BACKWARD     = 163;
const byte DIR_STRAFE_LEFT  = 149;
const byte DIR_STRAFE_RIGHT = 106;
const byte DIR_FWD_LEFT     = 20;
const byte DIR_BACK_LEFT    = 129;
const byte DIR_FWD_RIGHT    = 72;
const byte DIR_BACK_RIGHT   = 34;
const byte DIR_STOP         = 0;
const byte DIR_ROT_CCW      = 172;
const byte DIR_ROT_CW       = 83;

Servo neckServo;
unsigned long lastValidCommandMs = 0;
bool motorsRunning = false;
bool neckIsContinuous = false;
byte currentDirection = DIR_STOP;
bool ultrasonicEnabled = ULTRASONIC_ENABLED_AT_BOOT;
int safetyStopCm = SAFETY_STOP_CM_DEFAULT;
float lastDistanceCm = -1;
unsigned long lastUltrasonicMs = 0;
char lineBuffer[48];
byte lineLength = 0;

void setup() {
  pinMode(SHCP_PIN, OUTPUT);
  pinMode(EN_PIN, OUTPUT);
  pinMode(DATA_PIN, OUTPUT);
  pinMode(STCP_PIN, OUTPUT);
  pinMode(PWM1_PIN, OUTPUT);
  pinMode(PWM2_PIN, OUTPUT);
  pinMode(TRIG_PIN, OUTPUT);
  pinMode(ECHO_PIN, INPUT);

  setMotors(DIR_STOP, 0, 0);
  neckServo.attach(NECK_PIN);
  neckServo.write(NECK_CENTER);

  Serial.begin(SERIAL_BAUD);
  Serial.println(F("DUCK READY"));
}

void loop() {
  readSerialLine();
  checkWatchdog();
  checkUltrasonic();
}

void setMotors(byte direction, int pwm1, int pwm2) {
  digitalWrite(EN_PIN, LOW);
  analogWrite(PWM1_PIN, pwm1);
  analogWrite(PWM2_PIN, pwm2);
  digitalWrite(STCP_PIN, LOW);
  shiftOut(DATA_PIN, SHCP_PIN, MSBFIRST, direction);
  digitalWrite(STCP_PIN, HIGH);
  currentDirection = direction;
  motorsRunning = (direction != DIR_STOP) && (pwm1 > 0 || pwm2 > 0);
}

void stopMotors() {
  setMotors(DIR_STOP, 0, 0);
}

int limitSpeed(int speed) {
  if (speed <= 0) return 0;
  if (speed < MIN_SPEED) speed = MIN_SPEED;
  if (speed > MAX_SPEED) speed = MAX_SPEED;
  return speed;
}

bool directionFromName(const char *name, byte &direction) {
  if      (strcmp(name, "FWD") == 0)      direction = DIR_FORWARD;
  else if (strcmp(name, "BACK") == 0)     direction = DIR_BACKWARD;
  else if (strcmp(name, "STRAFE_L") == 0) direction = DIR_STRAFE_LEFT;
  else if (strcmp(name, "STRAFE_R") == 0) direction = DIR_STRAFE_RIGHT;
  else if (strcmp(name, "ROT_CW") == 0)   direction = DIR_ROT_CW;
  else if (strcmp(name, "ROT_CCW") == 0)  direction = DIR_ROT_CCW;
  else if (strcmp(name, "FWD_L") == 0)    direction = DIR_FWD_LEFT;
  else if (strcmp(name, "FWD_R") == 0)    direction = DIR_FWD_RIGHT;
  else if (strcmp(name, "BACK_L") == 0)   direction = DIR_BACK_LEFT;
  else if (strcmp(name, "BACK_R") == 0)   direction = DIR_BACK_RIGHT;
  else if (strcmp(name, "STOP") == 0)     direction = DIR_STOP;
  else return false;
  return true;
}

bool isForwardDirection(byte direction) {
  return direction == DIR_FORWARD || direction == DIR_FWD_LEFT || direction == DIR_FWD_RIGHT;
}

void readSerialLine() {
  while (Serial.available() > 0) {
    char c = Serial.read();
    if (c == '\r') continue;
    if (c == '\n') {
      lineBuffer[lineLength] = '\0';
      if (lineLength > 0) handleCommand(lineBuffer);
      lineLength = 0;
    } else if (lineLength < sizeof(lineBuffer) - 1) {
      lineBuffer[lineLength++] = toupper(c);
    } else {
      lineLength = 0;
      Serial.println(F("ERR line_too_long"));
    }
  }
}

void handleCommand(char *line) {
  char *command = strtok(line, " ");
  char *arg1 = strtok(NULL, " ");
  char *arg2 = strtok(NULL, " ");
  char *arg3 = strtok(NULL, " ");
  if (command == NULL) return;

  if (strcmp(command, "PING") == 0) {
    Serial.println(F("PONG"));
  } else if (strcmp(command, "MOVE") == 0) {
    handleMove(arg1, arg2);
  } else if (strcmp(command, "DRIVE") == 0) {
    handleDrive(arg1, arg2, arg3);
  } else if (strcmp(command, "STOP") == 0) {
    stopMotors();
    Serial.println(F("OK"));
  } else if (strcmp(command, "NECK") == 0) {
    handleNeck(arg1);
  } else if (strcmp(command, "NECKV") == 0) {
    handleNeckSpeed(arg1);
  } else if (strcmp(command, "DIST") == 0) {
    handleDistance();
  } else if (strcmp(command, "ULTRA") == 0) {
    handleUltrasonicSetting(arg1, arg2);
  } else if (strcmp(command, "TEST") == 0) {
    runDirectionTest();
  } else if (strcmp(command, "SIDES") == 0) {
    runSidesTest();
  } else if (strcmp(command, "INFO") == 0) {
    printInfo();
  } else {
    Serial.println(F("ERR unknown_command"));
    return;
  }
  lastValidCommandMs = millis();
}

void handleMove(char *name, char *speedText) {
  byte direction;
  if (name == NULL || speedText == NULL || !directionFromName(name, direction)) {
    Serial.println(F("ERR usage: MOVE <dir> <speed>"));
    return;
  }
  int speed = limitSpeed(atoi(speedText));
  if (direction == DIR_STOP || speed == 0) {
    stopMotors();
    Serial.println(F("OK"));
    return;
  }
  if (blockedByObstacle(direction)) {
    stopMotors();
    Serial.println(F("OK BLOCKED"));
    return;
  }
  setMotors(direction, speed, speed);
  Serial.println(F("OK"));
}

void handleDrive(char *pwm1Text, char *pwm2Text, char *name) {
  byte direction;
  if (pwm1Text == NULL || pwm2Text == NULL || name == NULL || !directionFromName(name, direction)) {
    Serial.println(F("ERR usage: DRIVE <pwm1> <pwm2> <dir>"));
    return;
  }
  int pwm1 = constrain(atoi(pwm1Text), 0, MAX_SPEED);
  int pwm2 = constrain(atoi(pwm2Text), 0, MAX_SPEED);
  if (blockedByObstacle(direction)) {
    stopMotors();
    Serial.println(F("OK BLOCKED"));
    return;
  }
  setMotors(direction, pwm1, pwm2);
  Serial.println(F("OK"));
}

void handleNeck(char *angleText) {
  if (angleText == NULL) { Serial.println(F("ERR usage: NECK <angle>")); return; }
  neckIsContinuous = false;
  neckServo.write(constrain(atoi(angleText), NECK_MIN, NECK_MAX));
  Serial.println(F("OK"));
}

void handleNeckSpeed(char *speedText) {
  if (speedText == NULL) { Serial.println(F("ERR usage: NECKV <speed>")); return; }
  neckIsContinuous = true;
  neckServo.write(constrain(atoi(speedText), NECKV_MIN, NECKV_MAX));
  Serial.println(F("OK"));
}

void handleDistance() {
  if (!ultrasonicEnabled) { Serial.println(F("ERR no_sensor")); return; }
  Serial.print(F("DIST "));
  Serial.println(lastDistanceCm, 0);
}

void handleUltrasonicSetting(char *onText, char *cmText) {
  if (onText == NULL) { Serial.println(F("ERR usage: ULTRA <0|1> <cm>")); return; }
  ultrasonicEnabled = atoi(onText) == 1;
  if (cmText != NULL) safetyStopCm = atoi(cmText);
  Serial.println(F("OK"));
}

void checkWatchdog() {
  if (millis() - lastValidCommandMs > WATCHDOG_MS) {
    if (motorsRunning) stopMotors();
    if (neckIsContinuous) neckServo.write(NECK_CENTER);
  }
}

bool blockedByObstacle(byte direction) {
  return ultrasonicEnabled && isForwardDirection(direction) && lastDistanceCm > 0 && lastDistanceCm < safetyStopCm;
}

void checkUltrasonic() {
  if (!ultrasonicEnabled || millis() - lastUltrasonicMs < ULTRASONIC_PERIOD_MS) return;
  lastUltrasonicMs = millis();
  digitalWrite(TRIG_PIN, LOW);
  delayMicroseconds(2);
  digitalWrite(TRIG_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG_PIN, LOW);
  unsigned long echoUs = pulseIn(ECHO_PIN, HIGH, ECHO_TIMEOUT_US);
  lastDistanceCm = (echoUs == 0) ? -1 : echoUs / 58.0;
  if (motorsRunning && blockedByObstacle(currentDirection)) {
    stopMotors();
  }
}

void runStep(const __FlashStringHelper *name, byte direction, int pwm1, int pwm2, unsigned long ms) {
  Serial.print(F("TEST "));
  Serial.println(name);
  setMotors(direction, pwm1, pwm2);
  delay(ms);
  stopMotors();
  delay(300);
}

void runDirectionTest() {
  runStep(F("FWD"), DIR_FORWARD, TEST_SPEED, TEST_SPEED, 1000);
  runStep(F("BACK"), DIR_BACKWARD, TEST_SPEED, TEST_SPEED, 1000);
  runStep(F("STRAFE_L"), DIR_STRAFE_LEFT, TEST_SPEED, TEST_SPEED, 1000);
  runStep(F("STRAFE_R"), DIR_STRAFE_RIGHT, TEST_SPEED, TEST_SPEED, 1000);
  runStep(F("FWD_L"), DIR_FWD_LEFT, TEST_SPEED, TEST_SPEED, 1000);
  runStep(F("FWD_R"), DIR_FWD_RIGHT, TEST_SPEED, TEST_SPEED, 1000);
  runStep(F("BACK_L"), DIR_BACK_LEFT, TEST_SPEED, TEST_SPEED, 1000);
  runStep(F("BACK_R"), DIR_BACK_RIGHT, TEST_SPEED, TEST_SPEED, 1000);
  runStep(F("ROT_CW"), DIR_ROT_CW, TEST_SPEED, TEST_SPEED, 1000);
  runStep(F("ROT_CCW"), DIR_ROT_CCW, TEST_SPEED, TEST_SPEED, 1000);
  Serial.println(F("OK TEST done"));
}

void runSidesTest() {
  runStep(F("PWM1 only (pin 5) FWD - which wheels turn?"), DIR_FORWARD, TEST_SPEED, 0, 2000);
  runStep(F("PWM2 only (pin 6) FWD - which wheels turn?"), DIR_FORWARD, 0, TEST_SPEED, 2000);
  Serial.println(F("OK SIDES done"));
}

void printInfo() {
  Serial.print(F("INFO duck_firmware v1 baud=")); Serial.print(SERIAL_BAUD);
  Serial.print(F(" watchdog_ms=")); Serial.print(WATCHDOG_MS);
  Serial.print(F(" speed=")); Serial.print(MIN_SPEED); Serial.print(F("..")); Serial.print(MAX_SPEED);
  Serial.print(F(" neck_pin=")); Serial.print(NECK_PIN);
  Serial.print(F(" ultrasonic=")); Serial.print(ultrasonicEnabled ? 1 : 0);
  Serial.print(F(" stop_cm=")); Serial.println(safetyStopCm);
}
