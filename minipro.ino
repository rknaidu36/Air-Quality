#include <DHT.h>

#define DHTPIN 4
#define DHTTYPE DHT22

#define MQ135_PIN 34

#define DUST_LED_PIN 25
#define DUST_ANALOG_PIN 35

DHT dht(DHTPIN, DHTTYPE);

void setup() {
  Serial.begin(115200);

  dht.begin();

  pinMode(DUST_LED_PIN, OUTPUT);
  digitalWrite(DUST_LED_PIN, HIGH);

  delay(2000);

  Serial.println("temperature,humidity,mq135,dust");
}

void loop() {

  // DHT22
  float temperature = dht.readTemperature();
  float humidity = dht.readHumidity();

  // MQ-135
  int mq135Value = analogRead(MQ135_PIN);

  // GP2Y1014
  digitalWrite(DUST_LED_PIN, LOW);
  delayMicroseconds(280);

  int dustRaw = analogRead(DUST_ANALOG_PIN);

  delayMicroseconds(40);
  digitalWrite(DUST_LED_PIN, HIGH);
  delayMicroseconds(9680);

  // CSV output
  if (!isnan(temperature) && !isnan(humidity)) {

    Serial.print(temperature, 2);
    Serial.print(",");

    Serial.print(humidity, 2);
    Serial.print(",");

    Serial.print(mq135Value);
    Serial.print(",");

    Serial.println(dustRaw);
  }

  delay(2000);
}