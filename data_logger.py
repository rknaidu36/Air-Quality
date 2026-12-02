import serial
import csv
import time
import os

PORT = "COM7"
BAUD_RATE = 115200

CSV_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "air_quality_data.csv"
)

ser = serial.Serial(
    PORT,
    BAUD_RATE,
    timeout=2
)

print("Connected to ESP32 on COM7")
print("Collecting air-quality data...")
print("Saving one reading every 5 seconds.")
print("Press Ctrl+C to stop.")
print()

# Create CSV with header if it does not exist
if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "timestamp",
            "temperature",
            "humidity",
            "mq135",
            "dust"
        ])

last_saved_time = 0

try:

    while True:

        line = ser.readline().decode(
            "utf-8",
            errors="ignore"
        ).strip()

        if not line:
            continue

        # Ignore ESP32 CSV header
        if line.lower() == "temperature,humidity,mq135,dust":
            continue

        # ESP32 sends:
        # temperature,humidity,mq135,dust

        parts = line.split(",")

        if len(parts) != 4:
            continue

        try:
            temperature = float(parts[0])
            humidity = float(parts[1])
            mq135 = int(float(parts[2]))
            dust = int(float(parts[3]))

        except ValueError:
            continue

        current_time = time.time()

        # Save only once every 5 seconds
        if current_time - last_saved_time >= 5:

            timestamp = time.strftime(
                "%Y-%m-%d %H:%M:%S"
            )

            with open(
                CSV_FILE,
                "a",
                newline=""
            ) as file:

                writer = csv.writer(file)

                writer.writerow([
                    timestamp,
                    temperature,
                    humidity,
                    mq135,
                    dust
                ])

            print(
                timestamp,
                temperature,
                humidity,
                mq135,
                dust
            )

            last_saved_time = current_time

except KeyboardInterrupt:

    print("\nData collection stopped.")

finally:

    ser.close()
