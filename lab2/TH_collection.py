import adafruit_dht
import uuid
import time
from datetime import datetime
from board import D4    
import redis
import time
import os

from dotenv import load_dotenv

load_dotenv()

REDIS_HOST = os.getenv("REDIS_HOST")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
REDIS_USERNAME = os.getenv("REDIS_USERNAME")
REDIS_PASSWORD = os.getenv("REDIS_PASSWORD")

redis_client = redis.Redis(
    host=REDIS_HOST,
    port=REDIS_PORT,
    username=REDIS_USERNAME,
    password=REDIS_PASSWORD,
)

is_connected = redis_client.ping()
print("Redis Connected:", is_connected)

mac = uuid.getnode()
mac_address = ':'.join(f'{(mac >> i) & 0xff:02x}' for i in range(40, -1, -8))

dht_device = adafruit_dht.DHT11(D4)

timestamp = time.time()
formatted_datetime = datetime.fromtimestamp(timestamp).strftime('%Y-%m-%d %H:%M:%S.%f')

while True:
    try:
        timestamp_ms = int(time.time() * 1000)

        temperature = dht_device.temperature
        humidity = dht_device.humidity

        print(timestamp_ms)
        print("Temperature:", temperature)
        print("Humidity", humidity)

        redis_client.ts().add(
            f"{mac_address}:temperature", timestamp_ms, temperature
        )
        redis_client.ts().add(
            f"{mac_address}:humidity", timestamp_ms, humidity
        )
    except Exception as e:
        print(e)
        dht_device.exit()
        dht_device = adafruit_dht.DHT11(D4)

    time.sleep(2)

