import time
import numpy as np
from PIL import Image
import serial

PORT = "COM5"  # Byt till din Arduino-port (t.ex. COM4)
BAUD = 9600
WIDTH = 176
HEIGHT = 144
FRAME_BYTES = WIDTH * HEIGHT * 2  # 50 688 bytes för QCIF RGB565

with serial.Serial(PORT, BAUD, timeout=5) as ser:
  time.sleep(2)  # Vänta på att seriell anslutning stabiliseras
  ser.write(b"live\r")  # Starta live-strömningen i Arduinon
  time.sleep(15)  # Vänta på Arduinons 5-sekundersfördröjning
  ser.reset_input_buffer()  # Rensa eventuella välkomsttexter innan bilddatan

  raw_data = ser.read(FRAME_BYTES)

if len(raw_data) != FRAME_BYTES:
  print(f"Fick {len(raw_data)} av {FRAME_BYTES} bytes. Kontrollera port/baud.")
else:
  # Gör om råa bytes till 16-bitars RGB565-pixlar
  pixels = np.frombuffer(raw_data, dtype=">u2").reshape((HEIGHT, WIDTH))

  r = ((pixels >> 11) & 0x1F) * 255 // 31
  g = ((pixels >> 5) & 0x3F) * 255 // 63
  b = (pixels & 0x1F) * 255 // 31

  rgb_image = np.dstack((r, g, b)).astype(np.uint8)
  img = Image.fromarray(rgb_image, mode="RGB")

  img.save("bild_fran_arduino.png")  # Sparar filen i samma mapp som skriptet
  img.show()  # Öppnar bilden i datorns standard-bildvisare
  print("Bilden sparades som bild_fran_arduino.png")
