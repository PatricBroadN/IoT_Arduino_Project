import os
import time
import numpy as np
from PIL import Image
import serial

PORT = "COM5"
BAUD = 115200   #Går väldigt mycket snabbare med den här baud, kameran klarar det ish
WIDTH = 176
HEIGHT = 144
FRAME_BYTES = WIDTH * HEIGHT * 2

OBJEKT_NAMN = "apple_general"  # Byt till "objekt2" och "objekt3" för nästa objekt
ANTAL_BILDER = 20

os.makedirs(OBJEKT_NAMN, exist_ok=True)

with serial.Serial(PORT, BAUD, timeout=15) as ser:
  time.sleep(2)
  ser.reset_input_buffer()  
  ser.write(b"live\r")

  while True:
    line = ser.readline().decode("utf-8", errors="ignore").strip()
    if "streaming in 5 seconds" in line:
      print("Startar! Vrid långsamt på objektet medan bilderna tas...")
      break

  for i in range(1, ANTAL_BILDER + 1):
    # Läser exakt 50 688 bytes per bild i en obruten ström
    raw_data = ser.read(FRAME_BYTES)

    if len(raw_data) == FRAME_BYTES:
      pixels = np.frombuffer(raw_data, dtype=">u2").reshape((HEIGHT, WIDTH))
      r = ((pixels >> 11) & 0x1F) * 255 // 31
      g = ((pixels >> 5) & 0x3F) * 255 // 63
      b = (pixels & 0x1F) * 255 // 31

      img = Image.fromarray(np.dstack((r, g, b)).astype(np.uint8), mode="RGB")
      filnamn = f"{OBJEKT_NAMN}/{OBJEKT_NAMN}_{i:02d}.png"
      img.save(filnamn)
      print(f"Sparade {filnamn} ({i}/{ANTAL_BILDER})")

    

print("Klart! Alla 50 bilder är sparade utan skarvar.")