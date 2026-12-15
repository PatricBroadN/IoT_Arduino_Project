import os
import numpy as np
from sklearn.model_selection import train_test_split
from torchvision import datasets, transforms
import serial
import time
import struct

SERIAL_PORT = "COM5"
BAUD_RATE = 115200
EPOCHS = 5

MAGIC_TRAIN = b"IMG!"
MAGIC_EVAL = b"EVL!"
PAYLOAD_FMT = f"<{32*32}f"

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
])

dataset = datasets.ImageFolder(root="pictures", transform=transform)
print(f"Obstacles: {dataset.class_to_idx}")

X = np.array([img.numpy().flatten() for img, _ in dataset], dtype=np.float32)
y = np.array([label for _, label in dataset], dtype=np.int64)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.25, random_state=42, stratify=y_train
)

print(f"dimensions of data: {X.shape}")

class train_model:

    def __init__(self, port, baudrate, timeout):
        self.port = SERIAL_PORT
        self.baudrate = BAUD_RATE
        self.timeout = 5.0
        self.ser: serial.Serial | None = None

    def connect(self):
        self.ser = serial.Serial(self.port, self.baudrate, timeout=self.timeout)
        time.sleep(2)
        self.ser.reset_input_buffer()
        self.ser.reset_output_buffer()

    def close(self) -> None:
        if self.ser and self.ser.is_open:
            self.ser.close()

    def send_image(self, sample, label, magic):

        if self.ser is None or not self.ser.is_open:
            raise RuntimeError("Port not open")

        sample = np.asarray(sample, dtype=np.float32).flatten()

        header = magic + struct.pack("<B", int(label))
        body = struct.pack(PAYLOAD_FMT, *sample.tolist())

        self.ser.write(header + body)
        self.ser.flush()

        response = self.ser.readline().decode("utf-8", errors="ignore").strip()
        return response

    def train_epochs(self, X_data, y_data, epochs, shuffle: bool = True):
        rng = np.random.default_rng(seed=42)
        n_samples = len(X_data)

        for epoch in range(epochs):
            indices = np.arange(n_samples)
            if shuffle:
                rng.shuffle(indices)

        for step, idx in enumerate(indices, start=1):
            ack = self.send_image(X_data[idx], int(y_data[idx]), magic=MAGIC_TRAIN)
            if ack != "ACK":
                raise RuntimeError(
                    f"Epoch {epoch}, image {step}/{n_samples} (index {idx}): "
                    f"received unexpected response '{ack}' instead of 'ACK'."
                )

        print(f"Epoch {epoch}/{epochs} finished ({n_samples} images were sent).")


if __name__ == "__main__":
  sender = train_model(port=SERIAL_PORT, baudrate=BAUD_RATE, timeout=5.0)
  try:
    print(f"Connects to {SERIAL_PORT}...")
    sender.connect()
    print("Starts sending images to the Arduino.")
    sender.train_epochs(X_train, y_train, epochs=EPOCHS, shuffle=True)
    print("Done!")
  finally:
    sender.close()
