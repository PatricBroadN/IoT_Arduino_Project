import os
import numpy as np
from sklearn.model_selection import train_test_split
from torchvision import datasets, transforms
import serial
import time
import struct

SERIAL_PORT = "COM5"
BAUD_RATE = 115200
EPOCHS = 3
IMG_SIDE = 16
NBR_CHANNELS = 3

TRAIN_DATA = b"IMG!"
TEST_DATA = b"TEST"
LIVE_DATA = b"LIVE"
PAYLOAD_FMT = f"<{NBR_CHANNELS*IMG_SIDE*IMG_SIDE}f"


transform = transforms.Compose([
    transforms.Resize((IMG_SIDE, IMG_SIDE)),
    transforms.ToTensor(),
])

dataset = datasets.ImageFolder(root="pictures", transform=transform)
print(f"Obstacles: {dataset.class_to_idx}")

X = np.array([img.numpy().flatten() for img, _ in dataset], dtype=np.float32)
y = np.array([label for _, label in dataset], dtype=np.int64)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
#If we want to use validation data split:
#X_train, X_val, y_train, y_val = train_test_split(
#    X_train, y_train, test_size=0.25, random_state=42, stratify=y_train
#)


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

    def send_image(self, sample, label, header):

        if self.ser is None or not self.ser.is_open:
            raise RuntimeError("Port not open")

        sample = np.asarray(sample, dtype=np.float32).flatten()

        header = header + struct.pack("<B", int(label))
        body = struct.pack(PAYLOAD_FMT, *sample.tolist())

        #self.ser.write(header + body)
        #self.ser.flush()

        payload = header + body
        chunk_size = 256
        for i in range(0, len(payload), chunk_size):
          self.ser.write(payload[i : i + chunk_size])
          
          time.sleep(0.002)

        self.ser.flush()
        response = self.ser.readline().decode("utf-8", errors="ignore").strip()
        return response

    def train_epochs(self, X_data, y_data, epochs, shuffle: bool = True):
        rng = np.random.default_rng(seed=42)
        n_samples = len(X_data)

        for epoch in range(epochs):
            print(f"Begun training for epoch nbr {epoch + 1}...")
            indices = np.arange(n_samples)
            if shuffle:
                rng.shuffle(indices)

            for step, idx in enumerate(indices, start=1):
                #ack = self.send_image(X_data[idx], int(y_data[idx]), header=TRAIN_DATA)
                #data augmentation
                sample = X_data[idx].reshape(NBR_CHANNELS,IMG_SIDE, IMG_SIDE)
                if rng.random() < 0.5:
                    sample = sample[:, ::-1]  # random horizontal flip
                sample = np.clip(sample * rng.uniform(0.8, 1.2), 0.0, 1.0)  # random brightness
                ack = self.send_image(sample, int(y_data[idx]), header=TRAIN_DATA)
                
                if ack != "ACK":
                    raise RuntimeError(
                        f"Epoch {epoch}, image {step}/{n_samples} (index {idx}): "
                        f"received unexpected response '{ack}' instead of 'ACK'."
                    )

            print(f"Epoch {epoch+1}/{epochs} finished ({n_samples} images were sent).")

    def test_model(self, X_data, y_data):
        predictions = []
        correctPerClass = [0,0,0,0]
        totalPerClass = [0,0,0,0]
        correct = 0
        for idx in range(len(X_data)):
            predicted_class = self.send_image(X_data[idx], int(y_data[idx]), header=TEST_DATA)
            predicted_int = int(predicted_class)
            predictions.append(predicted_int)
            totalPerClass[y_data[idx]] += 1

            if predicted_int == int(y_data[idx]):
                correct += 1
                correctPerClass[predicted_int] += 1

        accuracy = correct / len(X_data) if len(X_data) > 0 else 0
        print(f"Test accuracy: {accuracy} \n")
        print(f"Obstacles: {dataset.class_to_idx}")
        print("Accurucy for test data per class: ")
        print(f"class (0) apple: {correctPerClass[0]}/{totalPerClass[0]}, ie {(correctPerClass[0]/totalPerClass[0])*100} % ")
        print(f"class (1) box: {correctPerClass[1]}/{totalPerClass[1]}, ie {(correctPerClass[1]/totalPerClass[1])*100} % ")
        print(f"class (2) can: {correctPerClass[2]}/{totalPerClass[2]}, ie {(correctPerClass[2]/totalPerClass[2])*100} % ")
        print(f"class (3) nothing: {correctPerClass[3]}/{totalPerClass[3]}, ie {(correctPerClass[3]/totalPerClass[3])*100} % ")

        #confusion matrix:
        cm = np.zeros((4, 4), dtype=int)
        for actual, pred in zip(y_data, predictions):
         cm[int(actual), int(pred)] += 1

        print("Rows = actual, Cols = predicted (0=apple, 1=box, 2=can, 3=nothing)")
        print(cm)


    def start_live_mode(self):
        self.ser.write(LIVE_DATA)
        self.ser.flush()
        ack = self.ser.readline().decode("utf-8", errors="ignore").strip()
        if ack != "ACK":
            raise RuntimeError(
             f"Live mode error: expected 'ACK', got '{ack}'"
        )
        print("Live inference started!")
        try:
            while True:
                line = self.ser.readline().decode("utf-8", errors="ignore").strip()
                if line:
                 print(line)
        except KeyboardInterrupt:
            print("\nStopping live inference.")


if __name__ == "__main__":
  sender = train_model(port=SERIAL_PORT, baudrate=BAUD_RATE, timeout=5.0)
  try:
    print(f"Connects to {SERIAL_PORT}...")
    sender.connect()
    print("Starts sending images to the Arduino.")
    sender.train_epochs(X_train, y_train, epochs=EPOCHS, shuffle=True)
    sender.test_model(X_test, y_test)
    print("Done!")
    sender.start_live_mode()
  finally:
    sender.close()
