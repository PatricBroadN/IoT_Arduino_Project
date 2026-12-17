import os
import numpy as np
from sklearn.model_selection import train_test_split
from torchvision import datasets, transforms
import serial
import time
import struct

SERIAL_PORT = "COM5"
BAUD_RATE = 115200
EPOCHS = 6
IMG_SIDE = 32

TRAIN_DATA = b"IMG!"
TEST_DATA = b"TEST"
LIVE_DATA = b"LIVE"
PAYLOAD_FMT = f"<{IMG_SIDE*IMG_SIDE}f"

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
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

    def send_image(self, sample, label, header):

        if self.ser is None or not self.ser.is_open:
            raise RuntimeError("Port not open")

        sample = np.asarray(sample, dtype=np.float32).flatten()

        header = header + struct.pack("<B", int(label))
        body = struct.pack(PAYLOAD_FMT, *sample.tolist())

        #self.ser.write(header + body)
        #self.ser.flush()

        payload = header + body
        chunk_size = 512
        for i in range(0, len(payload), chunk_size):
            self.ser.write(payload[i : i + chunk_size])
            time.sleep(0.002)

        self.ser.flush()
        response = self.ser.readline().decode("utf-8", errors="ignore").strip()
        return response

    def evaluate_accuracy(self, X_data, y_data) -> float:
        if len(X_data) == 0:
            return 0.0
        
        correct = 0
        for x_sample, y_true in zip(X_data, y_data):
            pred = self.send_image(x_sample, int(y_true), header=TEST_DATA)
            try:
                pred = int(pred)
            except ValueError as exc:
                raise RuntimeError(f"ERROR! Response of wrong type '{pred}'") from exc
            
            if pred == int(y_true):
                correct += 1
        return correct / len(X_data)

    def train_epochs(self, X_train, y_train, X_val, y_val, epochs, shuffle: bool = True):
        rng = np.random.default_rng(seed=42)
        n_samples = len(X_train)

        for epoch in range(1, epochs + 1):
            indices = np.arange(n_samples)
            if shuffle:
                rng.shuffle(indices)

            train_correct = 0
            for step, idx in enumerate(indices, start=1):
                ack = self.send_image(X_train[idx], int(y_train[idx]), header=TRAIN_DATA)
                if ack != "ACK":
                    raise RuntimeError(
                        f"Epoch {epoch}, image {step}/{n_samples} (index {idx}): "
                        f"received unexpected response '{ack}' instead of 'ACK'."
                    )

            train_acc = self.evaluate_accuracy(X_train, y_train)
            val_acc = self.evaluate_accuracy(X_val, y_val)
            print(
                f"Epoch {epoch}/{epochs} | train_acc: {train_acc:.4f} | val_acc: {val_acc:.4f}")
    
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
    sender.train_epochs(X_train, y_train, X_val, y_val, epochs=EPOCHS, shuffle=True)
    sender.test_model(X_test, y_test)
    print("Done!")
    sender.start_live_mode()
  finally:
    sender.close()
