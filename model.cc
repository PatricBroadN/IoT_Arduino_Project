#include <Arduino.h>
#undef abs
#include <math.h>
#include <TinyMLShield.h>
#include <random>

constexpr const char* LIVE_DATA = "LIVE";
constexpr const char* TEST_DATA = "TEST";
constexpr const char* TRAIN_DATA = "IMG!";
constexpr int TRAIN_TEST_MODE = 0;
constexpr int LIVE_MODE = 1;
int currentMode = TRAIN_TEST_MODE;


constexpr int IMG_SIDE = 32;
constexpr int NUM_INPUTS = IMG_SIDE * IMG_SIDE;
constexpr int NUM_HIDDEN = 16;
constexpr int NUM_CLASSES = 4;

constexpr int CAM_WIDTH = 176;
constexpr int CAM_HEIGHT = 144;
constexpr int CAM_BYTES_PER_PIXEL = 2;
uint8_t frame_buf[CAM_WIDTH * CAM_HEIGHT * CAM_BYTES_PER_PIXEL];

//This decises confidence level needed for program to output its guess
constexpr const float CONF_LEVEL_PREDICT = 0.4f;
constexpr const char* CLASS_NAMES[NUM_CLASSES] = {"apple", "box", "can", "nothing"};

constexpr float LEARNING_RATE = 0.01f;
constexpr float WEIGHT_DECAY = 1e-4f;
constexpr unsigned long SERIAL_TIMEOUT_MS = 5000;

// Weights and biases for two layers
float W1[NUM_HIDDEN * NUM_INPUTS];
float b1[NUM_HIDDEN] = {0.0f};
float W2[NUM_CLASSES * NUM_HIDDEN];
float b2[NUM_CLASSES] = {0.0f};

// Arrays used during each training step
float probs[NUM_CLASSES];
float z1[NUM_HIDDEN];
float grad_z1[NUM_HIDDEN];
float h1[NUM_HIDDEN];
float z2[NUM_CLASSES];
float grad_z2[NUM_CLASSES];

// Input image data
float x_in[NUM_INPUTS];


void initWeights(float* w, size_t size, float scale, std::mt19937& gen) {
    std::normal_distribution<float> dist(0.0f, scale);

    for (size_t i = 0; i < size; ++i){
        w[i] = dist(gen);
    }
}

void initAllWeights() {
    std::mt19937 gen(133742u);

    float scale1 = std::sqrt(2.0f / static_cast<float>(NUM_INPUTS));
    float scale2 = std::sqrt(2.0f / static_cast<float>(NUM_HIDDEN));

    initWeights(W1, NUM_HIDDEN * NUM_INPUTS, scale1, gen);
    initWeights(W2, NUM_CLASSES * NUM_HIDDEN, scale2, gen);
}

void softmax(const float* logits, float max_logit) {
    float sum = 0.0f;
    for (int i = 0; i < NUM_CLASSES; ++i) {
        probs[i] = expf(logits[i] - max_logit);
        sum += probs[i];
    }

    for (int i = 0; i < NUM_CLASSES; ++i) {
        probs[i] /= sum;
    }
}

void forwardPass(const float* input) {
    // First layer: Input -> hidden
    // Dimensions: NUM_INPUTS -> NUM_HIDDEN
    for (int h = 0; h < NUM_HIDDEN; ++h) {
        float sum = b1[h];
        const float* w1_row = &W1[h*NUM_INPUTS];
        for (int i = 0; i < NUM_INPUTS; ++i) {
            sum += w1_row[i] * input[i];
        }
        z1[h] = sum;
        h1[h] = (sum > 0.0f) ? sum : 0.0f;
    }

    // Second (hidden) layer: hidden -> logits -> softmax
    // Dimensions: NUM_HIDDEN -> NUM_CLASSES
    float max_logit = -1e30f;
    for (int c = 0; c < NUM_CLASSES; ++c) {
        float sum = b2[c];
        const float* w2_row = &W2[c*NUM_HIDDEN];
        for (int h = 0; h < NUM_HIDDEN; ++h) {
            sum += w2_row[h] * h1[h]; 
        }
        z2[c] = sum;
        if (sum > max_logit) {
            max_logit = sum;
        }
    }
    softmax(z2, max_logit);
}

float crossEntropyLoss(int label) {
    return -logf(probs[label]);
}

void backwardPass(int label) {
    // Gradients calculated from the output logits (probs array)
    for (int c = 0; c < NUM_CLASSES; ++c) {
        float target = (c == label) ? 1.0f : 0.0f;
        grad_z2[c] = probs[c] - target;
    }

    // Gradients calculated from the hidden layer (h1 array)
    for (int h = 0; h < NUM_HIDDEN; ++h) {
        float grad_h = 0.0f;
        for (int c = 0; c < NUM_CLASSES; ++c) {
            grad_h += W2[c * NUM_HIDDEN + h] * grad_z2[c];
        }
        grad_z1[h] = (z1[h] > 0.0f) ? grad_h : 0.0f;
    }
}

void updateWeights(const float* input) {
    // Updating output layer weights and bias (W2 and b2)
    for (int c = 0; c < NUM_CLASSES; ++c) {
        float grad_out = grad_z2[c];
        float* w2_row = &W2[c * NUM_HIDDEN];
        for (int h = 0; h < NUM_HIDDEN; ++h) {
            float w = w2_row[h];
            float grad_w = grad_out * h1[h] + WEIGHT_DECAY * w;
            w2_row[h] -= LEARNING_RATE * grad_w;
        }
        b2[c] -= LEARNING_RATE * grad_out;
    }

    // Updating hidden layer weights and bias (W1 and b1)
    for (int h = 0; h < NUM_HIDDEN; ++h) {
        float grad_hidden = grad_z1[h];
        if (grad_hidden == 0.0f) {
            continue;
        }
        float* w1_row = &W1[h * NUM_INPUTS];
        for (int i = 0; i < NUM_INPUTS; ++i) {
            float w = w1_row[i];
            float grad_w = grad_hidden * input[i] + WEIGHT_DECAY * w;
            w1_row[i] -= LEARNING_RATE * grad_w;
        }
        b1[h] -= LEARNING_RATE * grad_hidden;
    }    
}

float trainStep(const float* input, int label) {
    forwardPass(input);
    float loss = crossEntropyLoss(label);
    backwardPass(label);
    updateWeights(input);
    return loss;
}

int predict(const float* input){
    forwardPass(input);

    float max_logit = probs[0];
    int best_idx = 0;
    for (int i = 0; i < NUM_CLASSES; ++i) {
        if (probs[i] > max_logit){
            max_logit = probs[i];
            best_idx = i;
        }
    }
    return best_idx;
}
 
void runLiveInference() {
    Camera.readFrame(frame_buf);
    //downsamples to img_side*img_side and converts to greyscale
    for (int y = 0; y < IMG_SIDE; ++y) {
        int y0 = (y * CAM_HEIGHT) / IMG_SIDE;
        int y1 = ((y + 1) * CAM_HEIGHT) / IMG_SIDE;

        for (int x = 0; x < IMG_SIDE; ++x) {
            int x0 = (x * CAM_WIDTH) / IMG_SIDE;
            int x1 = ((x + 1) * CAM_WIDTH) / IMG_SIDE;

            float sum = 0.0f;
            int count = 0;
            for (int sy = y0; sy < y1; ++sy) {
                for (int sx = x0; sx < x1; ++sx) {
                    int idx = (sy * CAM_WIDTH + sx) * CAM_BYTES_PER_PIXEL;
                    uint16_t p = (static_cast<uint16_t>(frame_buf[idx]) << 8) | frame_buf[idx + 1];
                    float r = static_cast<float>((p >> 11) & 0x1F) / 31.0f;
                    float g = static_cast<float>((p >> 5) & 0x3F) / 63.0f;
                    float b = static_cast<float>(p & 0x1F) / 31.0f;
                    //standard value shift when converting to greyscale
                    sum += 0.2989f * r + 0.5870f * g + 0.1140f * b;
                    count++;
                }
            }

            x_in[y * IMG_SIDE + x] = sum / static_cast<float>(count);
        }
    }
    int pred = predict(x_in);
    float confidence = probs[pred];

    if(confidence > CONF_LEVEL_PREDICT){
        Serial.print("Detected: ");
        Serial.print(CLASS_NAMES[pred]);
        Serial.print("( ");
        Serial.print(confidence * 100.0f, 1);
        Serial.println("% )");
    } 

    delay(1000);

}

bool readImageData(uint8_t& label) {
    if (Serial.readBytes(&label, 1) != 1) {
        Serial.println("ERROR_TIMEOUT_LABEL");
        return false;
    }

    if (label >= NUM_CLASSES) {
        Serial.println("ERR_INAVLID_LABEL");
        return false;
    }

    const size_t expected_bytes = NUM_INPUTS * sizeof(float);
    size_t bytes_read = Serial.readBytes(reinterpret_cast<char*>(x_in), expected_bytes);
    if (bytes_read != expected_bytes) {
        Serial.println("ERR_TIMEOUT_PAYLOAD");
        return false;
    }
    return true;
}

void handleSerialMode() {
    static char input[4] = {0, 0, 0, 0};

    while (Serial.available() > 0) {
        input[0] = input[1];
        input[1] = input[2];
        input[2] = input[3];
        input[3] = static_cast<char>(Serial.read());

        if(memcmp(input, TRAIN_DATA, 4) == 0){
            memset(input, 0, sizeof(input));
            uint8_t label = 0;
            if (readImageData(label)) {
                trainStep(x_in, label);
                Serial.println("ACK");
            }
        }

        if(memcmp(input, TEST_DATA, 4) == 0){
            memset(input, 0, sizeof(input));
            uint8_t label = 0;
            if (readImageData(label)) {
                int predicted = predict(x_in);
                Serial.println(predicted);
            }
        }

        if(memcmp(input, LIVE_DATA, 4) == 0){
            currentMode = LIVE_MODE;
            Serial.println("ACK");
        }
    }
}

void setup() {
    Serial.begin(115200);
    Serial.setTimeout(SERIAL_TIMEOUT_MS);
    while (!Serial) {}
    
    initAllWeights();

    if(!Camera.begin(QCIF, RGB565, 1, OV7675)){
        Serial.println("ERR_CAMERA_NOT_INIT");
        while(1){}
    }
    
}

void loop() {

    if (currentMode == TRAIN_TEST_MODE) {
        handleSerialMode();
    } else { 
        runLiveInference();
    }
}
