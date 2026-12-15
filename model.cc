#include <Arduino.h>
#include <math.h>
#include <random>

constexpr int IMG_SIDE = 32;
constexpr int NUM_INPUTS = IMG_SIDE * IMG_SIDE;
constexpr int NUM_HIDDEN = 16;
constexpr int NUM_CLASSES = 3;

constexpr float LEARNING_RATE = 0.01f;
constexpr unsigned long SERIAL_TIMEOUT_MS = 5000;

// Weights and biases for two layers
float W1[NUM_HIDDEN * NUM_INPUTS];
float b1[NUM_HIDDEN] = {0.0f};
float W2[NUM_CLASSES * NUM_HIDDEN];
float b2[NUM_CLASSES] = {0.0f};

// Arrays used during each training step
float probs[NUM_CLASSES];
float z1[NUM_HIDDEN];
float grad_z2[NUM_HIDDEN];
float h1[NUM_HIDDEN];
float z2[NUM_CLASSES];
float grad_z2[NUM_CLASSES];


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
        z2[c] = sum
        if (sum > max_logit) {
            max_logit = sum;
        }
    }
    softmax(z2, max_logit);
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

float crossEntropyLoss(int label) {
    return -logf(probs[label])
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

void updateWeights() {
    // Updating output layer weights and bias (W2 and b2)
    for (int c = 0; c < NUM_CLASSES; ++c) {
        float grad_out = grad_z2[c];
        float* w2_row = &W2[c * NUM_HIDDEN];
        for (int h = 0; h < NUM_HIDDEN; ++h) {
            w2_row[h] -= LEARNING_RATE * grad_out * h1[h];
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
            w1_row[i] -= LEARNING_RATE * grad_hidden * input[i];
        }
        b1[h] -= LEARNING_RATE * grad_hidden;
    }    
}

float trainStep(const float* input, int label) {
    forwardPass(input);
    float loss = crossEntropyLoss(label);
    backwardPass(label);
    updateWeights(input, LEARNING_RATE);
    return loss;
}

void setup() {
    Serial.begin(115200);
    while (!Serial) {}
        initAllWeights();
}

void loop() {
    ...
}
