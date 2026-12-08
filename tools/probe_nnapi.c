#include <android/NeuralNetworks.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

static int run_dense(const ANeuralNetworksDevice *device) {
    ANeuralNetworksModel *model = NULL;
    ANeuralNetworksCompilation *compilation = NULL;
    ANeuralNetworksExecution *execution = NULL;
    const uint32_t vector[] = {2}, matrix[] = {2, 2}, batch[] = {1, 2};
    const ANeuralNetworksOperandType types[] = {
        {ANEURALNETWORKS_TENSOR_FLOAT32, 2, batch, 0, 0},
        {ANEURALNETWORKS_TENSOR_FLOAT32, 2, matrix, 0, 0},
        {ANEURALNETWORKS_TENSOR_FLOAT32, 1, vector, 0, 0},
        {ANEURALNETWORKS_INT32, 0, NULL, 0, 0},
        {ANEURALNETWORKS_TENSOR_FLOAT32, 2, batch, 0, 0},
    };
    const float weights[] = {1, 2, 3, 4}, bias[] = {0, 0}, input[] = {2, 3};
    const int32_t activation = ANEURALNETWORKS_FUSED_NONE;
    const uint32_t operands[] = {0, 1, 2, 3}, model_input[] = {0}, output[] = {4};
    float result[2] = {0};
    bool supported = false;
    int status;
#define TRY(call) do { status = (call); if (status) { printf(" %s=%d", #call, status); goto cleanup; } } while (0)
    TRY(ANeuralNetworksModel_create(&model));
    for (unsigned i = 0; i < sizeof(types) / sizeof(types[0]); ++i)
        TRY(ANeuralNetworksModel_addOperand(model, &types[i]));
    TRY(ANeuralNetworksModel_setOperandValue(model, 1, weights, sizeof(weights)));
    TRY(ANeuralNetworksModel_setOperandValue(model, 2, bias, sizeof(bias)));
    TRY(ANeuralNetworksModel_setOperandValue(model, 3, &activation, sizeof(activation)));
    TRY(ANeuralNetworksModel_addOperation(model, ANEURALNETWORKS_FULLY_CONNECTED, 4, operands, 1, output));
    TRY(ANeuralNetworksModel_identifyInputsAndOutputs(model, 1, model_input, 1, output));
    TRY(ANeuralNetworksModel_finish(model));
    TRY(ANeuralNetworksModel_getSupportedOperationsForDevices(model, &device, 1, &supported));
    if (!supported) {
        printf(" dense_fp32=unsupported");
        goto cleanup;
    }
    TRY(ANeuralNetworksCompilation_createForDevices(model, &device, 1, &compilation));
    TRY(ANeuralNetworksCompilation_finish(compilation));
    TRY(ANeuralNetworksExecution_create(compilation, &execution));
    TRY(ANeuralNetworksExecution_setInput(execution, 0, NULL, input, sizeof(input)));
    TRY(ANeuralNetworksExecution_setOutput(execution, 0, NULL, result, sizeof(result)));
    TRY(ANeuralNetworksExecution_compute(execution));
    printf(" dense_fp32=%s (%.3f %.3f)", result[0] == 8 && result[1] == 18 ? "ok" : "incorrect",
           result[0], result[1]);
cleanup:
    if (execution) ANeuralNetworksExecution_free(execution);
    if (compilation) ANeuralNetworksCompilation_free(compilation);
    if (model) ANeuralNetworksModel_free(model);
    return status;
#undef TRY
}

int main(void) {
    uint32_t count = 0;
    int status = ANeuralNetworks_getDeviceCount(&count);
    if (status) {
        fprintf(stderr, "ANeuralNetworks_getDeviceCount: %d\n", status);
        return 1;
    }
    printf("NNAPI devices: %u\n", count);
    for (uint32_t i = 0; i < count; ++i) {
        ANeuralNetworksDevice *device = NULL;
        const char *name = NULL, *version = NULL;
        int32_t type = 0;
        int64_t feature = 0;
        if (ANeuralNetworks_getDevice(i, &device) ||
            ANeuralNetworksDevice_getName(device, &name) ||
            ANeuralNetworksDevice_getVersion(device, &version) ||
            ANeuralNetworksDevice_getType(device, &type) ||
            ANeuralNetworksDevice_getFeatureLevel(device, &feature)) {
            fprintf(stderr, "Could not read NNAPI device %u\n", i);
            return 1;
        }
        printf("%s type=%d feature=%lld version=%s", name, type, (long long)feature, version);
        if (type == ANEURALNETWORKS_DEVICE_ACCELERATOR)
            run_dense(device);
        puts("");
    }
    return 0;
}
