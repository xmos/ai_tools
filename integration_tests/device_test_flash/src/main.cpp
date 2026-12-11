// Run one model with its weights served from flash on an input file, print the output
// bytes (hex) and the init / invoke times in reference-clock ticks. One input and one
// output tensor, of any type.
//   xsim --xscope "-offline <file>" [--plugin QSPI.so ...] --args <app>.xe <input.bin> sim
//   xrun --xscope --adapter-id <id> --args <app>.xe <input.bin> hw
// Build with -DTFLMC_XCORE_PROFILE (cmake -DPROFILE=ON) for per-operator times.
#include <assert.h>
#include <platform.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <xcore/channel.h>
#include <xcore/hwtimer.h>
#include <xcore/parallel.h>
#include <xcore/port.h>
#include "flash_server.h"
#include "model.tflite.h"

// VX4 platform.h is empty: flash ports as in XK-EVK-XU416.xn
#if defined(__VX4B__)
#include <vx_ports.h>
#define PORT_SQI_CS   VX_PORT_1B
#define PORT_SQI_SCLK VX_PORT_1C
#define PORT_SQI_SIO  VX_PORT_4B
#define XCLKBLK_2     VX_CLKBLK_2
#else
#define XCLKBLK_2     XS1_CLKBLK_2
#endif

/** Invokes after the first one, to time a warm invoke (xsim is slow: one there). */
#define N_REPEAT_INVOKES_HW  4
#define N_REPEAT_INVOKES_SIM 1

/** The model input, kept to re-run the same input. */
static int8_t *input_copy;
static size_t input_bytes;

/** Flash spec: xsim's flash model, or discovery via SFDP on hardware. */
static inline fast_flash_spec_t get_flash_spec(int on_hardware) {
    fast_flash_spec_t spec = FAST_FLASH_SPEC_DEFAULT;
#if defined(__XS3A__)
    if (!on_hardware) {
        // xsim's QSPI flash (15.3.1) has no SFDP table: describe it instead of discovering it
        spec.flashId = 1;        // not -1 ("discover via SFDP")
        spec.numPages = 16384;   // 4 MB
        spec.idValue = 0x9D4015; // JEDEC ID it answers (ISSI)
    }
#endif
    return spec;
}

/** Read the whole input file into input_copy.
 * Called before the flash server starts: on hardware, file I/O goes to the host as JTAG
 * syscalls (stdout goes over xSCOPE, but files don't), which pause the tile and can
 * break a flash transaction under way (seen on VX4: the first SFDP read after connecting
 * failed, read a wrong page count, or crashed). */
static void read_input(const char *path) {
    FILE *f = fopen(path, "rb");
    assert(f != NULL);
    fseek(f, 0, SEEK_END);
    input_bytes = ftell(f);
    fseek(f, 0, SEEK_SET);
    input_copy = (int8_t *)malloc(input_bytes);
    assert(input_copy != NULL);
    size_t n = fread(input_copy, 1, input_bytes, f);
    fclose(f);
    assert(n == input_bytes);
}

/** Copy the input into the model and invoke it; return the invoke time in ticks. */
static uint32_t timed_invoke(void) {
    memcpy(model_input_ptr(0), input_copy, model_input_size(0));
    uint32_t start = get_reference_time();
    TfLiteStatus status = model_invoke();
    uint32_t ticks = get_reference_time() - start;
    assert(status == kTfLiteOk);
    return ticks;
}

DECLARE_JOB(flash_server, (chanend_t *, weights_header_t *, int, fast_flash_ports_t *, fast_flash_spec_t *, int));
DECLARE_JOB(nn_thread, (chanend_t, int));

// No file I/O here: see read_input(). printf is safe (over xSCOPE).
void nn_thread(chanend_t c_flash, int n_repeat) {
    uint32_t start = get_reference_time();
    TfLiteStatus status = model_init((void *)c_flash);
    uint32_t init_ticks = get_reference_time() - start;
    assert(status == kTfLiteOk);
    assert(input_bytes == model_input_size(0));

    // First invoke: its output is the one checked against the host
    uint32_t first_ticks = timed_invoke();
    size_t n_out = model_output_size(0);
    int8_t *first_out = (int8_t *)malloc(n_out);
    assert(first_out != NULL);
    memcpy(first_out, model_output_ptr(0), n_out);

    // Repeated invokes on the same input: warm times, and the output must not change
    uint32_t repeat_ticks[N_REPEAT_INVOKES_HW];
    int stable = 1;
    for (int r = 0; r < n_repeat; ++r) {
        repeat_ticks[r] = timed_invoke();
        stable &= memcmp(first_out, model_output_ptr(0), n_out) == 0;
    }

    // Raw output bytes in hex: the test reads them as the model's output type
    printf("OUTPUT_HEX: ");
    for (unsigned i = 0; i < n_out; ++i) {
        printf("%02x", (uint8_t)first_out[i]);
    }
    printf("\nINIT_TICKS: %lu\n", (unsigned long)init_ticks);
    printf("INVOKE_TICKS: %lu\n", (unsigned long)first_ticks);
    printf("REPEAT_INVOKE_TICKS:");
    for (int r = 0; r < n_repeat; ++r) {
        printf(" %lu", (unsigned long)repeat_ticks[r]);
    }
    printf("\nOUTPUT_STABLE: %d\n", stable);
    chan_out_word(c_flash, FLASH_SERVER_QUIT);
}

int main(int argc, char *argv[]) {
    assert(argc == 3 && "usage: <input.bin> sim|hw");
    int on_hardware = strcmp(argv[2], "hw") == 0;
    read_input(argv[1]);
    fast_flash_spec_t flash_spec[1] = { get_flash_spec(on_hardware) };
    fast_flash_ports_t qspi = { PORT_SQI_CS, PORT_SQI_SCLK, PORT_SQI_SIO, XCLKBLK_2 };
    weights_header_t headers[1];
    channel_t c_flash = chan_alloc();
    chanend_t clients[1] = { c_flash.end_a };

    PAR_JOBS(
        PJOB(flash_server, (clients, headers, 1, &qspi, flash_spec, 1)),
        PJOB(nn_thread, (c_flash.end_b, on_hardware ? N_REPEAT_INVOKES_HW : N_REPEAT_INVOKES_SIM))
    );
    return 0;
}
