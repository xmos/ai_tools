// Run one model with its weights served from flash on an input file, print the output
// bytes and the invoke time in reference-clock ticks.
//   xsim [--plugin QSPI.so ...] --args bin/test_flash.xe <input.bin>
#include <assert.h>
#include <platform.h>
#include <stdio.h>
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

/** Flash spec for xsim's QSPI flash model. */
static inline fast_flash_spec_t get_sim_flash_spec(void) {
    fast_flash_spec_t spec = FAST_FLASH_SPEC_DEFAULT;
#if defined(__XS3A__)
    // xsim's QSPI flash (15.3.1) has no SFDP table: describe it instead of discovering it
    spec.flashId = 1;        // not -1 ("discover via SFDP")
    spec.numPages = 16384;   // 4 MB
    spec.idValue = 0x9D4015; // JEDEC ID it answers (ISSI)
#endif
    return spec;
}

/** Read the model input from a file. */
static void read_input(const char *path) {
    FILE *f = fopen(path, "rb");
    assert(f != NULL);
    size_t n = fread(model_input_ptr(0), 1, model_input_size(0), f);
    fclose(f);
    assert(n == model_input_size(0));
}

DECLARE_JOB(flash_server, (chanend_t *, flash_t *, int, fast_flash_ports_t *, fast_flash_spec_t *, int));
DECLARE_JOB(nn_thread, (chanend_t, const char *));

void nn_thread(chanend_t c_flash, const char *input_path) {
    model_init((void *)c_flash);
    read_input(input_path);
    uint32_t start = get_reference_time();
    model_invoke();
    uint32_t ticks = get_reference_time() - start;

    int8_t *out = (int8_t *)model_output_ptr(0);
    printf("OUTPUT:");
    for (unsigned i = 0; i < model_output_size(0); ++i) {
        printf(" %d", out[i]);
    }
    printf("\nINVOKE_TICKS: %lu\n", (unsigned long)ticks);
    chan_out_word(c_flash, FLASH_SERVER_QUIT);
}

int main(int argc, char *argv[]) {
    assert(argc == 2 && "usage: <input.bin>");
    fast_flash_spec_t flash_spec[1] = { get_sim_flash_spec() };
    fast_flash_ports_t qspi = { PORT_SQI_CS, PORT_SQI_SCLK, PORT_SQI_SIO, XCLKBLK_2 };
    flash_t headers[1];
    channel_t c_flash = chan_alloc();
    chanend_t clients[1] = { c_flash.end_a };

    PAR_JOBS(
        PJOB(flash_server, (clients, headers, 1, &qspi, flash_spec, 1)),
        PJOB(nn_thread, (c_flash.end_b, argv[1]))
    );
    return 0;
}
