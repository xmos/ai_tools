#include <platform.h>
#include <stdint.h>
#include <stdio.h>
#include <xcore/chanend.h>
#include <xcore/channel.h>
#include <xcore/parallel.h>
#include <xcore/port.h>
#include "flash_server.h"
#include "model.tflite.h"
#include "lion.h"

#define NUMBER_OF_MODELS 1
#define NFLASH_SPECS 1
#define LION_CLASS 291

// VX4 platform.h is empty: flash ports as in XK-EVK-XU416.xn
#if defined(__VX4B__)
#include <vx_ports.h>
#define PORT_SQI_CS   VX_PORT_1B
#define PORT_SQI_SCLK VX_PORT_1C
#define PORT_SQI_SIO  VX_PORT_4B
#endif

// fast_flash_* map to the XS3 (libquadflash) or VX4 (libflash) types
fast_flash_spec_t flash_spec[NFLASH_SPECS] = {
    FAST_FLASH_SPEC_DEFAULT
};

fast_flash_ports_t qspi = {
    PORT_SQI_CS,
    PORT_SQI_SCLK,
    PORT_SQI_SIO,
    XS1_CLKBLK_2
};

// Sample input image: a LION, 160x160x3 = 76800 bytes
static const uint8_t lion_image[] = LION_IMAGE;

/** Copy the image into the input tensor, shifting 0..255 to -128..127. */
static void load_input() {
    int8_t *in = model_input(0)->data.int8;
    for (int i = 0; i < model_input_size(0); ++i) {
        in[i] = lion_image[i] - 128;
    }
}

/** Index of the highest output score. */
static int top_class() {
    int8_t *out = model_output(0)->data.int8;
    int max_index = 0;
    int max = out[0];
    for (int i = 1; i < model_output_size(0); ++i) {
        if (out[i] > max) {
            max = out[i];
            max_index = i;
        }
    }
    return max_index;
}

DECLARE_JOB(flash_server, (chanend_t *, weights_header_t *, int, fast_flash_ports_t *, fast_flash_spec_t *, int));
DECLARE_JOB(nn_thread, (chanend_t));

void nn_thread(chanend_t c_flash) {
    model_init((void *)c_flash);
    load_input();
    model_invoke();
    int cls = top_class();
    printf("\nInferred class = %d (score %d)\n", cls, model_output(0)->data.int8[cls]);
    printf("%s\n", cls == LION_CLASS ? "Correct - Inferred class is LION!" : "Incorrect class!");
    chan_out_word(c_flash, FLASH_SERVER_QUIT);
}

int main(void) {
    weights_header_t headers[NUMBER_OF_MODELS];
    chanend_t flash_server_chanends[NUMBER_OF_MODELS];
    channel_t c_flash = chan_alloc();
    flash_server_chanends[0] = c_flash.end_a;

    PAR_JOBS(
        PJOB(flash_server, (flash_server_chanends, headers, NUMBER_OF_MODELS, &qspi, flash_spec, NFLASH_SPECS)),
        PJOB(nn_thread, (c_flash.end_b))
    );
    return 0;
}
