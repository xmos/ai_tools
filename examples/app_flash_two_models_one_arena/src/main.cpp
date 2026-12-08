#include <platform.h>
#include <xcore/chanend.h>
#include <xcore/channel.h>
#include <xcore/parallel.h>
#include <xcore/port.h>
#include <stdio.h>
#include <string.h>
#include "flash_server.h"
#include "model1.tflite.h"
#include "model2.tflite.h"

#include "image.h"
#include "image2.h"

uint8_t tensor_arena[LARGEST_TENSOR_ARENA_SIZE] __attribute__((aligned(8)));

#define NFLASH_SPECS 1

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

DECLARE_JOB(flash_server, (chanend_t *, weights_header_t*, int,
                           fast_flash_ports_t*, fast_flash_spec_t*, int));
DECLARE_JOB(nn_thread,  (chanend_t, chanend_t));

void nn_thread(chanend_t flash1, chanend_t flash2) {
    model1_init((void *)flash1);
    int8_t *inputs1 = (int8_t *)model1_input_ptr(0);
    int8_t *outputs1 = (int8_t *)model1_output_ptr(0);
    memcpy(inputs1, image, sizeof(image));     // copy data to inputs
    model1_invoke();
    printf("%s (%d%%)\n", outputs1[0] > outputs1[1] ? "No human" : "Human", (outputs1[1]+128)*100/255);

    // Note - when using a shared tensor arena,
    // you must initialise the model before INVOKE
    // when switching from one model to the other.
    model2_init((void *)flash2);
    int8_t *inputs2 = (int8_t *)model2_input_ptr(0);
    int8_t *outputs2 = (int8_t *)model2_output_ptr(0);
    memcpy(inputs2, image2, sizeof(image2));   // copy data to inputs
    model2_invoke();
    printf("%s (%d%%)\n", outputs2[0] > outputs2[1] ? "No human" : "Human", (outputs2[1]+128)*100/255);
    chan_out_word(flash1, FLASH_SERVER_QUIT);
}

#define NNETWORKS 2

int main(void) {
    weights_header_t headers[NNETWORKS];
    chanend_t flash_server_chanends[NNETWORKS];
    channel_t c_flash1     = chan_alloc();
    channel_t c_flash2     = chan_alloc();
    flash_server_chanends[0] = c_flash1.end_a;
    flash_server_chanends[1] = c_flash2.end_a;
    PAR_JOBS(
        PJOB(flash_server, (flash_server_chanends, headers, NNETWORKS,
                            &qspi, &flash_spec[0], NFLASH_SPECS)),
        PJOB(nn_thread,  (c_flash1.end_b, c_flash2.end_b))
        );
}
