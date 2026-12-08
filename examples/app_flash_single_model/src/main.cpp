#include <platform.h>
#include <xcore/chanend.h>
#include <xcore/channel.h>
#include <xcore/parallel.h>
#include <xcore/port.h>
#include <stdio.h>
#include <string.h>
#include "flash_server.h"
#include "model.tflite.h"

#include "image.h"
#include "image2.h"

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

DECLARE_JOB(flash_server, (chanend_t *, weights_header_t*, int, fast_flash_ports_t*, fast_flash_spec_t*, int));
DECLARE_JOB(nn_thread,  (chanend_t));

void nn_thread(chanend_t x) {
    model_init((void *)x);
    int8_t *inputs = (int8_t *)model_input_ptr(0);
    int8_t *outputs = (int8_t *)model_output_ptr(0);
    memcpy(inputs, image, sizeof(image));     // copy data to inputs
    model_invoke();
    printf("%s (%d%%)\n", outputs[0] > outputs[1] ? "No human" : "Human", (outputs[1]+128)*100/255);
    memcpy(inputs, image2, sizeof(image2));   // copy data to inputs
    model_invoke();
    printf("%s (%d%%)\n", outputs[0] > outputs[1] ? "No human" : "Human", (outputs[1]+128)*100/255);
    chan_out_word(x, FLASH_SERVER_QUIT);
}

#define NNETWORKS 1

int main(void) {
    weights_header_t headers[NNETWORKS];
    chanend_t flash_server_chanends[NNETWORKS];
    channel_t c_flash     = chan_alloc();
    flash_server_chanends[0] = c_flash.end_a;

    PAR_JOBS(
        PJOB(flash_server, (flash_server_chanends, headers, NNETWORKS, &qspi, &flash_spec[0], NFLASH_SPECS)),
        PJOB(nn_thread,  (c_flash.end_b))
        );
}
