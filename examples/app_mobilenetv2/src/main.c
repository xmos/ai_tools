// Copyright 2023 XMOS LIMITED.
// This Software is subject to the terms of the XMOS Public Licence: Version 1.
#include <xcore/channel.h>
#include <xcore/parallel.h>

#include "flash_server.h"
#include "stdio.h"
#include <platform.h>
#include <stdint.h>
#include <xcore/port.h>


DECLARE_JOB(f_server, (chanend_t*, weights_header_t*, int,
                       fast_flash_ports_t *, fast_flash_spec_t*,
                       int) );

DECLARE_JOB(f_client, (chanend_t));


weights_header_t headers[2];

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


extern void init(void * c_flash);
extern void inference();

void f_server(chanend_t c_flash[], weights_header_t headers[], int n_flash,
              fast_flash_ports_t *qspi, fast_flash_spec_t flash_spec[],
              int n_flash_spec) {
    flash_server(c_flash, headers, n_flash, qspi, flash_spec, n_flash_spec);
}

void f_client(chanend_t c_flash) {
    init((void*)c_flash);
    inference();
    chan_out_word(c_flash, FLASH_SERVER_QUIT);
}

int main() {
    channel_t a = chan_alloc();
    chanend_t fs[1] = {a.end_a};
    
    PAR_JOBS(
        PJOB(f_server, (fs,headers,1,&qspi,flash_spec,NFLASH_SPECS)),
        PJOB(f_client, (a.end_b)));

    return 0;
}
