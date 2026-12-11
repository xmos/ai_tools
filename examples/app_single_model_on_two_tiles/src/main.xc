#include <stdint.h>
#include <stdio.h>
#include <platform.h>
#include "weights_server.h"

#define NUMBER_OF_MODELS 1
#include "model_weights.h"

extern const int8_t weights[];
extern void tile_ram_server(chanend c_tile_ram_clients[], weights_header_t headers[],
                            int n_tile_ram_clients, const int8_t * unsafe data);
extern void model_init(chanend f);
extern void inference();

int main(void) {
    chan c_flash_or_tile[NUMBER_OF_MODELS];

    par {
        on tile[0]: {
            weights_header_t headers[NUMBER_OF_MODELS];
            unsafe {
                const int8_t * unsafe weights_ptr = weights;
                tile_ram_server(c_flash_or_tile, headers, NUMBER_OF_MODELS, weights_ptr);
            }
        }

        on tile[1]: {
            unsafe {
            c_flash_or_tile[0] <: WEIGHTS_SERVER_INIT;

            model_init(c_flash_or_tile[0]);

            inference();

            c_flash_or_tile[0] <: WEIGHTS_SERVER_QUIT;
            }
        }
    }
    return 0;
}