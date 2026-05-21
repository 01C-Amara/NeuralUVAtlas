#ifndef NEURALUV_H
#define NEURALUV_H

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * All functions returning char* allocate an owned UTF-8 JSON string.
 * Call neuraluv_string_free on every non-null returned pointer.
 */

char *neuraluv_version(void);

void neuraluv_string_free(char *ptr);

char *neuraluv_validate_file_json(const char *path);

char *neuraluv_repair_file_json(const char *input_path, const char *output_path);

/*
 * Native unwrap only. Supported solver values:
 *   auto
 *   classic
 *   classic-planar
 *   planar
 *   neural-native
 *   native-neural
 *   paper-native
 *   native-paper
 *   per-face
 *   fallback
 *
 * The paper-neural external adapter is intentionally CLI-only for now.
 */
char *neuraluv_unwrap_file_json(
    const char *input_path,
    const char *output_path,
    const char *solver,
    bool repair
);

#ifdef __cplusplus
}
#endif

#endif
