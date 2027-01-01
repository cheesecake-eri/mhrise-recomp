// SPDX-License-Identifier: GPL-3.0-or-later
// VTCM (the DSP's on-chip memory) and the matrix unit, through the resource manager of the process the library is loaded into.
//
// Declared from public sources, names and arguments only:
//   VTCM: https://github.com/LibreStatic/lightforge-hvx/blob/main/dsp/lfhvx_skel.c (MIT), which has used them on a device;
//   the matrix unit, asked for with the VTCM and then locked by the thread that uses it:
//     https://github.com/kvark/npu/blob/main/src/hexagon/program.rs (MIT), which has used them on a device,
//     https://github.com/sqlsec/Snapdragon-Hackintosh/blob/main/tools/cdsp-npu/npu_skel.c (BSD-2-Clause-Patent).
// Build with -DTF_NO_MATRIX_UNIT to leave the unit out: it is then refused like any other request.
//
// The attributes are only ever handed over by address: room enough, zeroed. The functions are weak, so a system without
// them gives "no VTCM" and not a library that does not load.
//
// No public source gives the arguments of two further calls, so they are not made: the one that asks the manager not to
// clear VTCM when it is given back, and the one that reads its capabilities.
#pragma once
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct { uint64_t opaque[32]; } compute_res_attr_t;

__attribute__((weak)) int compute_resource_attr_init(compute_res_attr_t *a);
__attribute__((weak)) int compute_resource_attr_set_vtcm_param(compute_res_attr_t *a, unsigned int size, unsigned char single_page);
__attribute__((weak)) unsigned int compute_resource_acquire(compute_res_attr_t *a, unsigned int timeout_us);
__attribute__((weak)) void *compute_resource_attr_get_vtcm_ptr(compute_res_attr_t *a);
__attribute__((weak)) int compute_resource_release(unsigned int context);
#ifndef TF_NO_MATRIX_UNIT
__attribute__((weak)) int compute_resource_attr_set_hmx_param(compute_res_attr_t *a, unsigned char wanted);
__attribute__((weak)) int compute_resource_hmx_lock(unsigned int context);
__attribute__((weak)) int compute_resource_hmx_unlock(unsigned int context);
#endif
__attribute__((weak)) int compute_resource_query_VTCM(unsigned int client, unsigned int *total, void *total_pages, unsigned int *avail, void *avail_pages);

enum { TF_SYS_UNSUPPORTED = -1 };

static inline int HAP_compute_res_attr_init(compute_res_attr_t *a) {
    memset(a, 0, sizeof *a);
    return compute_resource_attr_init ? compute_resource_attr_init(a) : TF_SYS_UNSUPPORTED;
}
static inline int HAP_compute_res_attr_set_vtcm_param(compute_res_attr_t *a, unsigned int size, unsigned char single_page) {
    return compute_resource_attr_set_vtcm_param ? compute_resource_attr_set_vtcm_param(a, size, single_page) : TF_SYS_UNSUPPORTED;
}
static inline int HAP_compute_res_attr_set_vtcm_clear_on_release(compute_res_attr_t *a, unsigned char clear) {
    (void)a; (void)clear;
    return TF_SYS_UNSUPPORTED;
}
static inline unsigned int HAP_compute_res_acquire(compute_res_attr_t *a, unsigned int timeout_us) {
    return compute_resource_acquire ? compute_resource_acquire(a, timeout_us) : 0;   // (0: not acquired)
}
static inline void *HAP_compute_res_attr_get_vtcm_ptr(compute_res_attr_t *a) {
    return compute_resource_attr_get_vtcm_ptr ? compute_resource_attr_get_vtcm_ptr(a) : 0;
}
static inline int HAP_compute_res_release(unsigned int context) {
    return compute_resource_release ? compute_resource_release(context) : TF_SYS_UNSUPPORTED;
}

// The matrix unit. The lock has no time limit. Only under HAP_power_set_HMX's vote: a probe that also locked it without one hung the DSP
#ifndef TF_NO_MATRIX_UNIT
static inline int HAP_compute_res_attr_set_hmx_param(compute_res_attr_t *a, unsigned char wanted) {
    return compute_resource_attr_set_hmx_param ? compute_resource_attr_set_hmx_param(a, wanted) : TF_SYS_UNSUPPORTED;
}
static inline int HAP_compute_res_hmx_lock(unsigned int context) { return compute_resource_hmx_lock ? compute_resource_hmx_lock(context) : TF_SYS_UNSUPPORTED; }
static inline int HAP_compute_res_hmx_unlock(unsigned int context) { return compute_resource_hmx_unlock ? compute_resource_hmx_unlock(context) : TF_SYS_UNSUPPORTED; }
#else
static inline int HAP_compute_res_attr_set_hmx_param(compute_res_attr_t *a, unsigned char wanted) { (void)a; (void)wanted; return TF_SYS_UNSUPPORTED; }
static inline int HAP_compute_res_hmx_lock(unsigned int context) { (void)context; return TF_SYS_UNSUPPORTED; }
static inline int HAP_compute_res_hmx_unlock(unsigned int context) { (void)context; return TF_SYS_UNSUPPORTED; }
#endif

// The sizes of the pages are not asked for (no public source gives their layout): they read 0
typedef struct { struct { unsigned int page_size, num_pages; } page_list[2]; } compute_res_vtcm_page_t;
static inline int HAP_compute_res_query_VTCM(unsigned int client, unsigned int *total, compute_res_vtcm_page_t *total_pages, unsigned int *avail,
                                             compute_res_vtcm_page_t *avail_pages) {
    (void)total_pages; (void)avail_pages;
    return compute_resource_query_VTCM ? compute_resource_query_VTCM(client, total, 0, avail, 0) : TF_SYS_UNSUPPORTED;
}
enum { HAP_COMPUTE_RES_PREEMPTION_CAPABILITY = 0 };
static inline int HAP_compute_res_query_capability(unsigned int what, unsigned int *value) {
    (void)what; (void)value;
    return TF_SYS_UNSUPPORTED;
}

#ifdef __cplusplus
}
#endif
