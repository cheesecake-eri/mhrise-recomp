#pragma once
// Escalado de la imagen del juego a la pantalla con FSR 1 de AMD (EASU reconstruye de 1280x720 a 1920x1080, RCAS añade
// nitidez), en vez del blit lineal: el mismo coste que un efecto de posproceso pequeño (~1 ms) y bastante más nítido.
// <datos>/no_fsr vuelve al blit de siempre en vivo.

#include "nnsdk/nvn/vk.h"

namespace nvn::fsr {

// Escala src (vista muestreable, en GENERAL, de tamaño src_extent) a dst, una imagen del swapchain en
// TRANSFER_DST_OPTIMAL (dst_extent, formato dst_format). false si no puede (formato, recursos, push descriptors): quien
// llama hace el blit de siempre.
// viewport: la zona de src (desde 0,0) que se escala; src_extent, el tamaño de la textura entera.
// dst_extent and dst_offset: the rectangle of dst the picture goes to (the aspect ratio setting, window.cpp); screen,
// the whole of dst. It fills all of dst, black around the picture, and leaves it in TRANSFER_DST_OPTIMAL: the caller
// clears nothing when it returns true.
bool record(VkCommandBuffer cmd, VkImageView src, VkExtent2D src_extent, VkExtent2D viewport, VkImage dst,
            VkFormat dst_format, VkExtent2D dst_extent, VkOffset2D dst_offset, VkExtent2D screen);

// SGSR 1 straight into the swapchain image, for a present without executor_mutex() (commands.h: hold_present). direct_ready:
// everything it needs is there (record() makes it, the first frames). record_direct: as record(); false: use record().
bool direct_ready(VkFormat dst_format, VkExtent2D screen);
bool record_direct(VkCommandBuffer cmd, VkImageView src, VkExtent2D src_extent, VkExtent2D viewport, VkImage dst,
                   VkFormat dst_format, VkExtent2D dst_extent, VkOffset2D dst_offset, VkExtent2D screen);

// Before the swapchain is destroyed, with the queue idle (window.cpp): the views and framebuffers of its images go.
void forget_swapchain();

}  // namespace nvn::fsr
