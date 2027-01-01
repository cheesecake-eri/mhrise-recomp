// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once
// Generación de frames LSFG 2x (Lossless Scaling, con la DLL del jugador) en el presentador. El juego sigue
// presentando 30 frames reales por segundo; entre cada par se presenta uno generado y la pantalla de 60 Hz
// muestra 60. Apagado por defecto: <datos>/lsfg lo enciende en vivo y quitarlo lo apaga.

#include <cstdint>

#include "nnsdk/nvn/vk.h"

namespace nvn {

struct PresentSource;
struct Texture;
struct Window;

namespace lsfg {

// Imágenes del swapchain: 4 si hay una Lossless.dll (el generado y el real van seguidos a FIFO y el segundo
// no debe esperar a que la pantalla suelte una), 3 si no (como siempre).
uint32_t swapchain_images(const VkSurfaceCapabilitiesKHR& caps);

// nvn::present, tras el ritmo de 33 ms y antes de presentar el frame real: si LSFG está encendido y listo,
// copia la textura de la ventana, calcula el frame intermedio entre el real anterior y este y lo presenta.
// El real lo presenta después window.cpp como siempre. Toma executor_mutex() y vk_queue_mutex(), en ese orden, por su cuenta.
// Tiempo de GPU que hay que reservarle a LSFG en cada frame real (ns; 0 si está apagado): executor.cpp se lo suma al
// tiempo de GPU que mide la resolución dinámica del juego, para que esta deje sitio al frame generado.
int64_t reserved_ns();
// How far apart the pictures of one real frame go on screen (a refresh, or more with a target below the refresh rate):
// window.cpp presents the real frame this long after the last generated one.
int64_t spacing_ns();
// Devuelve cuándo presentó el generado (steady_clock en ns, CLOCK_MONOTONIC), o 0 si no hubo; en *id, su presentID
// de VK_GOOGLE_display_timing (impar).
// source (commands.h: hold_present): the picture to read without executor_mutex(), and vk_queue_mutex() only around each
// submit and present; nullptr: t, with both locks throughout.
int64_t present_generated(Window& w, Texture* t, uint32_t* id = nullptr, const PresentSource* source = nullptr);
// Android's vkQueuePresentKHR waits for the GPU to be done with the picture presented before (queueBuffer, for the fence of
// the last buffer), and with two a frame it's seldom done: with the queue's lock taken, none of the game's submissions
// would get through meanwhile. So, without that lock, before each present: wait_presented() waits for it (100 ms at most).
// presented: the fence of the real picture just presented (null: none to wait for). All on the presenting thread.
void presented(VkFence done);
void wait_presented();

}  // namespace lsfg
}  // namespace nvn
