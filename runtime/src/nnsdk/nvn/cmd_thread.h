#pragma once
// The command recording thread (cmd_thread.cpp): the executor's vkCmd* calls into its submission's command buffer made
// on a second thread. <data>/no_cmd_thread: on the submit thread, as before.

#include <cstdint>

#include "nnsdk/nvn/vk.h"

namespace nvn {
// After the instance's functions are loaded (driver.cpp): volk's vkCmd* entries go through the wrappers
void cmd_thread_install();
// On the submit thread, after vkBeginCommandBuffer(cb): its calls into cb are deferred until cb's vkEndCommandBuffer (or
// vkResetCommandBuffer, or cmd_thread_stop), which waits for all of them
void cmd_thread_start(VkCommandBuffer cb);
// The count draws the context gets from vkGetDeviceProcAddr (vk.cpp): the same, through the thread
PFN_vkCmdDrawIndexedIndirectCountKHR cmd_thread_wrap_indexed_count(PFN_vkCmdDrawIndexedIndirectCountKHR real);
PFN_vkCmdDrawIndirectCountKHR cmd_thread_wrap_count(PFN_vkCmdDrawIndirectCountKHR real);
void cmd_thread_stop();
// Since the last call: calls deferred, calls made directly in order, the submit thread's waits and their time
void cmd_thread_stats(uint64_t* calls, uint64_t* direct, uint64_t* waits, uint64_t* wait_ns);
}  // namespace nvn
