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
// The contents of new descriptor sets that will be bound in cb: written by the thread, in order with its calls, when it's
// recording cb; at once otherwise (or with <data>/no_set_thread). Everything passed is copied.
void cmd_thread_update_sets(VkCommandBuffer cb, uint32_t count, const VkWriteDescriptorSet* writes);
void cmd_thread_update_template(VkCommandBuffer cb, PFN_vkUpdateDescriptorSetWithTemplate update, VkDescriptorSet set,
                                VkDescriptorUpdateTemplate t, const uint8_t* data, uint32_t size);
// Since the last call: calls deferred, calls made directly in order, the submit thread's waits and their time, and the
// descriptor sets written on the thread
void cmd_thread_stats(uint64_t* calls, uint64_t* direct, uint64_t* waits, uint64_t* wait_ns, uint64_t* sets);
}  // namespace nvn
