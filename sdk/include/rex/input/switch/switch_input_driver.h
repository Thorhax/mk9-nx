/**
 * @file        rex/input/switch/switch_input_driver.h
 * @brief       Input driver for Nintendo Switch pads through libnx HID
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include <rex/input/input_driver.h>

namespace rex::input::nx {

// Polls the pads directly from HID shared memory on the calling guest thread.
// Unlike the SDL driver it needs no window and no UI-thread event pump.
//
// One slot per controller the system reports: slot 0 is the handheld (Joy-Cons attached to the console), slots 1-4
// are players No1-No4 (Pro Controllers, Joy-Con pairs, single Joy-Cons held sideways). Each connected slot is a device;
// the input system gives devices guest users in connection order, so the handheld and a Pro Controller are players 1
// and 2. (Before 2026-10-07 the handheld and No1 shared slot 0: a second controller connected in handheld mode
// became No1 and also drove player 1.)
class SwitchInputDriver final : public InputDriver {
 public:
  static constexpr size_t kSlotCount = 5;   // the handheld and No1-No4
  static constexpr size_t kPlayerCount = 4;  // players the system may assign (padConfigureInput)

  explicit SwitchInputDriver(rex::ui::Window* window, size_t window_z_order);
  ~SwitchInputDriver() override;

  X_STATUS Setup() override;

  void EnumerateDevices(std::vector<DeviceInfo>& out) override;
  void OnDevicesAssigned(const std::vector<DeviceInfo>& devices) override;
  X_RESULT GetDeviceState(DeviceId id, X_INPUT_STATE* out_state) override;
  X_RESULT GetDeviceCapabilities(DeviceId id, uint32_t flags,
                                 X_INPUT_CAPABILITIES* out_caps) override;
  X_RESULT SetDeviceVibration(DeviceId id, X_INPUT_VIBRATION* vibration) override;
  X_RESULT GetDeviceKeystroke(DeviceId id, uint32_t flags,
                              X_INPUT_KEYSTROKE* out_keystroke) override;

  /*
   * The driver is created without a window; it arrives later through InputSystem::AttachWindow.
   * It is kept to send the menu shortcuts to the UI thread.
   */
  void OnWindowAvailable(rex::ui::Window* window) override {
    window_ui_.store(window, std::memory_order_release);
  }

 private:
  // Holds libnx types, which stay out of this header: switch.h declares global
  // Thread, Mutex and Event types.
  struct Slot;

  // All of these require mutex_.
  Slot* FindSlot(DeviceId id);
  void Poll(size_t index);
  /* SDK menus on the gamepad: ZR, then +, then the D-pad (it was L+R). See the .cpp. */
  void UpdateMenuChord(Slot& slot, uint64_t held);
  void DispatchMenuShortcuts(Slot& slot, uint64_t held);
  /* input_first_press_is_player1: the controller in slot 'index' becomes guest player 1. See the .cpp. */
  bool TakePlayer1(size_t index);
  /* The system's controller applet (connect, reorder, split Joy-Cons), on the UI thread. */
  void ShowControllerApplet();

  std::mutex mutex_;
  std::array<std::unique_ptr<Slot>, kSlotCount> slots_;
  uint32_t connection_counter_ = 0;
  bool initialized_ = false;
  bool player1_chosen_ = false;
  std::atomic<rex::ui::Window*> window_ui_{nullptr};
};

}  // namespace rex::input::nx
