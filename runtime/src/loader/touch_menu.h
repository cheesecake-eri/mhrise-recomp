#pragma once
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace rise_touch {
// Cache names only. Never retain Lua stack objects between frames.
struct Menu {
  std::vector<std::string> names, building;
  unsigned selected = 0;
  bool errors = false, reveal = true;
  template<class Hash> void finish(Hash hash) {
    const bool changed = names != building;
    names.swap(building);
    building.clear();
    if (names.empty()) return;
    if (std::none_of(names.begin(), names.end(), [&](const auto &n){return hash(n)==selected;}))
      selected = hash(names.front());
    if (changed) reveal = true;
  }
  bool section(const char *name, unsigned key) {
    if (std::find(building.begin(), building.end(), name) == building.end())
      building.emplace_back(name);
    return !errors && selected == key;
  }
};

struct Touch {
  enum Mode { Idle, Pending, Scroll, Direct } mode = Idle;
  unsigned pane = 0;
  float x = 0, y = 0, last = 0;
  void begin(float px, float py, unsigned id) {
    x = px; y = last = py; pane = id; mode = id ? Pending : Direct;
  }
  // A vertical drag cannot activate a row or edit a slider. Horizontal
  // drags replay the original press before forwarding pointer movement.
  template<class Mouse, class Move>
  void event(float px, float py, bool down, float slop, bool cancelled, Mouse mouse, Move move) {
    if (mode == Idle) return;
    if (cancelled) {
      if (mode == Direct) mouse(px,py,false);
      mode = Idle;
      return;
    }
    if (mode == Pending) {
      float dx=std::abs(px-x), dy=std::abs(py-y);
      if (dy>=slop && dy>=dx) mode=Scroll;
      else if (dx>=slop || !down) {
        mode=Direct;
        mouse(x,y,true);
      }
    }
    if (mode == Scroll) {
      move(pane,last-py);
      last=py;
    } else if (mode == Direct) mouse(px,py,down);
    if (!down) mode=Idle;
  }
};
} // namespace rise_touch
