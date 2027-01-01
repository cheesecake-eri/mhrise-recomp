#include "loader/touch_menu.h"
#include <cassert>
#include <cstdio>
int main(){
  using namespace rise_touch;
  Menu m;
  auto hash=[](const std::string& s){ return unsigned(s.at(0)); };
  auto frame=[&](){
    bool a=m.section("A",65), b=m.section("B",66);
    assert(a==m.section("A",65));
    m.finish(hash);
    assert(m.names.size()==2);
    return (a?1:0)+(b?2:0);
  };
  assert(frame()==0 && frame()==1);
  m.selected=66; assert(frame()==2);
  m.errors=true; assert(frame()==0);
  m.errors=false; assert(frame()==2);
  m.section("A",65); m.finish(hash); assert(m.selected==65);
  m.selected=66; m.finish(hash); assert(m.names.empty()); assert(frame()==2);
  Touch t;
  int press=0,release=0; float scroll=0;
  auto fire=[&](float x,float y,bool down,bool cancel=false){
    t.event(x,y,down,8,cancel,[&](float,float,bool d){if(d)++press;else ++release;},
      [&](unsigned id,float dy){assert(id==42); scroll+=dy;});
  };
  t.begin(20,100,42);fire(20,100,true);fire(21,88,true);fire(22,65,false);
  assert(scroll==35 && !press && !release);
  t.begin(20,100,42);fire(22,99,false);assert(press==1 && release==1);
  t.begin(20,100,42);fire(35,102,true);fire(46,102,false);assert(press==3 && release==2);
  t.begin(20,100,42);fire(-100,-100,false,true);assert(press==3 && release==2);
  t.begin(20,100,0);fire(20,100,true);fire(20,50,false);assert(press==4 && release==3);
  t.begin(20,100,42);fire(20,150,false);assert(scroll==-15 && press==4);
  puts("PASS selection, reload, errors, taps, swipe, slider, cancel, direct input");
}
