# Dodo chess engine.
#   make                              Windows build (g++ with C++17, AVX2 CPU)
#   make EXE=dodo                     Linux build
#   make EXE=dodo EVALFILE=my.nnue    build with another network (OpenBench passes EVALFILE)
#   ./dodo bench                      fixed-depth benchmark; last line is "<nodes> nodes <nps> nps"
CC        = gcc
CXX       = g++
EXE      ?= dodo.exe
EVALFILE ?= nets/dodo-1.8.nnue
VERSION  ?= 1.8
ARCH     ?= -march=native
FEATURES  = -DSYZYGY -DCORRHIST -DPROBCUT -DQSEE -DSPACK -DCUTCNT -DNN_HIDDEN=512 -DNN_KB=1
CXXFLAGS  = -O3 $(ARCH) -std=c++17 -I. -Ithird_party/Fathom/src $(FEATURES) \
            -DPARAMS_FILE='"search_params_tuned.h"' \
            -DDODO_VERSION='"$(VERSION)"' -DDODO_NET='"$(EVALFILE)"'
LDFLAGS   = -static -lpthread

.PHONY: all clean
all: $(EXE)

$(EXE): src/dodo.cpp src/search_params_tuned.h src/tuned.h $(EVALFILE) tbprobe.o
	$(CXX) $(CXXFLAGS) -o $@ src/dodo.cpp tbprobe.o $(LDFLAGS)

tbprobe.o: third_party/Fathom/src/tbprobe.c
	$(CC) -O3 $(ARCH) -Ithird_party/Fathom/src -c -o $@ $<

clean:
	rm -f $(EXE) tbprobe.o
