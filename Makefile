# Dodo chess engine. Build:  make            (needs g++ with C++17, AVX2 CPU)
#                            make EXE=dodo   (Linux)
CC      = gcc
CXX     = g++
EXE     ?= dodo.exe
NET     ?= nets/dodo-gen3-256.nnue
VERSION ?= 1.5
ARCH    ?= -march=native
CXXFLAGS = -O3 $(ARCH) -std=c++17 -I. -Ithird_party/Fathom/src -DSYZYGY -DCORRHIST \
           -DDODO_VERSION='"$(VERSION)"' -DDODO_NET='"$(NET)"'
LDFLAGS  = -static -lpthread

$(EXE): src/dodo.cpp src/search_params.h $(NET) tbprobe.o
	$(CXX) $(CXXFLAGS) -o $@ src/dodo.cpp tbprobe.o $(LDFLAGS)

tbprobe.o: third_party/Fathom/src/tbprobe.c
	$(CC) -O3 $(ARCH) -Ithird_party/Fathom/src -c -o $@ $<

clean:
	rm -f $(EXE) tbprobe.o
