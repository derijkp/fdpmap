CXX ?= g++
CXXFLAGS ?= -O3 -march=native -std=c++17 -pthread -Wall -Wno-ignored-attributes

fdpmap: fdpmap.cpp
	$(CXX) $(CXXFLAGS) $< -o $@ -lz

clean:
	rm -f fdpmap
