CXX ?= c++
CXXFLAGS ?= -std=c++17 -O3 -Wall -Wextra
ARCH := $(shell $(CXX) -march=native -x c++ -c /dev/null -o /dev/null 2>/dev/null && echo -march=native || echo -mcpu=native)
# LEN=4 or 5 for a net that fits on a laptop
LEN ?= 6
NET = -DNTUPLE_LEN=$(LEN) -DNTUPLE_STAGES=5
HEADERS = $(wildcard *.h)
TESTS = tests/test_board tests/test_ntuple tests/test_search16 tests/test_etable

all: 2048 solver train

2048 solver train etable: %: %.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) $(ARCH) $(NET) -pthread -o $@ $<

tests/%: tests/%.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -I. -pthread -o $@ $<

test: $(TESTS)
	@for t in $(TESTS); do ./$$t || exit 1; done

clean:
	rm -f 2048 solver train etable $(TESTS)

.PHONY: all test clean
