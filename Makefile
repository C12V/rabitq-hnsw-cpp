CXX := g++
HAS_AVX2 := $(shell echo 'int main(){}' | $(CXX) -x c++ -mavx2 -mbmi2 -mpopcnt - -o /dev/null 2>/dev/null && echo 1 || echo 0)
ifeq ($(HAS_AVX2),1)
ARCH_FLAGS ?= -mavx2 -mbmi2 -mpopcnt
else
ARCH_FLAGS ?=
endif

CXXFLAGS := -std=c++20 -O3 -Wall -Wextra -pthread $(ARCH_FLAGS) -Iinclude
LDFLAGS := -pthread

LIB_SRCS := src/linalg.cpp src/quantizer.cpp src/ivf.cpp src/hnsw.cpp src/storage.cpp
LIB_OBJS := $(patsubst src/%.cpp,build/%.o,$(LIB_SRCS))
MAIN_OBJ := build/main.o
TEST_OBJ := build/test_rabitq.o

APP_BIN := build/rabitq
TEST_BIN := build/test_rabitq

.PHONY: all test clean

all: $(APP_BIN)

$(APP_BIN): $(LIB_OBJS) $(MAIN_OBJ)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDFLAGS)

$(TEST_BIN): $(LIB_OBJS) $(TEST_OBJ)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDFLAGS)

build/%.o: src/%.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -c -o $@ $<

build/test_rabitq.o: tests/test_rabitq.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -c -o $@ $<

test: $(TEST_BIN)
	./$(TEST_BIN)

clean:
	rm -rf build
