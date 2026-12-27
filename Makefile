CXX := g++
CXXFLAGS := -std=c++20 -O2 -Wall -Wextra -pthread -Iinclude
LDFLAGS := -pthread

LIB_SRCS := src/linalg.cpp src/quantizer.cpp src/hnsw.cpp src/storage.cpp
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
