.PHONY: build-cpp setup lint format typecheck test check demo results report clean

UV ?= uv
CXX = clang++
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
  SHLIB_EXT := dylib
  SHLIB_FLAGS := -dynamiclib -install_name @rpath/libprefixrouter.dylib
else
  SHLIB_EXT := so
  SHLIB_FLAGS := -shared -fPIC
endif

CXXFLAGS := -std=c++20 -O3 -Wall -Wextra -Werror
LIB_OUT := build/libprefixrouter.$(SHLIB_EXT)
TEST_BIN := build/test_router
OMP_ENV := OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4
HEAVY := ../build-queue/heavy.py

build-cpp:
	mkdir -p build
	$(CXX) $(CXXFLAGS) $(SHLIB_FLAGS) -fPIC cpp/prefix_router.cpp -o $(LIB_OUT)
	$(CXX) $(CXXFLAGS) cpp/prefix_router.cpp cpp/test_router.cpp -o $(TEST_BIN)

setup:
	$(UV) sync

lint:
	$(UV) run ruff check .

format:
	$(UV) run ruff format --check .

typecheck:
	$(UV) run mypy src/

test: build-cpp
	./$(TEST_BIN)
	$(OMP_ENV) $(UV) run pytest

check: lint format typecheck test

demo: build-cpp
	$(OMP_ENV) $(UV) run llm-router demo

results: build-cpp
	./$(TEST_BIN) --bench --jsonl results/cpp_microbench_raw.jsonl
	@if [ -f "$(HEAVY)" ]; then \
		$(OMP_ENV) python3 "$(HEAVY)" --name llm-prefix-aware-router --max-minutes 8 -- $(UV) run llm-router results; \
	else \
		$(OMP_ENV) $(UV) run llm-router results; \
	fi

report:
	$(UV) run llm-router report

clean:
	rm -rf build .pytest_cache .mypy_cache .ruff_cache
