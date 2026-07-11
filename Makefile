# sml-gpt build
MLTON      ?= mlton
BIN        := bin
LIBDIR     := lib/github.com/sjqtentacles/sml-gpt
VENDOR     := lib/github.com/sjqtentacles
DEPS       := sml-parsec sml-json sml-unicode sml-float sml-tensor \
              sml-transformer sml-safetensors sml-bytebpe sml-gpt
TEST_MLB   := test/sources.mlb
CLI_MLB    := cli/sources.mlb
EXAMPLE_MLB:= examples/sources.mlb
SRCS       := $(foreach d,$(DEPS),$(wildcard $(VENDOR)/$(d)/*.sml $(VENDOR)/$(d)/*.sig $(VENDOR)/$(d)/*.mlb)) \
              $(wildcard test/*.sml) $(TEST_MLB) \
              $(wildcard examples/*.sml) $(EXAMPLE_MLB)

.PHONY: all test poly test-poly verify-identical all-tests example example-poly cli clean

all: $(BIN)/test-mlton

$(BIN)/test-mlton: $(SRCS) | $(BIN)
	$(MLTON) -output $@ $(TEST_MLB)

test: $(BIN)/test-mlton
	$(BIN)/test-mlton

poly: $(BIN)/test-poly

$(BIN)/test-poly: $(SRCS) tools/polybuild | $(BIN)
	sh tools/polybuild -o $@ $(TEST_MLB)

test-poly: $(BIN)/test-poly
	$(BIN)/test-poly

all-tests: test test-poly verify-identical

example: $(BIN)/demo
	./$(BIN)/demo

$(BIN)/demo: $(SRCS) | $(BIN)
	$(MLTON) -output $@ $(EXAMPLE_MLB)

# Demos are top-level scripts (no `main`), so the Poly side runs them via
# use-loading rather than linking a binary.
example-poly:
	sh tools/polybuild -r $(EXAMPLE_MLB)

cli: $(BIN)/gpt

$(BIN)/gpt: $(SRCS) $(wildcard cli/*.sml) $(CLI_MLB) | $(BIN)
	$(MLTON) -output $@ $(CLI_MLB)

$(BIN):
	mkdir -p $(BIN)

clean:
	rm -rf $(BIN)

# The dual-compiler contract: both suites must print byte-identical output.
# Recursive make -s captures the raw suite stdout regardless of poly strategy.
verify-identical:
	$(MAKE) -s test > $(BIN)/out-mlton.txt
	$(MAKE) -s test-poly > $(BIN)/out-poly.txt
	diff $(BIN)/out-mlton.txt $(BIN)/out-poly.txt
	@echo "byte-identical: OK"
