# sml-gpt build
MLTON      ?= mlton
BIN        := bin
LIBDIR     := lib/github.com/sjqtentacles/sml-gpt
VENDOR     := lib/github.com/sjqtentacles
DEPS       := sml-parsec sml-json sml-unicode sml-float sml-tensor \
              sml-transformer sml-safetensors sml-bytebpe sml-gpt
TEST_MLB   := test/sources.mlb
CLI_MLB    := cli/sources.mlb
SRCS       := $(foreach d,$(DEPS),$(wildcard $(VENDOR)/$(d)/*.sml $(VENDOR)/$(d)/*.sig $(VENDOR)/$(d)/*.mlb)) \
              $(wildcard test/*.sml) $(TEST_MLB)

.PHONY: all test poly test-poly all-tests cli clean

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

all-tests: test test-poly

cli: $(BIN)/gpt

$(BIN)/gpt: $(SRCS) $(wildcard cli/*.sml) $(CLI_MLB) | $(BIN)
	$(MLTON) -output $@ $(CLI_MLB)

$(BIN):
	mkdir -p $(BIN)

clean:
	rm -rf $(BIN)
