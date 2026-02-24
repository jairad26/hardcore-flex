# ============================================================================
# HARDCORE/FLEX — C Reference Model Build
# ============================================================================
# Targets:
#   make            Build moe_transformer (default)
#   make debug      Build with debug symbols + sanitizers
#   make profile    Build with profiling (gprof)
#   make run        Build and run with GPT-2 Small config
#   make run-20b    Build and run gpt-oss-20b parameter analysis (profile-only)
#   make clean      Remove build artifacts
# ============================================================================

CC       ?= gcc
CFLAGS   := -std=c11 -Wall -Wextra -Wpedantic -O2
LDFLAGS  := -lm

TARGET   := moe_transformer
SRC      := moe_transformer.c

# Prefetch tracing (uncomment or pass TRACE=1)
ifdef TRACE
CFLAGS += -DTRACE_PREFETCH
endif

.PHONY: all debug profile run run-20b clean help

all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

debug: CFLAGS := -std=c11 -Wall -Wextra -Wpedantic -g -O0 -fsanitize=address,undefined
debug: LDFLAGS += -fsanitize=address,undefined
debug: $(TARGET)

profile: CFLAGS := -std=c11 -Wall -Wextra -Wpedantic -O2 -pg
profile: LDFLAGS += -pg
profile: $(TARGET)

run: $(TARGET)
	./$(TARGET) --gpt2 --seq-len 8

run-20b: $(TARGET)
	./$(TARGET) --gpt-oss-20b --profile-only

clean:
	rm -f $(TARGET) gmon.out
	rm -rf *.dSYM

help:
	@echo "HARDCORE/FLEX C Reference Model"
	@echo "==============================="
	@echo "  make            Build moe_transformer"
	@echo "  make debug      Build with debug + ASan/UBSan"
	@echo "  make profile    Build with gprof profiling"
	@echo "  make run        Run GPT-2 Small (8 tokens)"
	@echo "  make run-20b    Run gpt-oss-20b parameter analysis"
	@echo "  make TRACE=1    Build with MoE prefetch trace output"
	@echo "  make clean      Remove build artifacts"
