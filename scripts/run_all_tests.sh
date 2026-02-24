#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

PASS=0
FAIL=0
SKIP=0

run_test() {
    local test_dir="$1"
    local test_name="$(basename "$test_dir")"

    echo -e "\n${YELLOW}━━━ Running: ${test_name} ━━━${NC}"

    if ! command -v cocotb-config &>/dev/null; then
        echo -e "${RED}cocotb not installed. Install: pip install cocotb${NC}"
        SKIP=$((SKIP + 1))
        return
    fi

    if ! command -v iverilog &>/dev/null; then
        echo -e "${RED}Icarus Verilog not installed. Install: brew install icarus-verilog${NC}"
        SKIP=$((SKIP + 1))
        return
    fi

    if make -C "$test_dir" 2>&1; then
        echo -e "${GREEN}✓ ${test_name} PASSED${NC}"
        PASS=$((PASS + 1))
    else
        echo -e "${RED}✗ ${test_name} FAILED${NC}"
        FAIL=$((FAIL + 1))
    fi
}

echo "============================================"
echo " HARDCORE/FLEX — Test Suite"
echo "============================================"
echo "Project root: $PROJECT_ROOT"
echo ""

for test_dir in "$PROJECT_ROOT"/tb/test_*/; do
    if [ -f "$test_dir/Makefile" ]; then
        run_test "$test_dir"
    fi
done

echo ""
echo "============================================"
echo " Results: ${PASS} passed, ${FAIL} failed, ${SKIP} skipped"
echo "============================================"

if [ "$FAIL" -gt 0 ]; then
    exit 1
fi
