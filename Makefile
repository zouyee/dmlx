# dmlx Makefile — Aggregates build, test, and verification commands.
#
# Usage:
#   make                  — Build the CLI binary
#   make check-invariants — Run static invariants & Metal shader checks
#   make test             — Run static checks, Zig unit tests, and Python script tests
#   make test-real-models — Run opt-in local checkpoint multimodal/audio smoke tests
#   make test-agents      — Run full pi + codex E2E integration gate against local model
#   make test-agents-fast — Run 1-task pi + codex E2E smoke gate (bugfix_lru_cache)
#   make install-hooks    — Configure git core.hooksPath to versioned .githooks/
#   make verify           — Run DeepSeek V4 & Metal kernel verification suite
#   make benchmark        — Run full benchmark (build + unit test + perf + e2e + report)
#   make check            — Run everything (build + test + verify + benchmark)
#
# Environment variables:
#   MODEL_PATH        — Path to DeepSeek V4 model (default: ~/models/DeepSeek-V4-Flash-4bit)
#   MAX_TTFT_MS       — TTFT threshold for benchmark (default: 500)
#   MAX_ITL_MS        — ITL threshold for benchmark (default: 150)

.PHONY: all build check-invariants test test-real-models test-agents test-agents-fast install-hooks clean bundle verify release-smoke e2e benchmark check

# Default target
all: build

# Paths
PROJECT_DIR     := $(shell dirname $(realpath $(lastword $(MAKEFILE_LIST))))
MODEL_PATH      ?= $(HOME)/models/DeepSeek-V4-Flash-4bit
AGENT_MODEL     ?= Qwen4-35B-A3B-4bit
AGENT_HARNESSES ?= pi,codex
CLI             := $(PROJECT_DIR)/zig-out/bin/dmlx

# Build options
ZIG_BUILD_OPTS := -Doptimize=ReleaseFast

# ------------------------------------------------------------------
# Build
# ------------------------------------------------------------------
build:
	@echo "📦 Building dmlx..."
	cd "$(PROJECT_DIR)" && zig build $(ZIG_BUILD_OPTS)
	@echo "✅ Build complete: $(CLI)"

# ------------------------------------------------------------------
# Static invariants & shader syntax
# ------------------------------------------------------------------
check-invariants:
	@echo "🔍 Running static invariants & shader checks..."
	cd "$(PROJECT_DIR)" && zig build check-invariants && zig build check-shaders
	@echo "✅ Static checks passed"

# ------------------------------------------------------------------
# Test (fast inner loop; decoupled from ReleaseFast binary build)
# ------------------------------------------------------------------
test: check-invariants
	@echo ""
	@echo "🧪 Running Zig unit tests & script self-tests..."
	cd "$(PROJECT_DIR)" && zig build test && zig build test-scripts
	@echo "✅ Unit tests passed"

test-real-models:
	@echo "🧪 Running opt-in local checkpoint smoke tests (DMLX_REAL_MODEL_TESTS=1)..."
	cd "$(PROJECT_DIR)" && DMLX_REAL_MODEL_TESTS=1 zig build test-lib \
		-Dtest-filter=TalkerNativeRunner,AudioTowerNative,Code2WavNativeRunner,QwenVitNative,Inkling2VitNative
	@echo "✅ Real-model smoke tests passed"

test-agents: build
	@echo "🤖 Running full pi + codex E2E integration gate ($(AGENT_MODEL))..."
	python3 "$(PROJECT_DIR)/scripts/run_agent_e2e.py" \
		--bin "$(CLI)" --model "$(AGENT_MODEL)" --harnesses "$(AGENT_HARNESSES)"

test-agents-fast: build
	@echo "🤖 Running fast 1-task pi + codex E2E smoke gate ($(AGENT_MODEL))..."
	python3 "$(PROJECT_DIR)/scripts/run_agent_e2e.py" \
		--bin "$(CLI)" --model "$(AGENT_MODEL)" --harnesses "$(AGENT_HARNESSES)" \
		--tasks bugfix_lru_cache

install-hooks:
	cd "$(PROJECT_DIR)" && chmod +x .githooks/pre-commit .githooks/pre-push && git config core.hooksPath .githooks
	@echo "✅ Git hooks configured (.githooks/)"

# ------------------------------------------------------------------
# Clean
# ------------------------------------------------------------------
clean:
	@echo "🧹 Cleaning build artifacts..."
	cd "$(PROJECT_DIR)" && rm -rf zig-out .zig-cache
	@echo "✅ Clean complete"

# ------------------------------------------------------------------
# Release bundle — self-contained tarball (no brew/zig needed at runtime)
# ------------------------------------------------------------------
bundle: build
	@echo "📦 Creating self-contained release bundle..."
	bash "$(PROJECT_DIR)/scripts/make_bundle.sh"

# ------------------------------------------------------------------
# Verification
# ------------------------------------------------------------------
verify: build
	@echo ""
	@echo "🔍 Running DeepSeek V4 & Metal kernel verification suite..."
	bash "$(PROJECT_DIR)/scripts/run_kernel_tests.sh"
	bash "$(PROJECT_DIR)/scripts/run_mla_attention_test.sh"

# ------------------------------------------------------------------
# Release natural-stop smoke matrix (5 flagship native models)
# ------------------------------------------------------------------
release-smoke: build
	@echo ""
	@echo "🔥 Running release natural-stop smoke matrix..."
	python3 "$(PROJECT_DIR)/scripts/verify_release_smoke.py" --bin "$(CLI)"

# ------------------------------------------------------------------
# Full benchmark (build + unit tests + perf + e2e + report)
# ------------------------------------------------------------------
benchmark: build
	@echo ""
	@echo "⚡ Running full benchmark suite..."
	bash "$(PROJECT_DIR)/scripts/run_benchmark.sh" "$(MODEL_PATH)"

# ------------------------------------------------------------------
# Upload benchmark results to benchmark-results branch
# ------------------------------------------------------------------
upload-benchmark: benchmark
	@echo ""
	@echo "🚀 Uploading benchmark results..."
	python3 "$(PROJECT_DIR)/scripts/upload_benchmark.py"

# ------------------------------------------------------------------
# Setup benchmark-results branch (run once per clone)
# ------------------------------------------------------------------
setup-benchmark-branch:
	@echo "🔧 Setting up benchmark-results branch..."
	@git branch benchmark-results 2>/dev/null || true
	@echo "Done. Run 'make upload-benchmark' after running 'make benchmark'."

# ------------------------------------------------------------------
# Full check — everything (local only)
# ------------------------------------------------------------------
check: build test verify benchmark
	@echo ""
	@echo "═══════════════════════════════════════════════════════════════"
	@echo "✅ ALL CHECKS PASSED"
	@echo "═══════════════════════════════════════════════════════════════"
	@echo ""
	@echo "Completed:"
	@echo "  • Zig unit tests"
	@echo "  • DeepSeek V4 verification (chat template + greedy correctness)"
	@echo "  • Full benchmark suite (perf + 7-prompt e2e + report)"
	@echo ""
	@echo "To upload results to dashboard: make upload-benchmark"
