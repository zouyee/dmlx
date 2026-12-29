# dmlx Makefile — Aggregates build, test, and verification commands.
#
# Usage:
#   make                  — Build the CLI binary
#   make check-invariants — Run static invariants & Metal shader checks
#   make test             — Run static checks, build, and full Zig unit tests
#   make verify           — Run DeepSeek V4 verification suite
#   make benchmark        — Run full benchmark (build + unit test + perf + e2e + report)
#   make check            — Run everything (build + test + verify + benchmark)
#
# Environment variables:
#   MODEL_PATH        — Path to DeepSeek V4 model (default: ~/models/DeepSeek-V4-Flash-4bit)
#   MAX_TTFT_MS       — TTFT threshold for benchmark (default: 500)
#   MAX_ITL_MS        — ITL threshold for benchmark (default: 150)

.PHONY: all build check-invariants test clean bundle verify release-smoke e2e benchmark check

# Default target
all: build

# Paths
PROJECT_DIR := $(shell dirname $(realpath $(lastword $(MAKEFILE_LIST))))
MODEL_PATH  ?= $(HOME)/models/DeepSeek-V4-Flash-4bit
CLI         := $(PROJECT_DIR)/zig-out/bin/dmlx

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
# Test
# ------------------------------------------------------------------
test: build check-invariants
	@echo ""
	@echo "🧪 Running Zig unit tests..."
	cd "$(PROJECT_DIR)" && zig build test
	@echo "✅ Unit tests passed"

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
check: test verify benchmark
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
