# Homebrew formula for dmlx (self-contained binary release).
#
# This file belongs in a Homebrew tap repository, e.g.
#   github.com/zouyee/homebrew-tap/Formula/dmlx.rb
# Users then install with:
#   brew install zouyee/tap/dmlx
#
# The release tarball ships a self-contained Zero-MLX Apple Silicon binary
# (only Apple system frameworks; no mlx-c or external dylib dependency).
# Update `url` and `sha256` per release (the release workflow emits
# dmlx-<tag>-macos-arm64.tar.gz{,.sha256}).
class Dmlx < Formula
  desc "Zig inference runtime for Apple Silicon with speculative decoding"
  homepage "https://github.com/zouyee/dmlx"
  url "https://github.com/zouyee/dmlx/releases/download/v0.0.16/dmlx-v0.0.16-macos-arm64.tar.gz"
  sha256 "7a7fa0c2e75216d96cbbd7a583590cba08b95051cea5f660dfd5e4830899ba50"
  license "Apache-2.0"

  depends_on arch: :arm64
  depends_on :macos

  def install
    # Homebrew strips the tarball's top-level dmlx/ directory, so the build
    # cwd contains bin/ (and optional lib/ for legacy MLX-compat bundles).
    libexec.install "bin"
    libexec.install "lib" if File.directory?("lib")
    (bin/"dmlx").write <<~EOS
      #!/bin/bash
      exec "#{libexec}/bin/dmlx" "$@"
    EOS
  end

  def caveats
    <<~EOS
      dmlx is ad-hoc signed. If Gatekeeper blocks it, run:
        xattr -dr com.apple.quarantine #{libexec}
      Models are not included; point --model at a local checkpoint.
    EOS
  end

  test do
    assert_match "dmlx", shell_output("#{bin}/dmlx version")
  end
end
