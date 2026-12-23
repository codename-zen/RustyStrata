#!/bin/sh
# Installs the newest RustyStrata release for Linux x86_64 into ~/.local/bin (or $RUSTYSTRATA_DIR):
#   curl -fsSL https://raw.githubusercontent.com/codename-zen/RustyStrata/main/install.sh | sh
# Later updates: rustystrata update
set -eu

[ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ] || {
    echo "error: release binaries are for Linux and Windows x86_64; build from source on $(uname -s) $(uname -m):" >&2
    echo "  https://github.com/codename-zen/RustyStrata#install" >&2
    exit 1
}
dir=${RUSTYSTRATA_DIR:-$HOME/.local/bin}
latest=https://api.github.com/repos/codename-zen/RustyStrata/releases/latest
url=https://github.com/codename-zen/RustyStrata/releases/latest/download/rustystrata-linux-x86_64
# GitHub answers 404 while there is no release.
if command -v curl >/dev/null; then
    status=$(curl -sIL -o /dev/null -w '%{http_code}' "$latest") || true
else
    status=$(wget -S --spider "$latest" 2>&1 | awk '/^ *HTTP\//{s=$2} END{print s}')
fi
if [ "$status" = 404 ]; then
    echo "RustyStrata has no release files yet. Nothing was installed. Build it from source:" >&2
    echo "  https://github.com/codename-zen/RustyStrata#install" >&2
    exit 1
fi
mkdir -p "$dir"
echo "downloading $url"
if command -v curl >/dev/null; then
    curl -fL --progress-bar -o "$dir/rustystrata.new" "$url"
else
    wget -q --show-progress -O "$dir/rustystrata.new" "$url"
fi
chmod 755 "$dir/rustystrata.new"
mv -f "$dir/rustystrata.new" "$dir/rustystrata"
echo "installed $("$dir/rustystrata" --version) to $dir/rustystrata"
case ":$PATH:" in
    *":$dir:"*) ;;
    *) echo "note: $dir is not in PATH; add it (for bash: echo 'export PATH=\"$dir:\$PATH\"' >> ~/.bashrc) or run $dir/rustystrata" ;;
esac
echo
echo "Start:  rustystrata serve --gpu --open   (chat page in the browser; it downloads models)"
echo "   or:  rustystrata interface            (a few questions in the terminal)"
echo "Update: rustystrata update"
