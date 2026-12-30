#!/bin/bash
# Starts the Spatial Transcriptomics Visualizer (Linux). Double-click
# "Start Spatial Visualizer (Linux).desktop" next to it, or run this file in a terminal.
#
# Runs the copy of the app in this folder. uv provides a private Python + packages -
# nothing is installed system-wide and no admin rights are needed. --frozen installs
# exactly the versions in uv.lock, so every computer gets the same environment.
#
# Each start also puts "Spatial Visualizer" in the applications menu (a launcher in
# ~/.local/share/applications pointing at this folder), so it can be started from there too.

PYTHON_VERSION="3.13"

HERE="$(cd "$(dirname "$0")" && pwd)"
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
# Saved colors/fields/regions are kept in this folder's cache/.
export SPATIAL_VISUALIZER_CACHE_DIR="$HERE/cache"

fail() {
    echo
    echo "Something went wrong (see the messages above)."
    read -n 1 -s -r -p "Press any key to close this window..."
    exit 1
}

# The applications-menu entry, with this folder's full path (a .desktop file can't use a
# relative one). Rewritten on every start, so it follows the folder if it's moved.
add_menu_entry() {
    local apps="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
    mkdir -p "$apps" 2>/dev/null || return
    local script="$HERE/Start Spatial Visualizer (Linux).sh"
    # Exec quoting (Desktop Entry spec): the path in double quotes, with \ " ` $ escaped,
    # each backslash then doubled for the file; % doubled.
    local quoted
    quoted=$(printf '%s' "$script" | sed -e 's/\\/\\\\\\\\/g' -e 's/["`$]/\\\\&/g' -e 's/%/%%/g')
    cat > "$apps/spatial-visualizer.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Spatial Visualizer
Comment=Spatial transcriptomics and single-cell viewer
Exec="$quoted"
Path=$HERE
Terminal=true
Categories=Science;Biology;
EOF
}

# Release zips bring their own uv (uv/linux-x64 or uv/linux-arm64); otherwise use or install one.
case "$(uname -m)" in
    aarch64|arm64) UV="$HERE/uv/linux-arm64/uv" ;;
    *) UV="$HERE/uv/linux-x64/uv" ;;
esac
if [ ! -x "$UV" ]; then
    UV=uv
    if ! command -v uv >/dev/null 2>&1; then
        echo "First-time setup: installing uv (the tool that runs the app)..."
        curl -LsSf https://astral.sh/uv/install.sh | sh || fail
        export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    fi
fi

add_menu_entry

echo "Starting the Spatial Transcriptomics Visualizer."
echo "The first launch downloads everything it needs and can take a few minutes."
echo "The app opens in your browser. Closing the browser tab stops it (after about 30 s)."
if ! command -v zenity >/dev/null 2>&1; then
    echo "(Install zenity for the Browse... buttons, e.g. sudo apt install zenity;"
    echo " without it, type or paste file paths.)"
fi
echo

echo "Using the version in this folder."
"$UV" run --frozen --managed-python --python "$PYTHON_VERSION" \
    --project "$HERE" spatial-visualizer || fail
