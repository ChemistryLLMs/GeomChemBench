#!/bin/bash
# The two Python environments of the tool-use runs (scripts/tool_harness.py).
# Each is a standalone CPython tree that the jail mounts read-only at
# /opt/python, and the only Python the model's code can reach:
#
#   ~/tool_envs/bare    CPython 3.12, standard library only (site-packages emptied,
#                       pip removed)
#   ~/tool_envs/rdkit   the same CPython with rdkit==2026.03.5 -- the version that
#                       computed the answer key -- and the numpy and Pillow it needs
#
# Standalone trees, not venvs: a venv's python is a link into a base
# installation elsewhere in $HOME, which the jail hides. A python-build-standalone
# tree (what `uv python install` fetches) finds its standard library relative
# to its own binary, so it runs from wherever it is mounted. Both are copies of
# the same build, so the two conditions differ in site-packages only.
#
# Removed from both, identically: tkinter, IDLE and turtle (a GUI, in a jail
# without a display, whose Tcl/Tk libraries do not resolve) and crypt
# (deprecated, removed in 3.13; it links libcrypt.so.1, which Rocky 9 lacks
# without libxcrypt-compat). The jail check fails on any library ldd cannot
# find, and these would trip it for modules no task needs.
#
# Run once on the login node (it needs the internet for uv and the wheels):
#   bash cluster/setup_tool_envs.sh
#   ALLOW_MISSING=libXrender.so.1,libXext.so.6 bash cluster/setup_tool_envs.sh
# ALLOW_MISSING names libraries the environment may lack on this node -- RDKit's
# drawing code links X11 client libraries a headless node may not have, and no
# task draws. Pass the same list to the jobs (submit_tools_qwen35.sh exports it);
# it is part of the cache key.
#
# Each tree is then checked through the jail itself (tool_harness.py probe):
# `import rdkit` must fail in bare and give 2026.03.5 in rdkit, where canonical
# SMILES, Gasteiger charges, CIP labels and tautomer enumeration must come out
# right; numpy must be absent from bare; $HOME and /tmp empty; nothing writable
# outside /tmp and $HOME (/dev/shm included); the repository, ~/models and other users' homes
# invisible; no other Python, no shell; the network closed. Only a tree that
# passes replaces the old one. Every job runs the same probe again on its
# compute node before loading the weights.
#
# bwrap: the jail needs bubblewrap and unprivileged user namespaces. If `bwrap`
# is not on PATH, point TOOL_HARNESS_BWRAP at a binary (it must also exist on
# the compute nodes) or ask support to install it.
set -euo pipefail
cd "$(dirname "$0")/.."
DEST=${TOOL_ENVS:-$HOME/tool_envs}
PYVER=${PYVER:-3.12}
RDKIT_VERSION=2026.03.5
PY=${BENCH_PY:-$HOME/bench312/bin/python}
[ -x "$PY" ] || PY=python3
ALLOW_MISSING=${ALLOW_MISSING:-}

BWRAP=${TOOL_HARNESS_BWRAP:-$(command -v bwrap || true)}
if [ -z "$BWRAP" ]; then
  echo "bubblewrap (bwrap) not found: install it or set TOOL_HARNESS_BWRAP"
  exit 1
fi
# The cheapest test that a sandbox can be built here at all (this one binds
# everything; the jail itself binds almost nothing).
"$BWRAP" --unshare-all --die-with-parent --ro-bind / / true \
  || { echo "$BWRAP cannot create a sandbox (no user namespaces?)"; exit 1; }

UV=$(command -v uv || echo "$HOME/.local/bin/uv")
if [ ! -x "$UV" ]; then
  # UV_NO_MODIFY_PATH: the account is shared, its shell rc files are not ours.
  curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
  UV=$HOME/.local/bin/uv
fi

# A uv-managed (python-build-standalone) interpreter, never a venv or the
# system Python; run from / so that no project venv is picked up.
"$UV" python install "$PYVER"
BASE=$(cd / && "$UV" python find --managed-python --system "$PYVER")
PREFIX=$(dirname "$(dirname "$(readlink -f "$BASE")")")
SITE=lib/python$PYVER/site-packages
echo "Base interpreter: $PREFIX ($("$BASE" -V))"
mkdir -p "$DEST"

make_tree() {  # $1 = name: a copy of the base with empty site-packages
  local tree="$DEST/$1.new" lib="$DEST/$1.new/lib/python$PYVER"
  rm -rf "${DEST:?}/$1.new"
  cp -a "$PREFIX" "$tree"
  rm -rf "${tree:?}/$SITE"/* "$tree"/bin/pip* "$tree"/bin/idle*
  rm -rf "$lib/tkinter" "$lib/idlelib" "$lib/turtledemo" "$lib/turtle.py" "$lib/crypt.py" \
         "$lib"/lib-dynload/_tkinter*.so "$lib"/lib-dynload/_crypt*.so \
         "$tree"/lib/libtcl* "$tree"/lib/libtk* "$tree"/lib/tcl* "$tree"/lib/tk* \
         "$tree"/lib/itcl* "$tree"/lib/thread* "$tree"/lib/tdbc*
  # uv marks its interpreters externally managed; this copy is ours to fill.
  rm -f "$lib/EXTERNALLY-MANAGED"
}

make_tree bare
make_tree rdkit
# Copies, not hard links into uv's cache, so a cache clean cannot touch them;
# compiled once here, because the jail mounts the tree read-only.
"$UV" pip install --python "$DEST/rdkit.new/bin/python3" --break-system-packages \
    --link-mode=copy --compile-bytecode "rdkit==$RDKIT_VERSION"
"$UV" pip freeze --python "$DEST/rdkit.new/bin/python3" > "$DEST/rdkit.new/FROZEN.txt"
echo "rdkit: $(tr '\n' ' ' < "$DEST/rdkit.new/FROZEN.txt")"

for name in bare rdkit; do
  echo "=== Sandbox check: $name ==="
  TOOL_HARNESS_BWRAP=$BWRAP "$PY" scripts/tool_harness.py probe \
      --python-env "$DEST/$name.new" --expect "$name" --allow-missing "$ALLOW_MISSING" \
      | tail -n 25 \
    || { echo "$name: check failed — the old environment is kept"; exit 1; }
done

for name in bare rdkit; do
  rm -rf "${DEST:?}/$name"
  mv "$DEST/$name.new" "$DEST/$name"
done
echo "Done: $DEST/bare, $DEST/rdkit"
