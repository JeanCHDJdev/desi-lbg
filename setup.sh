#!/usr/bin/env bash

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
quasarnet_dir="${repo_root}/../QuasarNET"
quasarnet_pkg_dir="${quasarnet_dir}/py/quasarnet"

if [[ ! -d "${quasarnet_dir}" ]]; then
	echo "Cloning QuasarNET into ${quasarnet_dir}"
	git clone https://github.com/ngbusca/QuasarNET.git "${quasarnet_dir}"
else
	echo "Using existing QuasarNET checkout at ${quasarnet_dir}"
fi

if [[ ! -d "${quasarnet_pkg_dir}" ]]; then
	echo "Expected QuasarNET package directory is missing: ${quasarnet_pkg_dir}" >&2
	exit 1
fi

echo "Copying lbgnet modules into QuasarNET"
cp -v "${repo_root}/lbgnet"/*.py "${quasarnet_pkg_dir}/"

echo "Installing QuasarNET in editable mode"
python -m pip install -e "${quasarnet_dir}"

echo "Success. Enter the environment with: pixi shell"
echo "Available project tasks: pixi task list"
echo "To register a Jupyter kernel, run: pixi run install-kernel"