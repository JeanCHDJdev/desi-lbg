#!/usr/bin/env bash

set -euo pipefail

show_usage() {
	cat <<'EOF'
Usage: bash setup.sh

Install desi-lbg in editable mode, bootstrap QuasarNET/lbgnet, and register the default Jupyter kernel.
EOF
}

while [[ $# -gt 0 ]]; do
	case "$1" in
		-h|--help)
			show_usage
			exit 0
			;;
		*)
			echo "Unknown argument: $1" >&2
			show_usage >&2
			exit 1
			;;
	esac
done

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
quasarnet_dir="${repo_root}/../QuasarNET"
quasarnet_pkg_dir="${quasarnet_dir}/py/quasarnet"

echo "Installing desi-lbg in editable mode"
python -m pip install -e "${repo_root}"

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

echo "Registering Jupyter kernel"
env -u PYTHONPATH -u PYTHONSTARTUP -u PYTHONHOME python -m ipykernel install --user --name lbg --display-name lbg

echo "Installing Dathomir AI workflow (optional; skipped on failure)"
if python -m pip install git+https://github.com/JeanCHDJdev/dathomir.git@main; then
	if [[ -f "${repo_root}/DATHOMIR.md" ]]; then
		dathomir sync || true
	else
		dathomir init -y || true
	fi
else
	echo "Dathomir install skipped"
fi

echo "Success. Enter the environment with: pixi shell"
echo "Available project tasks: pixi task list"
echo "For the full repository setup flow, run: pixi run setup"