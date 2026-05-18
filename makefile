.PHONY: install install-kernel format format-check

ENV_NAME = lbg
ENV_FILE = environment.yaml
DIRECTORY = .
PYTHON_VERSION = 3.10

# installation
install:
	@echo "Checking for existing Conda environment: $(ENV_NAME)"
	@if conda info --envs | grep -q "^$(ENV_NAME)[[:space:]]"; then \
		echo "Removing existing Conda environment: $(ENV_NAME)"; \
		conda remove -y --name $(ENV_NAME) --all; \
	fi

	@echo "Creating Conda environment from $(ENV_FILE)"
	conda env create -n $(ENV_NAME) -f $(ENV_FILE)

	@echo "Installing current package in editable mode with [dev] extras"
	conda run -n $(ENV_NAME) python -m pip install -e .[dev]

	@echo "Installing QuasarNET package with LBG tools."
	@if [ ! -d "../QuasarNET" ]; then \
		cd .. && git clone https://github.com/ngbusca/QuasarNET.git; \
	fi
	@cp -v ./lbgnet/*.py ../QuasarNET/py/quasarnet/
	conda run -n $(ENV_NAME) python -m pip install -e ../QuasarNET

	@echo "Success. To activate the environment, run: conda activate $(ENV_NAME)"
	@echo "Optional notebook kernel registration: make install-kernel"

install-kernel:
	@echo "Registering Jupyter kernel: $(ENV_NAME)"
	@env -u PYTHONPATH -u PYTHONSTARTUP -u PYTHONHOME \
		conda run -n $(ENV_NAME) python -m ipykernel install --user --name $(ENV_NAME) --display-name $(ENV_NAME)

# format
format:
	black $(DIRECTORY)

format-check:
	black --check $(DIRECTORY)