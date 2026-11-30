# Install locally

Use Python 3.11 and run this from the project's directory.

```sh
uv sync --frozen --group cloud
```

On macOS, the LightGBM wheel needs LLVM OpenMP. Install it with `brew install libomp` if it's missing. On Linux, use the OpenMP runtime provided by your distribution. `uv` installs the Python packages, so this system library is a separate step. See the [LightGBM installation guide](https://lightgbm.readthedocs.io/en/latest/Installation-Guide.html).

Run the prediction example in the project’s [README](../README.md). The notebook reads the committed aggregate reports. To refresh its outputs locally, keep the project directory as your working directory and run:

```sh
.venv/bin/jupyter-execute --inplace research/activation_cloud_research.ipynb
```

The `--inplace` flag rewrites the notebook with the new outputs. For an editor or a Jupyter server, select this project’s Python environment as the kernel.
