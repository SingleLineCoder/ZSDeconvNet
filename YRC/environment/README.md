# Windows runtime

Run from the repository root in PowerShell. Conda creates a dedicated local
environment with Python 3.9.7 and installs the pinned upstream-compatible wheels.

```powershell
powershell -ExecutionPolicy Bypass -File YRC/environment/setup.ps1
```

If Conda is unavailable on PATH, pass its full location with `-Conda`. A local
TensorFlow wheel can be passed with `-TensorFlowWheel`. The setup script verifies
its SHA-256 against the PyPI Windows CPython 3.9 release.
Keep MATLAB R2026b with Image Processing Toolbox and Statistics and Machine
Learning Toolbox available as `matlab` on PATH.

For CPU runs, the TensorFlow GPU wheel works without the optional CUDA
libraries. The absence of CUDA DLLs can appear as TensorFlow warnings.

For NVIDIA GPU runs, the [upstream instructions](../../Python_MATLAB_Codes/ReadMe.md)
describe the CUDA 11.3.1 and cuDNN 8.2.1 packages. The [TensorFlow Windows
build table](https://www.tensorflow.org/install/source_windows#gpu) lists
CUDA 11.2 and cuDNN 8.1 for TensorFlow 2.5.0. Add the compatible CUDA
libraries to the dedicated environment, then use an activated environment
so its DLL directory is on PATH. Confirm the actual TensorFlow device
before starting a training run.

```powershell
conda install --prefix .conda --override-channels -c conda-forge -c anaconda cudatoolkit=11.3.1 cudnn=8.2.1 python=3.9.7 pip=24.3.1
conda run --prefix .conda python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```
