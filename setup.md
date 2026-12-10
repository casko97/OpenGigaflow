# Setup instructions

Workstation `soro-casko`: GTX 1080 Ti (sm_61), CUDA 11.8 toolkit at `/usr/local/cuda-11.8`, system GCC 13.

1. Create venv: `uv venv opengigaflow.venv --python 3.11`
2. Activate venv: `source opengigaflow.venv/bin/activate`
3. Point the build at CUDA 11.8 and make nvcc use GCC 11 (CUDA 11.8 rejects GCC > 11):
   ```bash
   export CUDA_HOME=/usr/local/cuda-11.8
   export NVCC_PREPEND_FLAGS='-ccbin /usr/bin/g++-11'
   ```
4. Install deps. (torch built for CUDA 11.8; the default cu13x wheels have no sm_61 kernels):
   ```bash
   uv pip install "setuptools<81" numpy ninja
   uv pip install "torch==2.7.1" --index-url https://download.pytorch.org/whl/cu118
   ```
5. Install repo dependencies, building against the venv's torch:
   `uv pip install --no-build-isolation -e ".[test]"`
6. Build C extensions: `python setup.py build_ext --inplace --force`
7. Install cuda bindings matching CUDA 11.8: `uv pip install "cuda-python==11.8.*"`
8. Run the tests: `make test PYTHON=opengigaflow.venv/bin/python`

Short local test run for a machine without CUDA:

```bash
opengigaflow train train.data_dir=experiments/local_smoke \
    train.device=cpu vec.backend=Serial vec.num_envs=2 vec.batch_size=2 env.num_agents=64 \
    train.total_timesteps=8192 train.batch_size=2048 train.minibatch_size=1024 train.bptt_horizon=16
```
