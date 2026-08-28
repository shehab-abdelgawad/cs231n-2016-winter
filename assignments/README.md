# CS231n (Winter 2016) assignments — Python 3.11 port

The original assignment code targets Python 2.7 with the 2016 scientific stack
(numpy 1.10, scipy 0.16, Cython 0.23). Python 2 is end-of-life and those pinned
versions no longer build against a modern toolchain, so the code here has been
ported to **Python 3.11** and the environment is managed with **[uv]**.

[uv]: https://docs.astral.sh/uv/

## Setup

One shared environment covers all three assignments:

```bash
cd assignments
uv sync
```

That creates `.venv` from `pyproject.toml` / `uv.lock`, pinned to Python 3.11.

### Run the notebooks

```bash
cd assignment1          # or assignment2 / assignment3
uv run jupyter lab
```

> **Always run from inside the assignment directory.** Each assignment ships its
> own `cs231n` package, and they are *different* packages that share a name —
> they are imported from the working directory, never installed. The dataset
> paths in the code are relative to the assignment directory too (e.g.
> `cs231n/datasets/cifar-10-batches-py`). Running from anywhere else will import
> the wrong `cs231n` or fail to find the data.

### Compile the Cython extension (assignments 2 and 3)

The fast conv/pool layers need a compiled extension:

```bash
cd assignment2/cs231n   # or assignment3/cs231n
uv run python setup.py build_ext --inplace
```

### Download the data

```bash
assignment1/cs231n/datasets/get_datasets.sh          # CIFAR-10  (~170 MB)
assignment2/cs231n/datasets/get_datasets.sh          # CIFAR-10  (~170 MB)
assignment3/cs231n/datasets/get_coco_captioning.sh   # COCO captions
assignment3/cs231n/datasets/get_pretrained_model.sh  # pretrained CNN
assignment3/cs231n/datasets/get_tiny_imagenet_a.sh   # TinyImageNet-100-A
```

All five source URLs were still live as of August 2026. The scripts are
idempotent — they skip the download if the data is already there.

## Verifying the port

Each assignment has a `verify_port.py` that numerically checks the code the
course ships *complete* (the parts the port could have silently broken). The
layer implementations themselves are TODO stubs for you to fill in, so they are
deliberately not covered.

```bash
cd assignment1 && uv run python verify_port.py
cd assignment2 && uv run python verify_port.py
cd assignment3 && uv run python verify_port.py
```

Assignments 2 and 3 check the fast conv and pooling layers against a naive
reference implementation and against numerical gradients, plus the image
helpers. Assignment 1 checks the HOG/colour feature extractors, the gradient
checker, and the visualisation helper. Assignment 3 additionally checks
`temporal_softmax_loss` (analytic vs numerical gradient, and the loss scale) and
`decode_captions`.

Separately verified outside `verify_port.py`, because they need fixtures rather
than assertions:

- **All 13 notebooks** parse under `nbformat` (v4.0, valid) and their setup cell
  — imports plus `%matplotlib inline` / `%load_ext autoreload` — executes in a
  real Jupyter kernel.
- **`load_CIFAR_batch`** round-trips a hand-built Python-2-format pickle, which
  is what the `encoding='latin1'` fix exists for.
- **`load_coco_data`** loads a synthetic HDF5 fixture under h5py 3.x, and the
  vocabulary stays `str` (h5py 3 returns `bytes` for variable-length string
  *datasets*, but the group keys here are names and the vocab comes from JSON).
- **`image_from_url`** fetches from a local HTTP server, and both error branches
  fire — this is what the `HTTPError`-before-`URLError` reordering was for.
- **`blur_image` / `preprocess_image` / `deprocess_image`** run on plain arrays:
  all three `mean` modes round-trip exactly, both the 3-D and 4-D input paths
  work, and `renorm=True` spans 0–255.

### Not verified

`cs231n/classifiers/pretrained_cnn.py` (`PretrainedCNN`) is the one ported
module never executed, because it needs the real pretrained weights file. It
reads the HDF5 weights with `for k, v in f.items()`; the keys are dataset names,
which h5py 3 still returns as `str`, so it *should* be fine — but treat the
first run of `ImageGradients.ipynb` / `ImageGeneration.ipynb` as the actual
test.

## What the port changed

**Environment**
- `pyproject.toml` + `uv.lock` replace the three `requirements.txt` files, which
  now just point here. `.python-version` pins 3.11.
- numpy 2.x is used unpinned — the code contained none of the aliases numpy 2
  removed (`np.float`, `np.int`, `np.NaN`, …).

**Mechanical Python 3 conversion** (applied with `2to3`, AST-based)
- `print` statements → `print()` functions
- `xrange` → `range`; `dict.iteritems()` → `.items()`
- `import cPickle as pickle` → `import pickle`
- `urllib2` → `urllib.request` / `urllib.error`

**Behavioural fixes that Python 3 would otherwise get silently wrong**
- **CIFAR-10 unpickling.** The dataset files were written by Python 2, where
  numpy stored its raw buffer as a `str`. Plain `pickle.load(f)` raises
  `UnicodeDecodeError: 'ascii' codec can't decode byte 0x80`, so all three
  `data_utils.py` now pass `encoding='latin1'`. The same fix is applied to
  `load_models()`, which reads Python-2-pickled model files.
- **Integer division.** `/` became true division in Python 3, so every place a
  quotient feeds a shape, index, count, or slice bound was changed to `//`:
  `im2col.py`, `fast_layers.py` (output sizes and the pooling `reshape`),
  `im2col_cython.pyx`, `solver.py` / `captioning_solver.py` (`num_batches`,
  `iterations_per_epoch`), `cnn.py` (conv `pad`), `pretrained_cnn.py`
  (`cur_size`), `features.py` (the `[cx//2::cx]` slice), `neural_net.py`, and
  the `kitten[:, d//2:-d//2]` crop in `ConvolutionalNetworks.ipynb`.
  Divisions that are genuinely real-valued — losses divided by `N`, gradient
  checks, normalisation, HOG orientation bin edges — were deliberately left as
  `/`.
- **`scipy.misc.imread` / `imresize` were removed from SciPy.** Replaced by
  `cs231n/image_compat.py`, which keeps the original signatures. This matters
  for `imresize`: it took its size as `(height, width)`, while Pillow's
  `resize` takes `(width, height)`. Getting that backwards transposes the image
  instead of raising, so the swap lives in one place and is covered by a test.

**Cython**
- `setup.py` moved from `distutils` (deprecated, gone in 3.12) to `setuptools`,
  and cythonizes with `language_level='3'`. Builds clean under Cython 3.3 and
  numpy 2.

**Notebooks**
- All 13 notebooks converted (111 code cells): print statements, `xrange`,
  `iteritems`, and the `scipy.misc` imports. `%`/`!` magics were masked during
  parsing and restored, and the kernelspec moved from `python2` to `python3`.

**One pre-existing bug**, unrelated to the port: `max_pool_forward_im2col` in
`fast_layers.py` called `im2col(...)`, which was never defined — `im2col.py`
only ever defined `im2col_indices`. It raised `NameError` in the 2016 code too;
it just isn't reached by the default 2×2 pooling. Now fixed in assignments 2
and 3.

## Leftover macOS cruft

`frameworkpython` and `start_ipython_osx.sh` in each assignment are 2016-era
macOS helpers (`frameworkpython` hardcodes `PYVER=2.7`). They are dead weight
outside macOS but have been left in place rather than deleted.
