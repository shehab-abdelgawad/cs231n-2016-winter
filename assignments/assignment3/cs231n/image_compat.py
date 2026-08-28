"""Drop-in replacements for the ``scipy.misc`` image helpers this course was
written against.

``scipy.misc.imread`` and ``scipy.misc.imresize`` were deprecated in SciPy 1.0
and removed in 1.3, so the original ``from scipy.misc import imread, imresize``
no longer works. These wrappers keep the old call signatures -- crucially
``imresize`` still takes its size as ``(height, width)``, whereas the Pillow
call underneath takes ``(width, height)``.
"""
import numpy as np
from PIL import Image

_INTERP = {
    'nearest': Image.NEAREST,
    'lanczos': Image.LANCZOS,
    'bilinear': Image.BILINEAR,
    'bicubic': Image.BICUBIC,
    'cubic': Image.BICUBIC,
}


def imread(name, flatten=False, mode=None):
  """Read an image from a path (or file object) into a numpy array.

  Returns uint8 of shape (H, W, 3) for RGB images and (H, W) for grayscale,
  matching what the assignment code expects.
  """
  im = Image.open(name)
  if flatten:
    im = im.convert('F')
  elif mode is not None:
    im = im.convert(mode)
  return np.array(im)


def imresize(arr, size, interp='bilinear'):
  """Resize an image array.

  ``size`` is a ``(height, width)`` tuple, as in the original
  ``scipy.misc.imresize``. Pillow's ``resize`` wants ``(width, height)``, so
  the axes are swapped here -- getting this backwards silently produces a
  transposed image rather than an error.
  """
  im = Image.fromarray(np.clip(np.asarray(arr), 0, 255).astype(np.uint8))
  if isinstance(size, (tuple, list)):
    height, width = size[0], size[1]
  elif isinstance(size, int):          # percentage of the original size
    width = int(im.width * size / 100.0)
    height = int(im.height * size / 100.0)
  else:                                 # fraction of the original size
    width = int(im.width * size)
    height = int(im.height * size)
  return np.array(im.resize((width, height), _INTERP[interp]))
