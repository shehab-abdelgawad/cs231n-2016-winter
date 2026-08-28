from setuptools import Extension, setup
from Cython.Build import cythonize
import numpy

extensions = [
  Extension('im2col_cython', ['im2col_cython.pyx'],
            include_dirs=[numpy.get_include()],
            # Silence the deprecated-NumPy-API warning from the `cimport numpy`
            # buffer syntax used in im2col_cython.pyx.
            define_macros=[('NPY_NO_DEPRECATED_API', 'NPY_1_7_API_VERSION')],
  ),
]

setup(
    ext_modules=cythonize(extensions, language_level='3'),
)
