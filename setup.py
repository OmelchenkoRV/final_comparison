# setup.py
from setuptools import setup, Extension
import numpy
import os
import platform

# Check if on Windows
is_windows = platform.system() == 'Windows'

# Compile flags for AVX-512
if is_windows:
    extra_compile_args = [
        '/O2',
        '/arch:AVX512',
        '/openmp',
        '/D_USE_MATH_DEFINES'
    ]
    extra_link_args = []
else:
    extra_compile_args = [
        '-O3',
        '-march=native',
        '-mavx512f',
        '-mavx512dq',
        '-mavx512cd',
        '-mavx512bw',
        '-mavx512vl',
        '-ffast-math',
        '-fopenmp'
    ]
    extra_link_args = ['-fopenmp']

bruteforce_avx512 = Extension(
    'bruteforce_avx512',
    sources=['app/services/brute_force_avx512.c'],
    include_dirs=[numpy.get_include()],
    extra_compile_args=extra_compile_args,
    extra_link_args=extra_link_args
)

setup(
    name='bruteforce_avx512',
    version='1.0',
    description='AVX-512 optimized brute force algorithm',
    ext_modules=[bruteforce_avx512]
)