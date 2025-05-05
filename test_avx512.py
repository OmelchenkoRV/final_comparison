# test_avx512.py
try:
    import bruteforce_avx512

    print("AVX-512 extension successfully imported!")
except ImportError as e:
    print(f"Failed to import AVX-512 extension: {e}")
