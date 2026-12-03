"""Prepare label-free full inputs while the generator is running the development controls."""
import time
from concurrent.futures import ThreadPoolExecutor
from air_followthrough import rows_ready
from air_next_stage import call
def main():
    while not all(rows_ready(t,"full") for t in ("cceval","repoapi")):time.sleep(15)
    with ThreadPoolExecutor(2) as pool:
        native=pool.submit(call,"full_native_preparation","air_native.py","full")
        call("full_compact_preparation","air_compact.py","full","--pack-only")
        for tag in ("repoapi","cceval"):call(f"full_equal_preparation_{tag}","air_equal_compact.py","full",tag)
        native.result()
if __name__=="__main__":main()
