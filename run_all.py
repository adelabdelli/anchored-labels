"""Repeats everything except the training of the networks, then compares the results with the numbers in the paper."""
import subprocess, sys, time

for step in ("download_data.py", "check_theory.py", "sample_size.py", "analyse_radiologists.py", "simulate_readers.py", "analyse_experiment.py", "make_figures.py", "check_paper.py"):
    print(f"\n===== {step}", flush=True)
    t = time.time()
    subprocess.run([sys.executable, step], check=True)
    print(f"({time.time() - t:.0f} s)", flush=True)
