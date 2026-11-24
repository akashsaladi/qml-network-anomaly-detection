"""
run_all.py - One command to reproduce the whole project.

    python src/run_all.py            # everything (about 45-60 minutes on a laptop)
    python src/run_all.py --quick    # only verification + figures from existing results

Steps: 1) verify simulator vs Qiskit  2) run all experiments  3) draw figures/tables
"""
import os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))


def step(title, script, *args):
    print(f"\n=== {title} ===", flush=True)
    t = time.time()
    subprocess.run([sys.executable, os.path.join(HERE, script), *args], check=True)
    print(f"--- done in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    step("1/3  Verify the simulator against Qiskit and Qiskit Aer", "verify_qiskit.py")
    if not quick:
        step("2/3  Run all experiments (E1-E4)", "experiments.py")
        step("2/3  Fusion with every classical partner", "e5_fusion_partners.py")
    step("3/3  Draw figures and LaTeX tables", "figures.py")
    print("\nAll done. Results are in the 'results' folder.")
