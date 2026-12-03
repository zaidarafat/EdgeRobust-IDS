# EdgeRobust-IDS replication run on NF-CSE-CIC-IDS2018-v2 on Kaggle (CPU notebook, Internet off is fine).
# Inputs: the private datasets edgerobust-data and edgerobust-code
# (Kaggle may unpack the zip and the .gz on upload; both forms are handled).
import glob, os, shutil, subprocess, sys, time, zipfile
print(*sorted(glob.glob("/kaggle/input/**/*", recursive=True)), sep="\n")
data = [p for p in glob.glob("/kaggle/input/**/nf_cse_cic_ids2018_v2_unique*", recursive=True) if os.path.isfile(p)]
os.makedirs("/kaggle/working/code", exist_ok=True)
zips = glob.glob("/kaggle/input/**/edgerobust_code.zip", recursive=True)
pkg = glob.glob("/kaggle/input/**/edgerobust/run_experiment.py", recursive=True)
if zips:
    zipfile.ZipFile(zips[0]).extractall("/kaggle/working/code")
elif pkg:
    shutil.copytree(os.path.dirname(pkg[0]), "/kaggle/working/code/edgerobust", dirs_exist_ok=True)
else:
    flat = glob.glob("/kaggle/input/**/run_experiment.py", recursive=True)
    assert flat, "code not found"
    shutil.copytree(os.path.dirname(flat[0]), "/kaggle/working/code/edgerobust", dirs_exist_ok=True)
assert data, "data not found"
print("data:", data[0])
os.chdir("/kaggle/working/code")
jobs = {"A": [0, 1], "B": [2, 3], "C": [4]}
procs = []
for k, seeds in jobs.items():
    cmd = [sys.executable, "-W", "ignore", "-m", "edgerobust.run_experiment", "--data", data[0],
           "--out", f"/kaggle/working/cic_{k}.jsonl", "--threads", "1", "--rhos", "0.1", "0.5", "1.0", "--fprs", "-1", "0.01", "0.05", "--seeds", *map(str, seeds)]
    procs.append(subprocess.Popen(cmd, stdout=open(f"/kaggle/working/log_cic_{k}.txt", "w"), stderr=subprocess.STDOUT))
t = time.time()
while any(p.poll() is None for p in procs):
    time.sleep(300)
    print(f"{(time.time()-t)/60:.0f} min", [open(f"/kaggle/working/log_cic_{k}.txt").read().strip().splitlines()[-1:] for k in jobs], flush=True)
for k in jobs:
    print(k, open(f"/kaggle/working/log_cic_{k}.txt").read()[-1500:])
print("exit codes", [p.returncode for p in procs])
