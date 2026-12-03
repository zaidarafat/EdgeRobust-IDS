# EdgeRobust-IDS full run on Kaggle (CPU notebook, Internet off is fine).
# Inputs: a private dataset holding nf_ton_iot_v2_unique.csv.gz and one holding edgerobust_code.zip.
import glob, os, subprocess, sys, time, zipfile
data = glob.glob("/kaggle/input/**/nf_ton_iot_v2_unique*.csv.gz", recursive=True)
code = glob.glob("/kaggle/input/**/edgerobust_code.zip", recursive=True)
assert data and code, f"attach both inputs first: data={data} code={code}"
os.makedirs("/kaggle/working/code", exist_ok=True)
zipfile.ZipFile(code[0]).extractall("/kaggle/working/code")
os.chdir("/kaggle/working/code")
jobs = {"A": [0, 1], "B": [2, 3], "C": [4]}
procs = []
for k, seeds in jobs.items():
    out = f"/kaggle/working/main_{k}.jsonl"
    cmd = [sys.executable, "-W", "ignore", "-m", "edgerobust.run_experiment", "--data", data[0], "--out", out,
           "--threads", "1", "--seeds", *map(str, seeds)]
    procs.append(subprocess.Popen(cmd, stdout=open(f"/kaggle/working/log_{k}.txt", "w"), stderr=subprocess.STDOUT))
t = time.time()
while any(p.poll() is None for p in procs):
    time.sleep(300)
    print(f"{(time.time()-t)/60:.0f} min", [open(f'/kaggle/working/log_{k}.txt').read().strip().splitlines()[-1:] for k in jobs], flush=True)
print("exit codes", [p.returncode for p in procs])
