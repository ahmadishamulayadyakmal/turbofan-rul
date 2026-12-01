import os
# Single-threaded BLAS/OpenMP for local runs: on this shared 1.5-CPU VM,
# multi-threaded OpenMP spin-waits and collapses under contention (a 150-iter
# HistGB fit went from ~15 s to >240 s). Kaggle/Colab runs are unaffected —
# the notebooks themselves do not set these variables.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import sys, nbformat
from nbclient import NotebookClient
path = sys.argv[1]
nb = nbformat.read(path, as_version=4)
client = NotebookClient(nb, timeout=3600, kernel_name="turbofan-rul",
                        resources={"metadata": {"path": "notebooks/"}})
client.execute()
nbformat.write(nb, path)
print("EXECUTED OK:", path)
