import os
import sys

sys.path.insert(0, r"D:\src\InferForge\forge")
from tests.test_vl_engine import build_checkpoint

target = r"D:\src\InferForge\benchmarks\tiny_vl"
os.makedirs(target, exist_ok=True)
build_checkpoint(target)
print("TINY_VL_READY", target)
