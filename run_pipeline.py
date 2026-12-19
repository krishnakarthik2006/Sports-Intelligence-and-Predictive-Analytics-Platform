"""Run the real data pipeline and write all output to pipeline_output.txt"""
import sys, os, traceback

# Force unbuffered output to file
log_path = os.path.join(os.path.dirname(__file__), "pipeline_output.txt")
log_file = open(log_path, "w", buffering=1)

class Tee:
    def __init__(self, *files): self.files = files
    def write(self, obj):
        for f in self.files:
            try: f.write(obj); f.flush()
            except: pass
    def flush(self):
        for f in self.files:
            try: f.flush()
            except: pass

sys.stdout = Tee(sys.__stdout__, log_file)
sys.stderr = Tee(sys.__stderr__, log_file)

try:
    from utils.real_data_pipeline import run_real_pipeline
    saves = run_real_pipeline()
    print("\nALL DONE SUCCESSFULLY")
except Exception as e:
    print(f"\nPIPELINE FAILED: {e}")
    traceback.print_exc()
finally:
    log_file.flush()
    log_file.close()
