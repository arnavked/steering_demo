import sys
print("Step 1 - starting", flush=True)

try:
    import onnxruntime as ort
    print("Step 2 - onnxruntime imported", flush=True)
except Exception as e:
    print(f"FAILED at onnxruntime import: {e}", flush=True)
    sys.exit()

try:
    sess = ort.InferenceSession("drivable_seg.onnx",
           providers=["CPUExecutionProvider"])
    print("Step 3 - model loaded", flush=True)
except Exception as e:
    print(f"FAILED at model load: {e}", flush=True)
    sys.exit()

try:
    inp  = sess.get_inputs()[0]
    out  = sess.get_outputs()[0]
    print(f"Step 4 - input name:  {inp.name}", flush=True)
    print(f"Step 4 - input shape: {inp.shape}", flush=True)
    print(f"Step 4 - output name: {out.name}", flush=True)
    print(f"Step 4 - output shape:{out.shape}", flush=True)
except Exception as e:
    print(f"FAILED at getting io names: {e}", flush=True)
    sys.exit()

try:
    import numpy as np
    dummy  = np.random.randn(1, 3, 320, 320).astype(np.float32)
    result = sess.run([out.name], {inp.name: dummy})[0]
    print(f"Step 5 - inference ok, output shape: {result.shape}", flush=True)
    print(f"Step 5 - min: {result.min():.4f} max: {result.max():.4f}", flush=True)
    print(f"Step 5 - pixels > 0.5: {(result > 0.5).sum()}", flush=True)
    print(f"Step 5 - pixels > 0.1: {(result > 0.1).sum()}", flush=True)
except Exception as e:
    print(f"FAILED at inference: {e}", flush=True)
    sys.exit()

print("All steps passed ✓", flush=True)