"""Run the pinned MATLAB recorruption lines on a seeded two-level image."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

YRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(YRC))
from preprocessing import GENERATOR_DIR, matlab_quote


def main():
    matlab = shutil.which("matlab")
    if matlab is None:
        raise FileNotFoundError("MATLAB executable was not found on PATH")
    upstream = (GENERATOR_DIR / "DataAugmFor2D.m").read_text(encoding="utf-8")
    start = "mean_filter = fspecial('average',5);"
    end = "data = data_raw+sigma.*z*alpha_cur;"
    if upstream.count(start) != 1 or upstream.count(end) != 1:
        raise RuntimeError("Cannot locate the pinned upstream recorruption code")
    body = upstream[upstream.index(start):upstream.index(end) + len(end)]
    script = rf"""
rng(0,'twister');
bg = 70;
beta1_cur = 0.75;
beta2_cur = 9.0;
alpha_cur = 1.25;
data_raw = single([repmat(bg-20,512,512); repmat(bg+80,512,512)]);
{body}
cancelled = (data + alpha_cur^2 * data_gt) / (1 + alpha_cur^2);
error_peak = max(abs(cancelled(:)-data_raw(:)));
assert(error_peak < 5e-5, 'Opposite corruptions did not cancel');
residual = (data-data_raw)/alpha_cur;
interiors = {{residual(3:510,3:510), residual(515:1022,3:510)}};
expected = [9 69];
for i=1:2
    observed = var(double(interiors{{i}}(:)));
    assert(abs(observed/expected(i)-1) < 0.015, 'Gaussian variance differs from the predicted law');
    fprintf('Region %d: measured variance %.5f, expected %.5f\n', i, observed, expected(i));
end
fprintf('Peak cancellation error %.8g in input intensity units\n', error_peak);
"""
    with tempfile.TemporaryDirectory(prefix="zs_noise_verify_") as temp:
        path = Path(temp) / "verify_recorruption.m"
        path.write_text(script, encoding="utf-8")
        subprocess.run([matlab, "-batch", f"run({matlab_quote(path)})"], cwd=temp, check=True, timeout=120)


if __name__ == "__main__":
    main()
