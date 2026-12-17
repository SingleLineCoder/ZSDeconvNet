# Single-observation 2D widefield ZS-DeconvNet on YRC

The upstream reference is [TristaZeng/ZS-DeconvNet at 5e456ae](https://github.com/TristaZeng/ZS-DeconvNet/tree/5e456ae8839658d0d402895298f4e7b325860d30). The methods reference is [Zeng et al., Nature Communications (2024), equations 9–12](https://doi.org/10.1038/s41467-024-48575-9). All integration files live under YRC apart from the local ignore rules. Check upstream integrity from the repository root with:

```powershell
git diff --exit-code 5e456ae8839658d0d402895298f4e7b325860d30 -- Fiji_Plugin Python_MATLAB_Codes Raw_Data README.md
```

## Running a case on Windows

Use PowerShell in the ZS clone. Install the [isolated environment](environment/README.md). MATLAB must be on PATH with Image Processing Toolbox and Statistics and Machine Learning Toolbox. No network services, pretrained weights or NVIDIA hardware are needed for CPU smoke tests.

```powershell
$project = (Resolve-Path '..\Self-Diffusion-Driven-Blind-Imaging-of-Fluroscene-Microscopic-Images').Path
$shared = Join-Path $project 'external_comparators\shared_inputs'
$python = '.\.conda\python.exe'
& $python -B YRC/scripts/run.py --shared $shared --case ex391_z6_c0 --profile smoke --device cpu
```

Use the above command for a fresh case. On a prepared case add `--stage train`. Use `--stage prepare` to generate pairs only. Existing outputs are protected against overwrite. Archive any failed attempt separately before rerunning. Keep the original dataset in the project's `dataset (2)/dataset` directory for pixel identity checks.

| Profile | Recorruptions | Pairs | Batch | Updates | Purpose |
| --- | ---: | ---: | ---: | ---: | --- |
| smoke | 1 | 8 | CPU 1, GPU 4 | 10 | End-to-end verification only |
| prototype | 100 | 20,000 | 4 | 1,000 | Preliminary reconstruction |
| paper | 100 | 20,000 | 4 | 50,000 | Released default budget, separate experiment |

Smoke substitutes only the segment count in a temporary copy of DataAugmFor2D.m and passes one recorruption. Both full profiles call the original generator. Each full case creates 40,000 patch TIFFs plus logs, weights and outputs. Keep sufficient space for checkpoints, especially in the paper profile. Seed 0 is recorded. TensorFlow and filesystem ordering can still affect results.

## Fixed cases

| Field | c0 | c1 | Sampling |
| --- | --- | --- | --- |
| ex391 z6 | ex391_z6_c0, 528 nm | ex391_z6_c1, 457 nm | 127.58 nm |
| ex43 z0 | ex43_z0_c0, 545 nm | ex43_z0_c1, 480 nm | 127.58 nm |
| ex9796 z0 | ex9796_z0_c0, 545 nm | ex9796_z0_c1, 480 nm | 127.58 nm |

Train one fresh model per observed channel. Never pool channels, treat a channel as Z, or include the transmitted-light image. ex391 is a selected slice of a stack, so out-of-focus light can violate the 2D forward model. The synthetic development controls are dev_puncta_lowsnr, dev_puncta_medsnr, dev_rims_lowsnr and dev_rims_medsnr. Only the noisy images and corresponding PSFs enter training. The clean references are reserved for assessment.

## Scientific choices

DeBlurSDI's selected multichannel configurations use separate min–max scaling for each channel with an inverse transform. ZS training instead adds paired noise in acquisition units and jointly normalizes the two generated views before patch extraction. Its loader divides uint16 patches by 65535. Inference uses the original observed plane normalized by its own extrema.

The raw YRC stored values must be divisible by 16. The adapter divides by 16 before noise estimation and recovers a per-plane background from the shared comparator's clipped offset-subtracted image. It passes the background in decoded units to the generator and preserves all original pixels. This offset can include haze. Storage scaling alone cannot establish camera gain. The release samples alpha and beta1 from [0.5, 1.5], applies a 5 by 5 average in the noise model and estimates beta2 from a background mask. Inspect noise.csv and metadata.json for sample size and variance. Dense fields may supply few background samples. Sparse fields can make foreground patch selection difficult. No mask thresholds are tuned per field.

The fixed channel-specific theoretical PSF is a centered, unit-sum 15 by 15 TIFF. The release interpolates it to the finer grid, fits its width, crops and renormalizes it. Record this as a non-blind comparator. The two-stage U-Net uses the original denoising and PSF consistency losses with Hessian weight 0.02. Training and validation sample the same observation. Validation is diagnostic only. A comparison on these planes does not establish held-out generalization or 3D performance.

## Outputs

Each run has its own YRC/results/<profile>/<case> directory. The wrapper instruments temporary Python entry points to control seeds and device selection, check losses, save the effective PSF and capture floating-point images before display scaling. The model and loss modules remain upstream. Use dec_float.tif for the deconvolved result at 63.79 nm per pixel and den_float.tif for the first-stage result at 127.58 nm. The official inference TIFFs are display-scaled using the third and hundredth percentiles. Neither output is calibrated in photon counts. Avoid absolute flux or Poisson residual claims from them.

Reserve prototype outputs for engineering checks. Select a DeBlurSDI baseline and freeze the comparison protocol before preparing a publication table. Keep data, personal paths, weights and results private.

## Batch preparation, training and reports

Use the project Python for the evaluation step because it supplies the existing DeBlurSDI metrics. The paths below use the variables set above. Skip preparation for cases that already have audited pairs.

```powershell
$projectPython = Join-Path $project '.conda\python.exe'
& $python -B YRC/scripts/prepare_all.py --shared $shared --profile prototype
& $projectPython -B YRC/evaluation/report.py --shared $shared --profile smoke
```

After configuring the NVIDIA environment, first test one observation under a distinct output folder. Confirm the smoke test passes and review the images before starting the prototype.

```powershell
& $python -B YRC/scripts/run.py --shared $shared --case ex391_z6_c0 --profile smoke --device gpu --run-id gpu
& $projectPython -B YRC/evaluation/report.py --shared $shared --profile smoke-gpu
```

Run one CUDA process at a time. After preparation, the following intentionally stops on the first error. It does not tune any parameters or run the 50,000-step profile.

```powershell
$cases = 'dev_puncta_lowsnr','dev_puncta_medsnr','dev_rims_lowsnr','dev_rims_medsnr',
         'ex391_z6_c0','ex391_z6_c1','ex43_z0_c0','ex43_z0_c1','ex9796_z0_c0','ex9796_z0_c1'
foreach ($case in $cases) {
    & $python -B YRC/scripts/run.py --shared $shared --case $case --profile prototype --stage train --device gpu
    if ($LASTEXITCODE) { throw "Stopped on $case" }
}
& $projectPython -B YRC/evaluation/report.py --shared $shared --profile prototype
```

Inspect results under YRC/results/<profile>/comparison. The display stretch is independent for each plane, so overlay colors do not encode fluorescence ratios. Comparison copies are formed by averaging nonoverlapping 2 by 2 blocks. Synthetic PSNR and SSIM use independent min–max scaling for each image and assess structure only. Real puncta widths are descriptive and require sufficient isolated peaks.

## Regression checks

Run the standalone adapter and training tests in the legacy runtime. Run the full integration suite in the project runtime. The latter can skip the HDF5-specific check when h5py is absent.

```powershell
New-Item -ItemType Directory -Force scratch | Out-Null
& $python -B -m pytest YRC/tests/test_train.py YRC/tests/test_prep.py YRC/tests/test_prepare_all.py --basetemp=scratch/pytest_tmp -q
& $projectPython -B -m pytest YRC/tests --basetemp=scratch/pytest_tmp -q
```
