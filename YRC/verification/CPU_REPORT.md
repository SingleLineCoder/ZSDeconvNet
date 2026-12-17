# CPU reproduction audit, 18 December 2026

## Verification

The original ZS-DeconvNet source at 5e456ae8839658d0d402895298f4e7b325860d30 remains unchanged on disk. See the [integration guide](../README.md) for the transient instrumentation, reduced smoke counts and YRC assumptions. No parameter search, CUDA experiment or DeBlurSDI retraining was performed.

The isolated Python 3.9.7 environment loaded TensorFlow 2.5.0 and the official model and loss. Dependency checks passed. Fifteen tests passed in this environment. The project environment passed 17 tests, skipping the HDF5 check that passed in the isolated environment.

All six real planes matched the source OME-TIFFs. All ten cases produced eight matched smoke pairs each. The first full ex391 z6 c0 preparation produced 20,000 audited pairs in 1,070 seconds including TIFF validation. The full preparation queue logs progress in YRC/results/prototype/prepare.log and prepare-errors.log. Restarting rechecks completed cases. Avoid concurrent batches.

| Case | Background samples | Variance in squared decoded units |
| --- | ---: | ---: |
| ex391 z6 c0 | 524 | 8.793 |
| ex391 z6 c1 | 14,167 | 7.131 |
| ex43 z0 c0 | 386 | 24.495 |
| ex43 z0 c1 | 484 | 49.400 |
| ex9796 z0 c0 | 124 | 33.127 |
| ex9796 z0 c1 | 1,044 | 52.563 |
| Puncta low SNR | 11 | 18.291 |
| Puncta medium SNR | 44 | 13.587 |
| Rims low SNR | 11 | 17.964 |
| Rims medium SNR | 22 | 9.870 |

The small synthetic masks make variance estimates uncertain. The threshold remained unchanged. Run YRC/verification/check_recorruption.py with the isolated interpreter to repeat the controlled check. Using upstream MATLAB expressions, measured variances were 9.00604 and 68.74984 against predictions of 9 and 69. Weighted cancellation recovered the input within 0.00001526 decoded units.

## Interpretation

Ten separate CPU models completed ten updates each. All losses and weights were finite, parameters changed between the first and last checkpoints, and the final checkpoints reloaded for inference. Real channels yielded 512 by 512 denoised planes and 1024 by 1024 deconvolutions. Applying the released display scaling to the float captures reproduced all 20 saved inference TIFFs exactly. Nine combined ImageJ stacks retained both channels.

**These outputs are unsuitable for publication as performance results.** The YRC panels show severe relief-like edges, contrast distortion and lost point detail. On all four synthetic controls, normalized deconvolved PSNR and SSIM were below the raw scores. Normalized PSNR fell from 22.29–29.11 dB to 3.14–3.99 dB. This verifies execution only. The 1,000-step and 50,000-step profiles remain untested. DeBlurSDI baseline selection and GPU validation are pending.

## Existing project regression limitations

The separate DeBlurSDI checkout stores the YRC Dataset symlink as plain text on Windows. Five test modules failed collection. In an isolated copy with a dataset junction, the first run had 443 passes, 19 failures, 20 setup errors and one skip. After creating the scratch parent and rerunning the 39 affected cases, 19 passed and 20 failed. Examples include missing ex1092, absent cached runs, dataset size expectations, configuration parity, plotting and gradient scaling. No fixes were applied to DeBlurSDI. See scratch/zs_regression_1218/scratch/retest.log under that project.
