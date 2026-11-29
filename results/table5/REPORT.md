# Reviewer #3 — native-resolution SR validation (Part 3)

## Protocol
Six held-out panoramic radiographs from the existing 48/6 split; original 2888x1309 image read as grayscale, bottom row removed (2888x1308) for exact x4 divisibility. Synthetic LR is created with OpenCV INTER_CUBIC downsampling x4. Bicubic reference uses INTER_CUBIC upsampling. Proposed SR is original SRNet, epoch-6 checkpoint, inference with LR tiles 64x64 and 12-pixel halo. PSNR and SSIM use image range 255 and full reconstructed images. No classifier/SISA changes.

## Measured mean metrics (6 radiographs)

| Method | PSNR (dB) | SSIM |
|---|---:|---:|
| Bicubic | 39.2848 | 0.9851 |
| Proposed SRNet | 30.9798 | 0.8688 |

Proposed minus Bicubic: PSNR -8.3050 dB; SSIM -0.1163. **SRNet underperforms Bicubic; do not claim SR improvement.**

## Interpretation and limitations

- The earlier resized-to-512x232 evaluation was a different protocol and must not be pooled with this native-resolution result.
- This validation is on six radiographs and uses synthetic degradation, not paired clinical LR/HR acquisition.
- Checkpoint was selected by patch-level validation L1 rather than native-resolution PSNR/SSIM.
- Training patch LR is 32x32; native image inference has a different spatial context.
- 95% CI and downstream Part 2 SR–MU evaluation are still pending.
- SR weights are not unlearned; only the classifier supports class-level deletion.
