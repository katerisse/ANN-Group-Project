# CNN unlearning (single seed): baseline vs dog-excluded reference (100-class subset)

## 1. Setup
This experiment uses a 100-class ImageNet subset (25 dog classes, 5 canid classes, 70 other classes), 64×64 inputs, and a 4-block CNN (414,116 parameters). Both arms use training seed 2026, subset seed 2026, Adam (learning rate 0.001), batch size 32, and 8,000 training steps. Baseline (all subset classes, image_count 10,000) trained for 16 Keras epochs (~25.6 data passes, 313 steps/pass) in 867.0 s on CPU with TensorFlow 2.21.0 (git SHA dfe76b5). Reference (dog group excluded from training, image_count 7,500, 75 classes) trained for 16 Keras epochs (~34.13 data passes, 235 steps/pass) in 867.9 s on CPU with TensorFlow 2.21.0 (git SHA dfe76b5). Evaluation used the same dog-containing subset val_test rows for both models (2,500 test images total: 1,875 retained non-dog (including 125 canid) and 625 dog-group).

## 2. Results (val_test)
| Metric (test) | Baseline | Reference | Difference (ref − base) |
|---|---:|---:|---:|
| Overall top-1 (2,500) | 28.24% (0.282) | 24.48% (0.245) | −3.76% (−0.038) |
| Retained non-dog micro (1,875) | 30.1% (0.301) | 32.6% (0.326) | +2.5% (+0.025) |
| Dog-group top-1 (625) | 22.6% (0.226) | 0.0% (0.000) | −22.6% (−0.226) |
| Canid (125) | 33.6% (0.336) | 40.0% (0.400) | +6.4% (+0.064) |

## 3. Training
- Baseline: final training accuracy 95.3% (0.953), final training loss 0.163. Test overall accuracy is 28.2% (gap 67.1 percentage points vs training accuracy), indicating strong overfitting on this setup.
- Reference: final training accuracy 97.9% (0.979), final training loss 0.077. Because the reference cannot classify dog images by design, the meaningful overfitting gap is against retained non-dog test accuracy: 97.9% training accuracy on retained training data versus 32.6% retained non-dog test accuracy (gap 65.3 percentage points), with test overall at 24.5%.

## 4. Hypothesis (from these numbers)
The reference model reaches 0.0% dog-group top-1 on the 625 dog-group val_test images while baseline is 22.6%; this is the clearest shift in the comparison. Retained non-dog accuracy is slightly higher for reference (32.6%) than baseline (30.1%) in this run, so retained utility is not worse here. Overall accuracy drops for reference (24.5% vs 28.2%) because dog-group test images are now wrong by construction of the task: overall = 0.75 × retained + 0.25 × dog-group holds exactly (baseline 0.75×0.301 + 0.25×0.226 = 0.282; reference 0.75×0.326 + 0.25×0.000 = 0.245), so the overall decrease is explained by dog-group accuracy falling to 0.0 plus the small retained change. These results are consistent with the stated hypothesis direction, but 0.0% dog-group accuracy shows model outputs on dog images under this training exclusion, not proof of erasure in a deeper sense (and the softmax still includes dog logits that were discouraged by training on retained data). As a possible explanation only, removing dog classes may reduce confusion between visually similar animals (for example wolves and huskies), which could help explain the higher retained and canid accuracy here; one seed cannot confirm this.

## 5. Limitations
- Single seed only. Retained non-dog differences (1,875 test images) and canid differences (125 test images) are small and within the noise range expected from one seed.
- 100-class, 64×64 subset; results are not comparable to the full 1,000-class track.
- Equal step budget (8,000 steps per arm) was chosen so both arms get the same number of updates; as a result the reference makes ~34.1 data passes versus ~25.6 for baseline.
- Strong overfitting is present in both arms (large gaps between training accuracy and test accuracy).
- 0.0% dog-group accuracy demonstrates predictions on dog test images after excluding dogs from training, but it is not proof of erasure.