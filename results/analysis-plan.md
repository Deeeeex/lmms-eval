# Paired readout

Freeze recorded during inference, before the evaluator inspected the generated text. Keep every selected row, including truncations, unparseable responses and regressions. The selection manifests were frozen before inference.

- Primary readout is choice accuracy. Accept one allowed letter after trimming, case folding, optional parentheses and an optional final period or closing parenthesis. Any other output scores zero. Report invalid counts as well as counts correct.
- Two sensitivity columns retain the shipped EgoTempo answer-normalization and ANLS, and explicit initial option labels in longer text (a leading letter followed by punctuation). Report the raw prediction and finish reason.
- Compare whole-parent and requested-window frames for the same parent, question and options. Keep all model and generation settings fixed within each panel. Join the encoded image byte hashes and the complete rendered question to real model requests, then independently verify frame times with PyAV.
- On the adapted Charades panel, each full-parent request has two test targets with the same prompt and opposite labels. Run that request once and compare its single response against both labels. Report the number of videos with both windows correct; pair outcomes by video.
- For STAR, preserve each question's original option order and grade its original answer key. Compare both arms for each question. Group results by the six parents; paired counts show events corrected and events lost. No benchmark-wide significance or accuracy claim follows from either purposively selected panel.
- The full-parent arm uses the same local sampler and image-content encoding as the window arm. The old URL transport used arbitrary server-side sampling. Specify a concrete decoder for any wire-level bridge and report hash equality before equating any model inputs.
