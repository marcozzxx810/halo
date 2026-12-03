# Self-distillation admission and startup failure

M2 completed data admission but performed no optimizer updates. The proposed comparison uses native Halo self-distillation with a training-only geometry hint, paired against the completed M1 model. It keeps the same ordered examples and semantic action labels while changing the loss, assistant-marker mask and teacher computation. The hypothesis remains untested.

The actual admission checked all 4,027 rows and 6,500 cumulative schedule entries. Student images and semantic action tokens matched M1; the teacher hints contained at most 144 tokens and teacher sequences at most 3,801 tokens. These checks produced expected training counters, not consumed training tokens. The saved derivative and its admission receipts were reused during startup recovery.

Three allocations on eight mozi_jenga PPUs consumed 2.591736077733 PPU-hours in total. The first exhausted an internal import deadline. The second passed the actual trainer and device checks, then reached its allocation deadline during native dataset preparation. The final attempt extracted the unchanged dependency archive to local disk in 6.396523327 seconds, but the entrypoint import process exited with SIGSEGV after 30.821507461 seconds. Its [import log](self-distill/import.log) ends during a timed traceback dump; that timing does not identify the native crash cause.

The [receipt summary](self-distill/summary.json) retains each allocation cost, admission counts, terminal status and original evidence hashes. No M2 model was trained or evaluated, and there is no M2 checkpoint or physical score. Full training remained gated on five successful smoke steps. The final authorized smoke attempt has been consumed; the experiment is blocked despite unused compute budget.

M1 remains the best verified candidate in the [completed development pilot](CONTRACT_SFT.md). Its results retain their limits of one training seed and development scenes. Official-image reproduction, confirmation and general-capability checks remain incomplete. Final competition result fields and publication remain pending.
