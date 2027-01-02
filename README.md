# ReCHUNK phase 1

Start with [RUN_PHASE1.md](RUN_PHASE1.md) for the workstation and Peano sequence. No experiments run on import or installation. From this checkout, `python3 -B -m rechunk plan --software` previews an unbound pilot without training, simulation, submission or creating a manifest.

- [Peano parallel pendulum and planar pushing studies](docs/peano.md)
- [Optional Pendulum saturation study and run commands](docs/pendulum_boundary.md)
- [Pendulum BC diagnostics and autonomous policies (1C.0, 1C and 1D)](docs/pendulum_students.md)
- [PandaPickCube with differentiable physics on Peano](docs/panda_study.md) and [native flow matching baseline](docs/panda.md)
- [Pendulum and differentiable pushing runs](docs/recovery.md) with [interactive motion playback](docs/playback.md)
- [Two-link reference and supplements](docs/arm.md)
- [ICML 2027 figure style, print sizes and PDF checks](results/ICML_FIGURES.md)
- [Shared geometric solver](docs/geometry.md) and [planar illustration](docs/planar.md)
- [Push-T preparation and replay](docs/data.md), [learning and evaluation design](docs/study.md), [pilot diagnostics](docs/diagnostics.md)
- [Optional W&B tracking for training, reports and saved figures](docs/tracking.md)

The Push-T study tests recovery at known training starts with a single policy demonstration and privileged dynamics training data. Verified runs and reproduction files live locally under `results/final/` and stay out of version control.

Push-T uses the public Diffusion Policy v7 dataset and [our headless Pymunk implementation](rechunk/pusht/sim.py). The `public` and `native` labels identify the reference data source. Both use our simulator. See [replay fidelity and reporting](docs/data.md#protocol-and-scope) before interpreting results.
