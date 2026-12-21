# Watch the recovery experiments

Open `motion.html` in a run directory or in any completed condition. Each condition also saves physical motion under `motion/`. To combine cases across experiments, build a gallery offline from the saved poses. This command does not rerun networks, controllers or simulators.

```bash
python -m rechunk.recovery.playback --gallery runs --out results/recovery-gallery.html
```

Open [the resulting file](../results/recovery-gallery.html) in a browser. Use a narrower directory in place of `runs` to include only one study or method. The viewer embeds every recorded sample from matching `motion/*.npz` files. Its optional GIF and PNG links are relative to the HTML file. Use a new filename to rebuild after further runs. Keep regenerated views outside receipt-verified run directories.

## Reading the motion

- Choose a clip from the menu. Use the slider or ±1 buttons to inspect a single control step. Play at ⅛× to 2× speed. With the page focused, Space toggles playback and the arrow keys move one step. The clock measures physical time since the clip started.
- Green marks upright or the target T pose. The dark disk on the table is the pusher. The small white dot on the T marks the center of mass. All panels share the same scale within a clip. Each panel draws its own recent trail.
- The dashed outline compares poses at the **same step**. Its label names the reference trajectory. In correction clips, the unchanged and realized panels show the expert overlay. The prediction panel shows the realized overlay. Toggle **Overlay** to inspect small differences.
- In the default pushing correction clips, step 4 ends the learner prefix, step 8 is the first point where the deployed policy would replan, and step 12 ends the correction. The movie continues open loop through the expert suffix. The phase indicator says **Unchanged** when the solver failed or the candidate was rejected.
- The orange readout compares the model forecast and ground truth for the same commands. Pendulum reports absolute wrapped angle error in degrees and absolute angular velocity error in rad/s. Pushing reports T center error in millimeters and absolute wrapped rotation error in degrees. In Pendulum corrections the forecast and replay start at the same perturbed state. Pushing clips include the learner prefix, so the two trajectories can already differ by the time the correction begins.
- A clip illustrates one trajectory. Consult the corresponding attempt and evaluation tables for acceptance, sample sizes and success rates. On the pushing recovery maps, each cell averages the binary successes at one requested velocity pulse. The ring marks zero offset. A cross marks unavailable data. An added `(BC)` marks the continued behavior cloning fallback when a policy had no corrective examples.

## Saved media

| File | Contents |
|---|---|
| `.gif` | Animation using recorded poses with brief holds at the endpoints. Short corrections play in slow motion. Long clips use at most 200 display frames. |
| `.png` | Side-by-side snapshots at the start, middle and end when distinct. |
| `.npz` | Unrounded physical state arrays, method labels, time interval, prediction pair and, for pushing, goal and rigid-body geometry. |

The W&B runs include GIFs under `motion/` and stills under `frames/` when tracking is enabled. The local gallery and array archives remain available independently.

To rebuild just one animation from its archive, supply a fresh stem. For example, after running Pendulum under `runs/pendulum`, use

```bash
python -m rechunk.recovery.playback runs/pendulum/base/motion/held-out-swing.npz \
  --out results/pendulum-swing
```
