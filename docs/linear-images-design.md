# Linear stars-only images: design

## Goal

Add spikes to a linear (unstretched) stars-only image, such as the star layer
from star removal on linear data, so the spikes are stretched along with the
stars when the stars are processed and recombined. Full linear images are out
of scope: star removal would strip spikes added before it.

## Approach

Spikes are drawn exactly as on a stretched image, on a stretched copy of the
linear image, and the stretch is then undone:

1. The working image is the linear image stretched with Siril's midtones
   transfer function, `mtf(x, m)`, where `m` is the Preview stretch's
   midtones balance.
2. Stars are detected or measured, and spikes drawn, on the working image,
   with the same code and settings as for a stretched image. The preview
   shows the working image.
3. Send to Siril undoes the stretch on the working image with and without
   spikes and adds the difference to the linear data:
   `linear + inverse_mtf(with_spikes) - inverse_mtf(working)`.

Stretching the result with the same `mtf` reproduces the preview exactly.
Measuring the difference against the stretched working image rather than the
linear data cancels the round trip's rounding, so pixels the spikes do not
touch come back bit-identical.

A model that adds spikes as a share of each star's light, falling off as
1/r², reacts to a later stretch like real spikes but needs about 20% of a
bright star's light in each arm to reach the lengths the script draws, which
swells bright stars into crosses. Drawing on the stretched view keeps the
established look and controls.

## Measured on the IC 1396 linear stars-only image

Linear stars-only image, 7692 × 4347 px, plate-solved, with its stretched
version (several GHS passes and a saturation pass):

- The stretch, recovered per channel from the two files, maps linear 0.003
  to 0.30 and 0.04 to 0.85. A single `mtf` with midtones balance 0.0064
  matches it within an rms error of 0.0125.
- Spikes drawn on the `mtf` stretch, then shown with the real stretch, reach
  within 2 px of the spikes drawn directly on the stretched version, and
  look the same.
- A later stretch 3× harder than the real one lengthens the spikes by 7–27%;
  a third as hard shortens them by 28–45%. The arms end at their drawn length, so a harder
  stretch can't extend them indefinitely.
- 157 of 173 catalog stars to magnitude 11 have saturated cores in the linear
  data.

## Recognizing linear images

Statistics come from star pixels: pixels brighter than the background median
by 10 times its noise (MAD-based, at least 1e-5). Each star contributes a
similar mix of levels, so the statistics don't depend on how many stars the
image has.

- **Image type.** An image is taken to be linear when 95% of its star pixels
  are below 0.15. Linear stars-only images measured 0.007–0.09 (real and
  synthetic); stretched images 0.24 and above.
- **Automatic preview stretch.** The midtones balance that takes the level
  below which 90% of star pixels lie to 0.3. On the IC 1396 image it gives
  0.0070 (strength 50%), close to the fitted 0.0064.

## Interface

An **Image** section above Star selection:

- **Image data**: Stretched or Linear (stars-only), set from the image when
  the window opens.
- **Preview stretch** (linear only): 0–100%, a logarithmic scale from
  midtones balance 0.5 (no stretch) to 1e-4. Starts at, and double-click
  returns to, the automatic value. Below it, the midtones balance and the
  matching Siril command, `mtf 0 <balance> 1`.

Both belong to the image, so they are not saved, and Reset to defaults or
Reset to saved leaves them alone. The note at the top of the panel names the
image each combination of image type and star source expects.

## Code structure

- `mtf`, `inverse_mtf`, `stretch_image` (block by block, float32 output) and
  `spikes_to_linear`.
- `star_pixel_levels`, `looks_linear`, `automatic_midtone`, and the
  strength mapping `preview_stretch_midtone` / `preview_stretch_strength`.
- The window keeps `working_full` (the image spikes are drawn on) and
  `working_midtone` (None for a stretched image). A Preview stretch change
  rebuilds them after the slider settles (240 ms); Send to Siril applies a
  pending change first.
- Each worker job carries `star_image`, the image its stars are measured on.
  The worker measures stars again when it changes and keeps the catalog
  search results, which depend only on the plate solution. A push job with
  `linear` set returns the result in linear units.

On the 7692 × 4347 image, a Preview stretch change takes 0.33 s on the GUI
thread and Send to Siril 0.73 s.

## Testing

`tests/test_linear.py`, with synthetic linear stars-only fields (compact
stars with saturated cores on a near-black background):

- `mtf` and its inverse, block-wise stretching, and the strength mapping.
- Image type and automatic stretch on sparse, dense and stretched fields.
- `spikes_to_linear`: untouched pixels exact, and stretching the result
  reproduces the drawn spikes.
- The window: opening on a linear image, changing the preview stretch,
  sending with a change still pending, switching image type, settings not
  saved, double-click reset, and Catalog brightness on a linear image.
