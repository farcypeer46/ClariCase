# ClariCase destination objects (Blender)

Every team destination and interface icon is authored here in Blender. The live
scene uses exported 3D meshes; icons and fallback turntables use Cycles renders.
All eleven objects share one
material family (glass with spectral fire, chrome, brushed titanium, champagne
metal) and one lighting world: deep space with a violet nebula, stars, and the
same four light strips the live three.js sculpture reflects.

| Team | Object |
| --- | --- |
| T01 Credit reporting | Score dial under glass |
| T02 Debt collection | Sealed notice with a wax seal |
| T03 Credit cards | Brushed-titanium card, chip, no brand |
| T04 Bank accounts | Vault door |
| T05 Money transfers & digital currency | Coin inside a looping arrow |
| T06 Mortgages | Glass house with lit windows |
| T07 Student loans | Graduation cap |
| T08 Vehicle finance | Wheel |
| T09 Personal & short-term loans | Hourglass of light |
| T10 Prepaid cards | Frosted card with a satin ribbon |
| T11 Debt & credit management | Balance scale |

## Re-render

Blender 5.0 with a Metal GPU renders a full set in about 35 minutes.

```bash
B=/Applications/Blender.app/Contents/MacOS/Blender
S=art/blender/space_objects.py
OUT=/tmp/claricase-renders

# quick look at all eleven (one frame each)
$B -b --factory-startup --python $S -- --mode preview --out $OUT/preview

# 36-frame turntables, -24..+24 degrees, rendered at 1.5x and downsampled
$B -b --factory-startup --python $S -- --mode turntable --out $OUT/raw --res 960 --samples 256

# the space world as an equirect HDR (the live sculpture's reflections);
# writes space-full.hdr and the half-size space.hdr the site ships
$B -b --factory-startup --python $S -- --mode env --out $OUT/env --res 2048 --samples 128

# a still of the sculpture for browsers without WebGL
$B -b --factory-startup --python $S -- --mode sculpture --out $OUT/env --res 900 --samples 384

# pack the turntables into the sheets and icons the site loads
python3 art/blender/pack_assets.py $OUT/raw web/public/objects
cp $OUT/env/space.hdr web/public/space/
python3 -c "from PIL import Image; Image.open('$OUT/env/sculpture.png').save('web/public/space/sculpture.webp', quality=90, method=6)"
```

`--only T03,T10` limits any object mode to some teams.

## What the site loads

- `meshes/<team>.glb`: live 3D team objects, with materials adapted for the scene lighting
- `objects/<team>.sm.webp`: fallback 6x6 sheet of 160px frames
- `objects/<team>.md.webp`: fallback 320px frames
- `objects/<team>.lg.webp`: fallback 640px frames for a chosen or focused team
- `objects/<team>.icon.webp`: the centre frame, used in the interface
- `space/space.hdr`: the environment the live glass sculpture reflects
  (rendered at 2048x1024, shipped at 1024x512)
- `space/sculpture.webp`: the no-WebGL fallback

The default scene uses live meshes for all eleven teams. `export_team_meshes.py`
exports them from the same object definitions. The `?turntables` URL option
selects the image version for comparison; images also serve as a load fallback.

In the turntable version, the scene picks a frame from each object's sway plus the angle the camera sees
it from and crossfades neighbouring frames, so objects turn with parallax. The
frames are tone-mapped in Blender (AgX); the shader inverts three's ACES curve
so they appear on screen exactly as rendered.
