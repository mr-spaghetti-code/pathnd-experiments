# Tile retrieval benchmark: precision@10

172032 tiles (672 slides x 256, 84 donors). Exact cosine search. Query donor always excluded. 3000 region/stain queries sampled from all tiles; 3000 layer queries from the 22213 layer-labelled tiles (DLPFC/MTG, pool = labelled tiles only). Values: P@10 [95% CI, bootstrap over query donors, 1000 draws]. `random` = random ranking through the same masks (chance level). See benchmark.py docstring for pool definitions.

| encoder | dim | region (any stain) | region (same stain) | stain | cortical layer |
|---|---|---|---|---|---|
| phikon_v2 | 1024 | 0.561 [0.544, 0.578] | 0.567 [0.550, 0.583] | 0.949 [0.943, 0.956] | 0.463 [0.451, 0.474] |
| neurofm | 1024 | 0.548 [0.533, 0.562] | 0.551 [0.536, 0.565] | 0.955 [0.948, 0.962] | 0.493 [0.480, 0.505] |
| midnight | 3072 | 0.513 [0.499, 0.527] | 0.514 [0.499, 0.529] | 0.949 [0.943, 0.955] | 0.473 [0.462, 0.484] |
| dinov2_l | 1024 | 0.444 [0.432, 0.456] | 0.447 [0.434, 0.460] | 0.917 [0.907, 0.927] | 0.444 [0.433, 0.454] |
| dinov2_s | 384 | 0.420 [0.409, 0.431] | 0.423 [0.412, 0.435] | 0.910 [0.901, 0.919] | 0.438 [0.427, 0.448] |
| colorhist | 48 | 0.386 [0.375, 0.398] | 0.391 [0.380, 0.404] | 0.889 [0.878, 0.901] | 0.353 [0.345, 0.362] |
| randproj | 512 | 0.254 [0.247, 0.261] | 0.258 [0.250, 0.266] | 0.418 [0.403, 0.433] | 0.273 [0.265, 0.282] |
| random | - | 0.251 [0.246, 0.255] | 0.253 [0.248, 0.258] | 0.504 [0.499, 0.510] | 0.278 [0.272, 0.284] |

Run: 335 s total, peak RSS 1325 MiB.

## Smoke test (search.query, midnight, same stain, other donors, k=10)

```
query Sf34620 row 163586: region=MTG stain=I6 layer=Layer3  (69.4 ms)
 1. S25ff29  HIP-MEC I6  layer=-        score=0.916
 2. S0e31f2  HIP-MEC I6  layer=-        score=0.913
 3. S95a05b  MTG     I6  layer=-        score=0.912
 4. Sa4fc1a  HIP-MEC I6  layer=-        score=0.912
 5. S1f036e  HIP-MEC I6  layer=-        score=0.909
 6. Sa4fc1a  HIP-MEC I6  layer=-        score=0.905
 7. S3a0797  HIP-MEC I6  layer=-        score=0.902
 8. S9f006f  DLPFC   I6  layer=-        score=0.902
 9. S8e39be  V1-V2   I6  layer=-        score=0.901
10. S50052a  MTG     I6  layer=Layer1   score=0.900
region matches: 2/10; scores 0.916 .. 0.900
```
