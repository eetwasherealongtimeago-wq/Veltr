# Real-world track data

`nordschleife.json` and `nordschleife_terrain.json` are built by `tools/build_nordschleife.py`, with the survey
methods in `tools/nordschleife_survey.py`. Those two scripts are the full record of where every number comes from.

## Sources

- **Layout and section names:** OpenStreetMap (Daylight distribution v1.58).
  © OpenStreetMap contributors. `nordschleife.json` is a derived database of OpenStreetMap and is made available
  under the [Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/).
- **Road edges, kerbs, height and banking:** ©GeoBasis-DE / LVermGeoRP 2023 (DOP20 orthophotos) and 2025 (DGM1
  terrain model), [Data licence Germany – attribution – Version 2.0](https://www.govdata.de/dl-de/by-2-0).
  Changes: the road edges, kerbs, heights and banking were measured from them; neither the photos nor the terrain
  model are included. The tiles come from geobasis-rlp.de, and each one is checked against the SHA-256 published in
  the state survey's download list before it is used.
- **Ground beyond the survey tiles** (3D view only): Copernicus DEM GLO-30. Produced using Copernicus WorldDEM-30
  © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union
  and ESA; all rights reserved.
- **Canopy height** (removes the trees from that ground model, 3D view only): Meta and World Resources Institute,
  High Resolution Canopy Height Maps, CC BY 4.0.

## How each part was measured

- **Width:** every metre, a 40 m cross-section of the 0.2 m aerial photo is scored for painted white edge lines,
  grass and soil beside the road, and red kerb paint. A dynamic-programming search then follows the most likely
  pair of edges along the lap. An edge counts as seen only where its line is visible and it stays on its own side of
  the centreline. A short piece that jumps more than 1.5 m off the edge on either side of it is rejected. A hidden
  edge (deep tree shade, overpasses) is placed from the other edge and the width measured either side of it.
  Where both edges are hidden, it is interpolated. The stretches where it was placed are listed under `estimated`.
- **Centreline:** the OpenStreetMap line, moved onto the middle of the road between the measured edges and
  resmoothed.
- **Kerbs:** found by the 4 m repeat of their red and white blocks, using filters tuned to that period on the
  photo's brightness and redness in bands either side of each edge. A detection has to be at least 9 m long and
  start at the road edge. In sunlight it also has to show red. The width is how far the red reaches beyond the
  edge line. Where the red cannot be seen, the typical width is used (`width_measured: false`).
- **Height:** the median of the 1 m lidar terrain model within 2 m of the centreline, smoothed over 4 m. A
  bare-earth model has no bridge decks, so over the five bridges the profile is interpolated with a cubic spline
  between the road either side.
- **Banking:** a straight-line fit of the lidar terrain between the edges, 0.5 m in from each, smoothed over about
  10 m. Positive raises the right edge.

What is accurate and what is not is stored in the file (`accuracy`, `checks`, `estimated`) and shown in the app.
The kerbs' height profile and the road surface's roughness are Veltr's, not surveyed.

Nürburgring and Nordschleife are names of a real circuit, used here to identify it. Veltr is not affiliated with or
endorsed by the circuit's owner.
