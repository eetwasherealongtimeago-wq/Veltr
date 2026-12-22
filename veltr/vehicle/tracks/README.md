# Real-world track data

`nordschleife.json` and `nordschleife_terrain.json` are built by `tools/build_nordschleife.py`. That script is the
full record of where every number comes from.

- **Centreline and section names:** OpenStreetMap (Daylight distribution v1.58).
  © OpenStreetMap contributors. `nordschleife.json` is a derived database of OpenStreetMap and is made available
  under the [Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/).
- **Elevation:** Copernicus DEM GLO-30. Produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus
  Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.
- **Canopy height** (removes the trees from the surface model): Meta and World Resources Institute, High Resolution
  Canopy Height Maps, CC BY 4.0.

What is accurate and what is not is stored in each file (`accuracy`, `checks`) and shown in the app:

- The layout is calculated from the mapped centreline and is within 0.3 % of the published lap length.
- The elevation profile is approximate.
- Width, banking and kerbs are not in the source data, so they are assumed.

Nürburgring and Nordschleife are names of a real circuit, used here to identify it. Veltr is not affiliated with or
endorsed by the circuit's owner.
