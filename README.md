# Nairobi Fare Survey

The first version of the Nairobi matatu journey planner (later renamed **Shii Ngapi**, see
[shii-ngapi](https://github.com/prince-vizzy/shii-ngapi)) together with a fare survey used to calibrate
its fare estimates.

## What is in here

- **Transit assistant** (`app.py`, Flask): plan a journey between two places in Nairobi with transfers,
  fare estimates and route lines on a map. A second agent layer (`agents.py`) adds chat-style answers.
- **Routing** (`router.py`, `routing_engine.py`): graph routing over matatu routes and stops, with a
  precomputed `transfer_cache.json`.
- **Fare survey** (`fare_survey.html`): a form where riders report what they actually paid.
- **Data:** route and stop tables (`nairobi_transit_data.csv`, `nairobi_stops.csv`, `routes_*.csv`) and
  `bus_routes.geojson`, built from the Digital Matatus transit data (University of Nairobi and MIT Civic
  Data Design Lab, 2019).

## Run

```sh
pip install -r requirements.txt
```

Add the API keys you use to a `.env` file (`GEMINI_API_KEY`, `MAPS_API_KEY`, `PLACES_API_KEY`), then:

```sh
python app.py          # http://localhost:5000
```

Deployment files for Render (`render.yaml`, `Procfile`) and Netlify (`netlify.toml`) are included.
