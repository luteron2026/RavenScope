# RavenScope

See motion in a room using WiFi, and view it in 3D.

Small WiFi boards placed around a room send packets to each other. When a person moves,
the reflections off their body change the **Channel State Information (CSI)**: the
amplitude and phase the radio measures on each of its 52 subcarriers. RavenScope measures
those changes on every pair of boards. It works out *where* in the room the disturbance
is, and draws it in a browser.

> **Status: simulator only.** No hardware is supported yet. Everything you see today
> comes from the built-in simulator, and the viewer says so in a banner across the top.
> The simulator produces packets in the same format the ESP32 boards will send, so the
> processing and the viewer already run the code that real data will go through.

![viewer](docs/viewer.png)

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m ravenscope
```

Open <http://127.0.0.1:8000>. For the first ~14 s the simulated room is empty while the
pipeline calibrates. Then a resident walks in, and a visitor comes and goes every few
minutes. People sometimes stop, sit and stay still. Breathing appears once someone has
been still for about 30 s.

In the viewer:

- **Green capsules** are the bodies the pipeline *estimated*.
- **Grey wireframe ghosts** are where the simulated people *really* are. Compare the two to
  see how good (or bad) the estimate is. You can turn this off under *View*.
- **Blue cubes** are the 3D motion image: brighter means more disturbance there.
- **Lines between nodes** are the radio links. Each one lights up when its path is disturbed.

Run the tests with `pip install -r requirements-dev.txt && pytest`.

## Online demo (GitHub Pages)

The same simulator runs on GitHub Pages without a server. The page loads Python
([Pyodide](https://pyodide.org)) and numpy into the browser, and runs the same
`ravenscope` modules the server uses. The first visit downloads about 16 MB from the
jsDelivr CDN, and takes a few seconds to start.

- Address: `https://<your-user>.github.io/RavenScope/`
- Deployment: [`.github/workflows/pages.yml`](.github/workflows/pages.yml) runs the tests,
  builds the site with `scripts/build_pages.sh` and publishes it on every push to `main`.
  The repo's **Settings → Pages → Source** must be set to **GitHub Actions**.
- Try the static build locally: `scripts/build_pages.sh && python -m http.server -d _site`.
  Then open <http://localhost:8000>.
- The viewer picks its engine automatically. It uses the Python server if one answers at
  `api/ping`, and otherwise runs in the browser. Add `?engine=browser` or `?engine=server`
  to the address to force one.

Only the simulator can run on Pages. Real sensors send UDP packets on your own network,
so live mode always needs `python -m ravenscope --udp` running on a computer there.

## What to expect from the real thing

This is the honest version. The pipeline is tuned against the simulator, and a real room
will be worse until it's tuned again.

| | With 6 nodes |
|---|---|
| Something is moving in the room | Reliable |
| Where a moving person is (from above) | ~0.7 m median error, ~1.8 m worst 10 % (simulated) |
| Height / sitting vs standing | Very coarse. Comes only from nodes being at different heights |
| Counting people | Rough. Two people close together look like one, and one person sometimes looks like two |
| Someone sitting perfectly still | **Not seen by the motion image.** Their last position is held for a while. Breathing can keep them "present" |
| Breathing rate | Works when the person is still and close to a link's direct path |
| Heart rate, body pose, skeletons | **No.** Not with this approach. Projects that show these either use simulated data or need camera-labelled training in that exact room |

More nodes, at more varied heights, give a better image. The jump from 6 nodes (15 links)
to 8 nodes (28 links) is large.

## How it works

```
ESP32 nodes ──UDP──► ravenscope (Python) ──WebSocket──► browser (three.js)
   or the                ingest → motion per link → 3D image → tracks
   simulator                                      → breathing
```

1. **Motion per link.** For each node pair, take the last 1.5 s of CSI amplitudes. Measure
   how much each subcarrier fluctuates relative to its average level, and compare that to
   the empty-room level recorded during calibration.
2. **3D image (radio tomographic imaging).** A body only disturbs links whose direct path
   passes near it, inside a thin ellipsoid with the two nodes as foci. Solve for the 3D
   voxel image (25 cm cubes) that best explains which links are disturbed. Regularise it
   so that blobs come out smooth.
3. **Tracks.** Find peaks in the image seen from above, then smooth them over time with a
   simple tracker. A track becomes visible after a few consecutive detections.
4. **Breathing.** On a link that has been quiet for 30 s, take the strongest pattern common
   to its subcarriers, and look for a spectral peak between 6 and 36 breaths per minute.

Code: [`ravenscope/processing.py`](ravenscope/processing.py) is the pipeline,
[`ravenscope/simulator.py`](ravenscope/simulator.py) is the fake room,
[`ravenscope/server.py`](ravenscope/server.py) is the web server, and
[`web/app.js`](web/app.js) is the viewer.

## Your room

Edit [`config/room.json`](config/room.json): the room size in metres (x = width,
y = depth, z = height) and where each node is. Put nodes in corners and along walls,
some low (~0.4 m) and some high (~2 m). Use the same file for real hardware.

## Real hardware (next step)

Planned: ESP32-S3 boards (about $8 each, 6 or more) running firmware that sends one UDP
datagram per received packet:

```json
{"tx": "n1", "rx": "n2", "rssi": -52, "csi": [imag0, real0, imag1, real1, ...]}
```

`tx` and `rx` are node ids from `room.json`. `csi` is the raw int8 buffer from the
ESP32 CSI callback. The receiving side already exists:

```bash
python -m ravenscope --udp            # listens on UDP port 5005
```

The firmware is not written yet. Keep the room empty for the first few seconds after
starting so each link can calibrate.

## Licences

RavenScope is MIT (see `LICENSE`). `web/vendor/three/` holds unmodified three.js files
(MIT), bundled so the viewer works offline.
