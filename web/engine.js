// In-browser engine for the static demo (GitHub Pages): loads Python (Pyodide) and
// numpy into the page, then runs the same simulator and pipeline the server runs.
const PYODIDE_VERSION = '314.0.8';
const PYODIDE_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;
const MODULES = ['__init__.py', 'room.py', 'simulator.py', 'processing.py', 'browser.py'];

async function fetchText(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r.text();
}

// onMessage receives the same {type: 'config' | 'frame'} objects the WebSocket delivers.
export async function startBrowserEngine(onMessage, onStatus) {
  onStatus('Downloading Python (Pyodide)…', 0.1);
  const { loadPyodide } = await import(`${PYODIDE_URL}pyodide.mjs`);
  const py = await loadPyodide({ indexURL: PYODIDE_URL });

  onStatus('Downloading numpy…', 0.5);
  await py.loadPackage('numpy');

  onStatus('Loading RavenScope…', 0.75);
  const dir = '/home/pyodide/ravenscope';
  py.FS.mkdirTree(dir);
  const sources = await Promise.all(MODULES.map((m) => fetchText(`py/ravenscope/${m}`)));
  MODULES.forEach((m, i) => py.FS.writeFile(`${dir}/${m}`, sources[i]));
  const roomJson = await fetchText('py/room.json');

  onStatus('Building the 3D imaging model…', 0.9);
  await new Promise((r) => setTimeout(r, 30));  // let the status text paint before the heavy step
  py.runPython("import sys\nif '/home/pyodide' not in sys.path: sys.path.insert(0, '/home/pyodide')");
  const { BrowserEngine } = py.pyimport('ravenscope.browser');
  const engine = BrowserEngine(roomJson);

  onMessage(JSON.parse(engine.hello()));
  onStatus(null);
  let last = performance.now();
  setInterval(() => {
    const now = performance.now();
    onMessage(JSON.parse(engine.advance((now - last) / 1000)));
    last = now;
  }, 100);
}
