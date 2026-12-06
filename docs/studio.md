# ClariCase studio

The studio is a custom React frontend with a local FastAPI bridge to ClariCase's existing Python classification and storage code. It runs alongside the Streamlit interface; it does not replace the trained model, relabel the dataset, or create a separate complaint database.

## Experience and controls

The React shell uses a Three.js signal sculpture as a persistent scene across the introduction, complaint composer, classification, result, and team atlas. Backend-connected queue, review, batch, tracking, and activity panels live in the Workspace overlay; the visual scene does not replace their API calls or stored results.

- Drag the sculpture to rotate it while motion is enabled. Use the numbered navigation to move between the introduction, complaint composer, and atlas.
- The opening is a drifting particle field. Writing brings particles into the ribbon and changes its material from chrome toward glass. This reacts to the amount written; it is a visual interaction, not a confidence score or an assessment of the complaint.
- A new classification response sends a single burst of light through the glass and toward its suggested team. Results appear immediately, even when the local model responds too quickly to show a separate processing screen. Returning to the same receipt does not replay the burst. The animation does not delay the response or claim confirmed external delivery.
- Open the atlas to select one of the 11 product teams. The camera reframes that destination and its issue moons come from the actual catalog. Hover or focus an issue or its moon to highlight both; select one to keep it highlighted. The team directory in Workspace offers a conventional list view.
- All eleven destinations use live 3D meshes exported from the Blender artwork, with glass, reflections and lighting in the shared scene. Rendered icons remain in Workspace; turntables are available as a fallback and through `?turntables` for comparison.
- Navigation uses a chapter wipe with the View Transitions API where supported, while the WebGL scene stays live underneath. Reduced motion and unsupported browsers retain direct, accessible navigation. The header is clear at the top and gains a backdrop only after scrolling.
- Open Workspace for operational tools over the live scene, or press Cmd/Ctrl+K to search them. Dialogs support Tab navigation and Escape; a nested review dialog closes before its enclosing workspace. Activity charts use stored data.
- Use the Motion control to pause animation. The interface starts with motion disabled when the operating system requests reduced motion. If WebGL is unavailable, a CSS sculpture and accessible team buttons keep navigation and classification available. Desktop rendering keeps its bloom, particle count, and device resolution (up to 2x) throughout the demo. Moving between monitors updates pixel density without restarting the scene.
- The close-up artwork cache uses a 288 MiB estimate for decoded images plus mipmapped GPU copies, retiring unused sheets first. Visible artwork, incoming artwork, and sheets still fading remain protected, so transitions can briefly exceed that cache budget. This is not a limit on total browser or GPU memory; the atlas sheets, glass, and render targets are separate. Unused close-ups also expire after 20 seconds, including when motion is paused.

## Start locally

Use the project's Python virtual environment and a current Node.js installation compatible with the frontend's Vite version.

```sh
cd web
npm ci
cd ..
.venv/bin/python scripts/run_studio.py
```

Open **http://127.0.0.1:5173**. The Python bridge runs on **127.0.0.1:8100**, and Vite forwards the studio's API requests to it. Both services bind to loopback. Press Ctrl-C in the launcher terminal to stop both services, including the Node process started by npm. A running Streamlit app on port 8501 is left alone.

The launcher reads the repository's gitignored `.env` without printing credentials. It refuses production mode and requires frontend dependencies to be installed beforehand. It does not install packages, start an LLM provider, or turn on paid classification automatically. If a port is already occupied, stop the existing service you own or inspect that conflict before starting another copy.

The interface reports which classification pipeline is active. With no issue-service configuration, the existing local SVM remains the development pipeline. A polished preview or animated processing state is not evidence that an external LLM is connected.

## Data and access

The studio uses the configured complaint store through the Python bridge: SQLite for local development or Supabase when configured. Submitting a complaint creates a real record; testing should use synthetic text. Keep private tracking receipts private. Existing redaction rules still apply, but they cannot guarantee that all personal information is removed.

The Vite launcher is for local development. Keep ports 5173 and 8100 on loopback. For the built frontend, HTTPS, the internal issue service and persistent storage, use the separate [Azure deployment setup](../deploy/azure/README.md).

The existing Streamlit interface remains available through its own launcher:

```sh
.venv/bin/python scripts/run_local.py
```

## Verify changes

Build the frontend:

```sh
cd web
npm test
npm run build
```

From the repository root, run bridge tests:

```sh
.venv/bin/python -m pytest tests/test_web_api.py -q
```

The broader application and serving-service checks remain available:

```sh
.venv/bin/python scripts/verify_app.py
```

Use browser checks for focus behavior, reduced-motion preferences, mobile layouts, drawers, validation errors, and the transitions between editing and results. Keep real customer complaints and provider keys out of screenshots and reports.

For the desktop presentation, rehearse the field → complaint → result → atlas flow, team selection with Escape to return, Workspace with Cmd/Ctrl+K, and pause/resume. Resize between the laptop and presentation-monitor dimensions. The Vite development canvas exposes `data-render-settings` and `data-artwork-cache` for checking quality and cache retirement; these diagnostics are omitted from production builds. No change to the LLM or hosting setup is required for these rendering improvements.
