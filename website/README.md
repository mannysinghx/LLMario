# LLMario2 website

Single static page (HTML, CSS, JavaScript and icon) served by Caddy with strict
security headers (`Caddyfile`). No external scripts, fonts, analytics or trackers.

- Preview locally: `python3 -m http.server 8766 --bind 127.0.0.1 --directory website`
- Deploy: Railway builds `website/Dockerfile` (service root directory `website`).

The interactive chart uses `benchmarks.css` and `benchmarks.js`. The tables in
`benchmarks.js` contain [tokens per second, total milliseconds] pairs from the
three immutable CSV links in the page. Keep the streaming and worker datasets
separate. Check that every ratio uses unrounded medians and missing baselines
remain absent when adding measurements.
