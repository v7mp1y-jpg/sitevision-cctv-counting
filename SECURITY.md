# Security Policy

## Supported versions

| Version | Supported |
| --- | --- |
| 0.1.x | Yes |

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub's private
vulnerability reporting on this repository (Security tab, "Report a
vulnerability"), or by email to farhanalibaloch070@gmail.com.

Do not open a public issue for a security problem. Include the affected
file or command, the input that triggers it, and the impact you observed.
You will get an acknowledgement within a few days.

## Security model

SiteVision is a local command-line tool. It opens no network ports,
runs no server, sends no telemetry, and makes no outbound requests of
its own. The only network activity is whatever your video source does
(an RTSP camera you point it at) and the one-time model download
performed by Ultralytics when you use an official model name.

Hardening in place:

- **No shell, no eval, no pickle.** The codebase contains no
  `subprocess`, `os.system`, `eval`, `exec`, or pickle loading.
  YAML configs load through `yaml.safe_load` only.
- **Parameterized SQL.** SQLite writes use bound parameters, never
  string-built queries.
- **CSV formula injection is neutralized.** Exported cells starting
  with `=`, `+`, `-`, or `@` are quoted so spreadsheets treat them as
  text, not formulas.
- **Stream credentials are redacted.** RTSP URLs with embedded
  `user:password@` are masked before they can reach an error message
  or log.
- **Strict, capped config validation.** Config files are limited to
  1 MB, at most 64 zones and 64 lines, at most 256 points per polygon,
  coordinates must be normalized to [0, 1], and unknown classes fail
  at startup.
- **Input bounds.** Inference size is limited to 160-2048, frames
  above 8K are rejected, and frame counts are capped.
- **Weights are local-only.** `--weights` accepts a local `.pt` file
  or an official model name and rejects remote URLs. Model files can
  execute code inside ML runtimes, so only load weights you trust.
- **Least-privilege container.** The Docker image runs as a non-root
  user with a minimal build context (`.dockerignore` excludes data,
  secrets, and weights).
- **Secrets hygiene.** `.gitignore` blocks env files, keys, and
  credential files. CI runs with read-only repository permissions,
  and dependencies are monitored by Dependabot.

## Operator guidance

- Treat config files, video files, and model weights from untrusted
  sources as untrusted input. SiteVision validates configs strictly,
  but video decoding happens inside OpenCV/FFmpeg, so keep those
  updated.
- Keep RTSP credentials out of shell history and shared configs.
  Prefer camera accounts with view-only permissions.
- Run the container with a read-only input mount where possible, and
  write outputs to a dedicated directory.
- Review `events.csv` in a spreadsheet safely: exports are already
  formula-neutralized, but treat any CSV from another source with care.
