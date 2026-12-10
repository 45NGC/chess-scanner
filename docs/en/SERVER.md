# Remote recognition server

English | [Español](../es/SERVER.md)

BoardSnap must run on a reachable remote server for recognition to work with the
development computer switched off. Stockfish analysis remains local. The Python
repository contains Docker/Compose and Caddy deployment files and the bilingual
`docs/en/deployment.md` runbook. No public server or real production address has
yet been supplied; the example domain is a placeholder.

## Configure a phone or release build

Copy `config/boardsnap.production.example.json` to
`config/boardsnap.production.json`. Replace `BOARDSNAP_URL` with the deployed HTTPS
base URL, without `/v1/recognize`. The local file is ignored by Git; it contains no
server secret. An API key embedded in a mobile/web build would not be a secret.

```bash
flutter devices
flutter run -d YOUR_PHONE_ID --dart-define-from-file=config/boardsnap.production.json
flutter build apk --release --dart-define-from-file=config/boardsnap.production.json
flutter build web --dart-define-from-file=config/boardsnap.production.json
```

Build iOS on macOS with the same define file. Restart/rebuild after changing it;
hot reload does not replace compile-time configuration. Native clients do not
need CORS; web does, using the exact deployed web origin on the Python server.
A publicly trusted certificate is required. Certificate verification stays enabled,
release builds reject HTTP and there are no general iOS ATS exceptions.

`GET https://YOUR_REAL_DOMAIN/healthz` returns `{"status":"ok"}` when both models
are loaded. It is an operational check, not a recognition result. The application
continues using the existing multipart contract and server-side per-mode model
selection. Successful recognition still returns only `piecePlacement`.

Busy responses (`429`/`503`, including HTML from a proxy) produce a localized retry
message. Gateway errors (`502`/`504`) produce a server/timeout message. Uploads are
not silently retried; the user decides when to resend the image. Existing image,
orientation and position-review behavior is unchanged.

## Test outside the development network

1. Check server health and the BoardSnap repository's HTTPS/CLI parity probe.
2. Install/run the configured build on a physical Android/iOS device.
3. Turn off Wi-Fi and recognize a known screenshot and phone photograph over
   mobile data, including both board orientations.
4. Review the placement, open analysis and check Stockfish.
5. Verify an unsupported image, loss of connectivity, and a busy service.
6. Repeat with the development computer switched off.

Public deployment, the container build on the final host, public TLS issuance and
physical-phone tests remain pending infrastructure. Anonymous trial hosting is
not a production quota/authentication system; see the BoardSnap deployment guide.
