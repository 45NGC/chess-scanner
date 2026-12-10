# Roadmap

Implemented: English/Spanish shell, Android/iOS still-photo capture, image import, BoardSnap HTTP recognition,
explicit screenshot/photo mode and orientation, editable position, local game metadata,
position validation, full FEN/placement copy and a legal-move analysis board
with promotions, undo/redo and return to the original position, plus bounded local
Stockfish evaluation, best move and principal variation.

Next:
1. Test real images on Android, iOS and web against the configured backend.
2. Deploy BoardSnap with HTTPS, CORS, access controls and capacity limits.
3. Verify Stockfish runtime and lifecycle on physical Android/iOS devices and target browsers.
4. Consider persistent scan history and further export/UX improvements separately.
5. Revisit offline inference and printed diagrams as separate future work.

Photographic recognition remains experimental. Compatibility depends on the
server model and measured conditions; adding the Flutter client does not improve
recognition accuracy. Do not claim native mobile or unseen-style coverage without
verification. Keep corrections local unless the user explicitly requests upload.

Docker/HTTPS deployment preparation and Flutter production configuration are documented in [the server guide](SERVER.md). Public hosting, DNS, a real URL and phone checks remain pending.
