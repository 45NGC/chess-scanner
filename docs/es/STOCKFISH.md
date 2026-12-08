# Integración de Stockfish

La pantalla de análisis evalúa automáticamente la posición mostrada. Stockfish
se ejecuta localmente: `multistockfish` 0.7.1 / light 0.2.1 en Android e iOS y
Stockfish.js 19.0.1 lite-single WASM incluido en la web, dentro de un worker
separado. En escritorio nativo se muestra que no está disponible, conservando
los movimientos legales. Los motores ligeros reducen tamaño a cambio de algo
de fuerza; no se garantiza que móvil y web produzcan valores idénticos.

El reconocimiento sigue enviando una imagen a BoardSnap. Stockfish no envía FEN
ni jugadas a ese servicio ni a un motor remoto. No necesita servidor ni clave API.
Los archivos web se sirven con la app, sin descargarlos de un CDN durante su uso.

## Resultados

- La evaluación siempre usa el punto de vista de blancas: positivo favorece a
  blancas y negativo a negras. Los centipeones se muestran como peones (`+0.35`).
- `+M3` indica mate de blancas en tres; `-M2`, mate de negras en dos. Son estimaciones
  a la profundidad mostrada, no garantías.
- Mejor jugada y variante principal usan SAN. Se muestran hasta doce medias
  jugadas. Se comprueba que cada movimiento de la variante sea legal en la posición
  actual, incluyendo enroque, captura al paso y promociones distintas de dama.
- Solo se aceptan la variante principal y las evaluaciones exactas; las otras
  variantes MultiPV, cotas y mensajes de diagnóstico no sustituyen la evaluación.
- Mover, retroceder, avanzar o elegir una jugada borra los resultados anteriores y
  solicita otra búsqueda. Se envían el FEN original y las jugadas hasta el cursor,
  conservando el historial de la línea de análisis.
- La mejor jugada es una sugerencia, no se juega automáticamente. En mate o ahogado
  no se inicia búsqueda ni hay sugerencia. Si falla el motor, puedes seguir usando
  el tablero; Reintentar análisis inicia otro motor cuando es necesario.

## Recursos y ciclo de vida

`StockfishController` fija un hilo de búsqueda, 16 MiB de tabla hash, MultiPV 1,
profundidad máxima 20 y `go movetime 2000`. La búsqueda acaba al alcanzar el primer
límite. La tabla hash no limita la memoria total: WASM, NNUE, bibliotecas nativas,
Flutter y los hilos auxiliares también necesitan recursos.

Los cambios de posición esperan 150 ms para agrupar pulsaciones rápidas. Solo hay
una búsqueda activa. Una petición nueva invalida de inmediato la salida anterior
y envía `stop`; la siguiente espera el `bestmove` previo, porque UCI no incluye
identificadores de petición. Se omiten posiciones intermedias en cola y se limita
la publicación de resultados en pantalla a una actualización cada 100 ms.

El inicio/protocolo tiene un límite de 15 segundos; la biblioteca nativa incorpora
además su propio tiempo máximo. La finalización de búsqueda tiene un vigilante de
cinco segundos. Si caduca, se rompe la salida o llega una mejor jugada ilegal, se
cierra el adaptador y se ofrece reintentar. El error se muestra antes de esperar
a que termine la liberación de recursos.

Salir del análisis cancela temporizadores y suscripciones, detiene la búsqueda y
cierra el motor nativo o termina el worker, incluso durante su inicio. Pasar a
inactivo/oculto/segundo plano también detiene el trabajo y libera el motor; volver
al primer plano evalúa la última posición. El cierre y reapertura nativos se
serializan para esperar a que quede libre la instancia anterior. La biblioteca
limita la espera de un motor nativo que no responde; un fallo nativo excepcional
puede exigir reiniciar la app.

## Compilación y distribución

```bash
flutter pub get
python3 tool/verify_stockfish_web.py
flutter analyze
flutter test
flutter build web --dart-define=BOARDSNAP_URL=https://TU-SERVIDOR
flutter build apk --debug --target-platform android-arm64
```

`web/stockfish/` contiene JavaScript, WASM, licencia GPL y un manifiesto con hashes
SHA-256. Añaden aproximadamente 1,9 MB sin comprimir. Son archivos necesarios para
publicar la web y deben incluirse en Git. Para restaurar los bytes exactos fijados,
usa `python3 tool/verify_stockfish_web.py --download`. Python solo es necesario para
esa herramienta opcional, no para ejecutar la app Flutter.

Sirve toda la compilación web, incluyendo `stockfish/`, con el tipo MIME
`application/wasm` para `.wasm`. El worker respeta la URL base, también en despliegues
en un subdirectorio. Este motor de un hilo no necesita SharedArrayBuffer ni
cabeceras COOP/COEP. Se requiere un navegador con WebAssembly y permiso para el
worker del mismo origen; una CSP restrictiva debe permitir ese worker y WASM.

El plugin nativo incluye su NNUE ligera; no descarga modelos durante el uso. El
mínimo iOS actual es 13.0, compatible con el paquete. Compilar y probar iOS requiere
macOS/Xcode y no se ha hecho en este equipo Linux. Consulta los
[avisos de terceros](../../THIRD_PARTY_NOTICES.md) para fuentes y licencia.

## Comprobaciones

- `stockfish_test.dart`: perspectiva de puntuación, mate, variante legal, límites,
  salida antigua, serialización, navegación rápida, ciclo de vida, cambios durante
  el arranque, tiempos de espera, cierre y reintento.
- `stockfish_panel_test.dart`: presentación traducida, conservación del tablero,
  actualización al mover, cierre en búsqueda, segundo plano y tablero usable con errores.
- Se conservan las pruebas de movimientos y peticiones a BoardSnap; las dos pruebas
  con servicio real siguen siendo opcionales.

La prueba del worker real en Chrome produjo evaluación a profundidad 20 y una mejor
jugada legal. Otra comprobación usó la app Flutter compilada con una respuesta
BoardSnap simulada y Stockfish real: mostró evaluación/mejor jugada/variante, inició
otra búsqueda tras e2-e4, envió stop y terminó el worker al regresar a revisión,
sin errores de página. El APK debug Android arm64 compila. Quedan pruebas de ejecución nativa
en Android/iOS, batería y sesiones largas de navegación en dispositivos reales.
