# Chess Scanner

Despliegue HTTPS y configuración para el teléfono: [guía del servidor](docs/es/SERVER.md). Todavía quedan el alojamiento y la URL real de producción.

[English](README.md) | Español

Cliente Flutter de **BoardSnap** para Android, iOS y web. Permite hacer una foto
en Android/iOS o importar una
captura o fotografía de un tablero virtual, indicar modo y orientación, reconocer
la posición en el servidor Python, corregir cualquier casilla y copiar la
colocación de piezas o el FEN completo validado. Abre la posición revisada en un
tablero de análisis para jugar movimientos legales y recorrer las jugadas. Incluye
interfaz en inglés y español.

Necesita conexión con BoardSnap. Solo se sube la imagen al pulsar Reconocer.
El reconocimiento fotográfico sigue siendo experimental. No incluye tableros
físicos 3D, diagramas impresos, reconocimiento sin conexión ni cámara en directo.
No contiene pesos del modelo.

## Probar en local

En el repositorio **boardsnap**, con el extra HTTP y los modelos instalados:

```bash
.venv/bin/boardsnap-http --config data/manifests/local-trial-v1.json --model-root . --host 127.0.0.1 --port 8000 --allow-origin http://127.0.0.1:8080
```

En **chess-scanner**, desde otra terminal:

```bash
flutter pub get
flutter run -d chrome --web-hostname 127.0.0.1 --web-port 8080 --dart-define=BOARDSNAP_URL=http://127.0.0.1:8000
```

Elegir imagen → indicar captura/fotografía → blancas/negras abajo → Reconocer →
revisar. El resultado se muestra siempre con blancas abajo. Toca una casilla para
cambiar la pieza. Indica quién mueve y revisa enroques, captura al paso y
contadores. **Copiar FEN completo** se activa cuando la posición supera las
comprobaciones. También se conserva la copia separada de colocación. Consulta
[revisión de la posición](docs/es/POSITION_REVIEW.md) para conocer valores iniciales
y límites de la validación.
Si un nuevo intento falla, se conserva la posición revisada.

Pulsa **Abrir tablero de análisis**, toca una pieza y un destino marcado, y usa
Anterior/Siguiente o la lista de jugadas para navegar. **Volver a la posición
original** restaura el FEN revisado completo y conserva la línea. Jugar desde atrás
sustituye las jugadas posteriores. El análisis es local y no modifica la revisión.
Consulta [tablero de análisis](docs/es/ANALYSIS_BOARD.md). La evaluación con
Stockfish muestra automáticamente evaluación, mejor jugada y variante principal
de la posición actual. Consulta [integración Stockfish](docs/es/STOCKFISH.md).

La URL base no debe incluir `/v1/recognize`. Si falta, se muestra un error de
configuración. En el emulador Android usa `http://10.0.2.2:8000` en debug. En un
móvil físico utiliza una dirección accesible: `localhost` representa el propio
teléfono. En iOS ya está incluida la descripción de acceso a la fototeca; utiliza
HTTPS con certificado de confianza. No se han añadido excepciones ATS generales.

HTTP se admite para pruebas **debug** (permiso Android limitado a debug). En
release se exige HTTPS. Web necesita certificado de confianza y CORS para su
origen exacto. La app no desactiva la validación de certificados. El despliegue,
la autenticación y los límites de acceso del servidor son tareas aparte.

Ambas acciones de inicio abren directamente su selector y llevan a la misma
pantalla de reconocimiento. Al importar una imagen, elige explícitamente
**Captura de pantalla** o **Fotografía de una pantalla** para habilitar Reconocer;
la extensión no determina el tipo. Una nueva importación borra esa selección.
Las fotos de cámara seleccionan el modo fotografía automáticamente. Ambos modos
envían la orientación elegida por el mismo cliente HTTP y muestran la posición
canónica recibida sin volver a girarla.

## Hacer una foto (Android/iOS)

Pulsa **Hacer una foto** en inicio para abrir la cámara nativa. Haz y acepta la
foto y después revisa su vista previa. **Repetir foto** abre de nuevo la cámara;
cancelar conserva la imagen y el tablero revisado. Las fotos nuevas seleccionan
el modo **Fotografía de una pantalla** automáticamente. Indica la orientación y
pulsa **Reconocer** para subirla. Hacer o previsualizar una foto no la envía.

Si no hay cámara o el permiso está denegado/restringido se muestra un error;
puedes reintentar o elegir una imagen guardada. Si el permiso está bloqueado,
permítelo en los ajustes del dispositivo. iOS incluye `NSCameraUsageDescription`
y el permiso de fototeca existente; no se pide micrófono para fotos. Android usa
la cámara externa mediante image_picker y no necesita añadir CAMERA ni permisos
de almacenamiento. Solo se conserva localmente el origen mientras el selector
está activo, para recuperar la imagen y su modo al volver a abrir reconocimiento
si Android reinicia el proceso. Las fotos quedan en la caché del selector; esta
función no crea una galería permanente ni un historial.

La cámara de este flujo está disponible en Android/iOS. En web/escritorio sigue
la importación; no se incluye cámara en directo del navegador. Las cámaras y
permisos de un emulador pueden diferir del teléfono real. Sigue pendiente probar
el flujo nativo en dispositivos. Tras cambiar configuración o permisos nativos,
reinicia la app; hot reload no recompila la configuración iOS.

## Comprobaciones

```bash
flutter gen-l10n
flutter analyze
flutter test
flutter build web --dart-define=BOARDSNAP_URL=https://TU-SERVIDOR
```

Comparación opcional con CLI y servidor reales, usando las imágenes de desarrollo
existentes en BoardSnap y con el servidor arrancado:

```bash
flutter test test/boardsnap_live_test.dart --dart-define=BOARDSNAP_LIVE_URL=http://127.0.0.1:8000 --dart-define=BOARDSNAP_REPO=/home/nico/code/github/boardsnap
```

Sin ambas variables se omiten esas pruebas. Comparan una captura y un fallo de
detección fotográfica con la CLI; son regresiones, no evaluación independiente.
Quedan las comprobaciones del selector nativo, permisos y conexión en dispositivos
Android/iOS y navegador real.

## Estructura

- `lib/app/`: inicio, tema, idioma y traducciones ARB/Dart generadas.
- `lib/features/home/`: entrada al flujo.
- `lib/features/scan/data/`: cliente HTTP.
- `lib/features/scan/domain/`: colocación canónica, posición revisada y validación del FEN.
- `lib/features/scan/presentation/`: importación, opciones y revisión.
- `lib/features/analysis/`: movimientos legales, línea y pantalla de análisis.
- `lib/shared/presentation/`: tablero compartido con la revisión de piezas.
- `test/`: pruebas del cliente, widgets y servicio real opcional.

Documentación: [arquitectura](docs/es/ARCHITECTURE.md),
[contrato HTTP](docs/es/MODEL_CONTRACT.md), [hoja de ruta](docs/es/ROADMAP.md).
Edita los ARB y ejecuta `flutter gen-l10n`; no edites traducciones generadas.
