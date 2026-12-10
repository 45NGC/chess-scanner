# Servidor remoto de reconocimiento

[English](../en/SERVER.md) | Español

Para reconocer imágenes con el ordenador apagado, BoardSnap debe ejecutarse en
un servidor remoto accesible. Stockfish sigue siendo local. El repositorio Python
incluye Docker/Compose, Caddy y la guía bilingüe `docs/es/deployment.md`. Todavía
no hay servidor público ni dirección real de producción; el dominio de ejemplo
es un marcador de posición.

## Configurar el teléfono o una compilación de distribución

Copia `config/boardsnap.production.example.json` a
`config/boardsnap.production.json`. Sustituye `BOARDSNAP_URL` por la URL HTTPS
base del servidor desplegado, sin `/v1/recognize`. El archivo particular se ignora
en Git y no contiene secretos. Una clave incorporada a una app móvil/web tampoco
sería un secreto.

```bash
flutter devices
flutter run -d ID_DE_TU_TELEFONO --dart-define-from-file=config/boardsnap.production.json
flutter build apk --release --dart-define-from-file=config/boardsnap.production.json
flutter build web --dart-define-from-file=config/boardsnap.production.json
```

iOS se compila desde macOS usando el mismo archivo. Reinicia/recompila tras
cambiarlo: hot reload no sustituye la configuración de compilación. Los clientes
nativos no necesitan CORS; web necesita que el servidor autorice su origen exacto.
Se exige un certificado público de confianza. Se mantiene la validación TLS,
release rechaza HTTP y no hay excepciones ATS generales en iOS.

`GET https://TU_DOMINIO_REAL/healthz` devuelve `{"status":"ok"}` cuando los dos
modelos están cargados. Es una comprobación operativa, no un reconocimiento.
La app mantiene el multipart existente y la selección de modelo por modo en el
servidor. El éxito sigue devolviendo `piecePlacement` exclusivamente.

Las respuestas de saturación (`429`/`503`, incluido HTML de un proxy) muestran un
mensaje traducido para reintentar. Los fallos de pasarela (`502`/`504`) muestran
error del servidor o tiempo agotado. La app no reenvía imágenes silenciosamente:
el usuario decide cuándo reintentar. Se conserva el comportamiento de selección,
orientación y revisión de la posición.

## Probar fuera de la red de desarrollo

1. Comprobar la salud del servidor y el probe HTTPS/CLI del repositorio BoardSnap.
2. Instalar/ejecutar la compilación configurada en un Android/iOS físico.
3. Desactivar Wi-Fi y reconocer una captura y una fotografía conocidas con datos
   móviles; incluir ambas orientaciones.
4. Revisar la colocación, abrir análisis y comprobar Stockfish.
5. Probar imagen no admitida, desconexión y servidor ocupado.
6. Repetir con el ordenador apagado.

Quedan publicación, construcción del contenedor en el alojamiento final,
certificado público y pruebas desde el móvil hasta disponer de infraestructura.
El alojamiento anónimo de prueba no incorpora cuotas/autenticación de producción;
consulta la guía de despliegue de BoardSnap.
