# Revisión de la posición y FEN completo

Tras reconocer una imagen, toca cualquier casilla para sustituir o quitar su
pieza. El tablero revisado conserva el orden canónico de a8 a h1, con blancas
abajo, independientemente de la orientación enviada a BoardSnap. **Quién mueve**
es una elección distinta y obligatoria.

Los datos de la partida se guardan localmente en la revisión. BoardSnap sigue
recibiendo únicamente imagen, modo y vista, y devuelve solo `piecePlacement`.

## Datos y valores iniciales

- **Quién mueve:** inicialmente sin seleccionar. Elige blancas o negras; la vista
  del tablero no proporciona este dato.
- **Derechos de enroque:** inicialmente ninguno. Activa cada derecho de ajedrez
  estándar solo si ese rey y esa torre no se han movido nunca. Que las piezas estén
  en sus casillas originales es necesario, pero no demuestra que conserven el
  derecho. Las piezas en medio o un jaque no eliminan ese derecho; afectan a poder
  enrocar en la jugada actual.
- **Captura al paso:** inicialmente Ninguna. Las opciones corresponden al turno y
  la geometría del tablero. Selecciona una solo si la última jugada fue ese avance
  de peón de dos casillas. Es la casilla intermedia, no el destino del peón. El FEN
  conserva esa casilla aunque no haya un peón vecino que pueda capturar o esté
  clavado. No se reconstruye el historial desconocido. Cambiar piezas o turno puede
  invalidar la casilla elegida; seguirá visible hasta corregirla o quitarla.
- **Contadores:** inicialmente 0 medias jugadas y jugada 1. Se pueden editar
  (0–9999 y 1–9999 respectivamente). El primero cuenta medias jugadas desde el
  último movimiento de peón o captura y afecta a las reglas de tablas; el número
  de jugada aumenta tras mover negras. Son suposiciones para un análisis nuevo,
  no datos reconocidos del historial.

Por ejemplo, tras confirmar expresamente el turno y los cuatro derechos de enroque:

```text
rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1
```

**Copiar FEN completo** exporta los seis campos solo si la validación pasa. La acción
separada **Copiar colocación de piezas** conserva el primer campo revisado, incluso
mientras corriges una posición inválida. **Abrir tablero de análisis** utiliza
las mismas comprobaciones, conserva una copia de los seis campos del FEN y abre
una sesión local de movimientos legales. Volver de análisis conserva el tablero
revisado y sus datos. Consulta [tablero de análisis](ANALYSIS_BOARD.md). La
evaluación con Stockfish ya está [integrada](STOCKFISH.md).

## Comprobaciones

`ReviewedPosition` es independiente de los widgets y comprueba:

- 64 casillas válidas, exactamente un rey de cada color y reyes no contiguos.
- Ningún peón en las filas 1 u 8; máximo de ocho peones y dieciséis piezas por bando.
- Suficientes peones ausentes para las promociones mínimas necesarias. Los alfiles
  sobre casillas del mismo color se cuentan por separado.
- Los derechos de enroque seleccionados requieren el rey y su torre en las
  casillas originales del ajedrez estándar. Chess960 y otras variantes quedan fuera.
- Contadores enteros dentro de los intervalos admitidos.
- El rey del bando que acaba de mover no está atacado. El jaque al bando que mueve,
  el mate, el ahogado y el material insuficiente son válidos para analizar. Se
  rechazan tres o más piezas dando jaque simultáneamente.
- La casilla al paso corresponde al turno y fila, está vacía, tiene el peón rival
  detrás y su casilla de origen libre; el contador de medias jugadas debe ser 0.
  Se reconstruye el avance previo de dos casillas y se comprueba que fuera legal,
  incluyendo la seguridad de los reyes.

La biblioteca `chess` aporta detección de ataques y generación de movimientos
legales en móvil y web. El dominio realiza comprobaciones explícitas antes de
cargar la posición en ese motor. La validación comprueba coherencia estática para
analizar; no demuestra toda la historia desde la posición inicial ni deduce los
derechos históricos de enroque, el número de jugada, repeticiones o capturas previas.

Las correcciones se validan de inmediato y bloquean la exportación del FEN completo
mientras haya errores. Cambiar piezas o fallar/cancelar una petición conserva los
datos. Una imagen nueva aceptada elimina la revisión previa; un reconocimiento
correcto reinicia los datos con los valores anteriores. Durante el reconocimiento
se desactivan la edición y la copia del FEN completo.

## Pruebas

```bash
flutter analyze
flutter test
flutter build web --dart-define=BOARDSNAP_URL=https://TU-SERVIDOR
```

`reviewed_position_test.dart` cubre posiciones válidas e inválidas, jaques,
promociones, enroques, captura al paso y FEN exacto. `position_review_flow_test.dart`
comprueba correcciones de piezas, datos, contenido del portapapeles, conservación
tras errores, reinicios, controles ocupados y mensajes en inglés/español. Sigue
siendo necesario probar el flujo completo de cámara y red en dispositivos físicos.
