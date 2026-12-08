# Tablero de análisis

Reconoce una imagen, corrige las piezas y completa los datos de la partida. Cuando
la posición supera la validación, **Abrir tablero de análisis** abre una copia del
FEN completo revisado, con turno, enroques, casilla al paso y contadores. El tablero
muestra siempre las blancas abajo, igual que durante la revisión.

## Movimientos y navegación

- Toca una pieza del bando que mueve para mostrar sus destinos legales. Toca una
  casilla marcada para mover. Toca de nuevo la pieza seleccionada para desmarcarla,
  u otra pieza con movimientos del mismo bando para seleccionarla. Un movimiento
  ilegal no modifica la posición.
- El enroque estándar mueve el rey y la torre; selecciona el destino del rey (g1,
  c1, g8 o c8). Se respetan los derechos, las piezas en medio y las casillas atacadas.
- Las capturas al paso retiran el peón rival; el derecho caduca si no se utiliza.
- Al promocionar puedes elegir dama, torre, alfil o caballo, para ambos colores.
  Cancelar conserva el tablero y la línea; no se elige dama automáticamente.
- **Jugada anterior** y **Jugada siguiente** recorren la línea guardada. Restauran
  todos los campos del FEN. Siguiente solo se activa cuando hay una jugada guardada
  que repetir; no calcula ni inventa una continuación.
- **Volver a la posición original** restaura el FEN revisado exacto y conserva la
  línea para recorrerla. **Ir a la última jugada** lleva al final de esa línea.
- Toca una jugada de la lista para mostrar la posición después de ella. La ficha
  seleccionada indica el punto actual; el último movimiento se resalta en el tablero.
- Jugar un movimiento legal después de retroceder sustituye las jugadas posteriores.
  Se mantiene una única línea, sin árbol de variantes. Los movimientos inválidos o
  cancelados nunca recortan el historial.

Las jugadas usan notación SAN con el número de jugada original y el prefijo `...`
si empiezan moviendo negras. Las letras de piezas de SAN permanecen en inglés en
ambos idiomas. Se muestran turno, jaque, mate o ahogado y el FEN completo de la
posición actual. En mate o ahogado no hay movimientos legales, pero puedes recorrer
el historial. No se gestionan reclamaciones de tablas o adjudicación de repeticiones;
las posiciones con movimientos legales se pueden seguir explorando.

El análisis usa reglas locales y no envía imágenes, FEN ni jugadas a BoardSnap.
Conserva la posición revisada. La flecha de volver regresa a la revisión con las
correcciones y datos intactos. Cerrar la pantalla descarta la sesión de análisis;
abrirla otra vez comienza en la posición revisada. No hay historial persistente de
análisis ni rival automático. Stockfish aporta evaluación local acotada, mejor
jugada y variante principal; consulta [Stockfish](STOCKFISH.md).

## Implementación

`features/analysis/domain/analysis_session.dart` mantiene un motor privado `chess`,
el FEN original inmutable, una vista inmutable de la línea y su cursor. La sesión
solo acepta una `ReviewedPosition` capaz de producir un FEN validado. Aplica
movimientos generados como legales, registra SAN y números de jugada y deshace o
repite con el motor para restaurar enroques, capturas, promociones, captura al paso
y contadores. Una entrada inválida no puede modificar el historial ni saltar reglas.

`features/analysis/presentation/analysis_page.dart` gestiona selección, promoción y
navegación. `shared/presentation/chess_board.dart` dibuja el tablero canónico tanto
en revisión como en análisis. La revisión activa el acceso solo si la posición es
válida y no está procesándose. Los adaptadores Stockfish y su ciclo de vida se
describen en [Stockfish](STOCKFISH.md). El contrato HTTP BoardSnap no cambia.

## Pruebas

```bash
flutter analyze
flutter test
flutter build web --dart-define=BOARDSNAP_URL=https://TU-SERVIDOR
```

`analysis_session_test.dart` comprueba restauración del FEN, cambio de continuación,
movimientos ilegales o clavados, ambos enroques, captura de torre con derecho de
enroque, captura al paso de ambos colores, las ocho promociones, mate/ahogado y SAN
empezando negras. `analysis_page_test.dart` prueba el acceso desde revisión, la
conservación de sus datos, una pantalla de tamaño teléfono, destinos legales,
navegación, cancelación de promoción, mensajes inglés/español y ausencia de nuevas
peticiones de reconocimiento. Las pruebas existentes de revisión y escaneo cubren
el tablero compartido y las acciones bloqueadas durante el envío. Probar cámara/red
en un dispositivo físico y verificar el motor nativo siguen siendo tareas separadas.
