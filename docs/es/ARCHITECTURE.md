# Arquitectura

`lib/app/` contiene inicio, tema, idioma y traducciones. `features/home/` abre el
flujo de reconocimiento.

```text
features/scan/
  data/scan_image_picker.dart      cámara/galería y recuperación de origen Android
  data/boardsnap_client.dart       HTTP multipart, plazos, errores y validación
  domain/piece_placement.dart      lectura y generación de colocación canónica
  domain/reviewed_position.dart    borrador, comprobaciones y FEN de seis campos
  presentation/scan_page.dart      selección, vista previa, opciones y revisión
  presentation/position_review_form.dart  datos locales, FEN y acceso al análisis
features/analysis/
  domain/analysis_session.dart     movimientos legales y línea recorrible
  data/stockfish_*.dart           adaptadores nativo/web/no compatible
  domain/engine_evaluation.dart    evaluación para blancas y variante SAN legal
  domain/stockfish_controller.dart búsquedas limitadas, cancelación y recursos
  presentation/stockfish_panel.dart ciclo de vida, resultados y reintento
  presentation/analysis_page.dart  tablero, promoción, estado y navegación
shared/presentation/chess_board.dart  tablero canónico y marcas compartidas
```

image_picker proporciona bytes mediante XFile en Android, iOS y web. Al abrir
la pantalla se recuperan selecciones perdidas por Android. Solo pulsar Reconocer
sube la imagen. Hay una petición activa como máximo y salir cierra el cliente.

BoardSnap realiza detección, perspectiva, segmentación, orientación y clasificación.
Flutter gestiona selección de modo/vista, correcciones y copia. El tablero revisado
siempre sigue el orden a8–h1. No hay modelos locales, confianza por casilla ni
etiquetado de piezas de referencia. Hacer fotos está implementado en Android/iOS.
El formulario de revisión recoge los datos FEN y llama al validador del dominio
antes de exportar. La biblioteca `chess` aporta ataques y movimientos legales
en móvil y web; el dominio añade comprobaciones de material, enroque y captura
al paso. AnalysisSession recibe una revisión validada e inmutable y mantiene su
propio motor de reglas, cursor y línea de jugadas. Retroceder/avanzar restaura
todo el estado; jugar otra continuación sustituye las jugadas posteriores. La
pantalla de análisis no hace peticiones HTTP ni modifica la revisión.
Stockfish se ejecuta localmente mediante una capa UCI separada: motor ligero nativo
en Android/iOS y worker WASM de un hilo en web. Un controlador serializa búsquedas,
normaliza puntuaciones a blancas, valida la variante y cierra el motor al salir
o pasar a segundo plano. La búsqueda no se ejecuta en el isolate de interfaz.
El escaneo continuo sigue pendiente. Las fotos seleccionan modo fotografía y
se previsualizan antes de cualquier envío explícito.

`flutter analyze` y `flutter test` comprueban contrato multipart, errores, tiempos,
respuestas inválidas, orden de casillas, importación, edición y conservación de
correcciones al fallar. Los permisos, el selector nativo y la conexión deben
comprobarse también en dispositivos físicos.
