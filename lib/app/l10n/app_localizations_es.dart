// ignore: unused_import
import 'package:intl/intl.dart' as intl;
import 'app_localizations.dart';

// ignore_for_file: type=lint

/// The translations for Spanish Castilian (`es`).
class AppLocalizationsEs extends AppLocalizations {
  AppLocalizationsEs([String locale = 'es']) : super(locale);

  @override
  String get appTitle => 'Chess Scanner';

  @override
  String get homeHeadline => 'Escanea una posición de ajedrez';

  @override
  String get homeDescription =>
      'Haz una foto de un tablero virtual o elige una imagen guardada. Reconoce la posición con BoardSnap y revisa las piezas.';

  @override
  String get homePrivacyDescription =>
      'El reconocimiento necesita conexión y envía la imagen seleccionada al servidor BoardSnap configurado.';

  @override
  String get homeDevelopmentStatus =>
      'Ya puedes hacer fotos en Android/iOS, importar imágenes, revisar la posición, exportar el FEN y analizar con Stockfish. El escaneo en directo y los diagramas impresos siguen pendientes.';

  @override
  String get homeCameraAction => 'Hacer una foto';

  @override
  String get homeImportAction => 'Elegir imagen';

  @override
  String get homeNextStep =>
      'Haz una foto o elige una imagen, indica qué color está abajo y reconoce y revisa la posición.';

  @override
  String get languageMenuTooltip => 'Cambiar idioma';

  @override
  String get languageEnglish => 'Inglés';

  @override
  String get languageSpanish => 'Español';

  @override
  String get scanTitle => 'Reconocer con BoardSnap';

  @override
  String get scanUploadNotice =>
      'Al pulsar Reconocer se enviará esta imagen al servidor BoardSnap configurado. El modo fotografía es experimental; revisa todas las piezas.';

  @override
  String get scanChooseInputType => 'Selecciona captura o fotografía';

  @override
  String get scanInputType => 'Tipo de imagen';

  @override
  String get scanDigital => 'Captura de pantalla';

  @override
  String get scanPhoto => 'Fotografía de una pantalla';

  @override
  String get scanOrientation => 'Vista del tablero';

  @override
  String get scanWhiteBottom => 'Blancas abajo';

  @override
  String get scanBlackBottom => 'Negras abajo';

  @override
  String get scanOrientationHelp =>
      'Describe la vista de la imagen, no quién tiene el turno.';

  @override
  String get scanRecognize => 'Reconocer';

  @override
  String get scanWorking => 'Procesando… Puedes volver atrás para cancelar.';

  @override
  String get scanReview =>
      'Revisa la posición (blancas abajo). Toca una casilla para cambiar su pieza.';

  @override
  String get scanEmpty => 'Vacía';

  @override
  String get scanCopy => 'Copiar colocación de piezas';

  @override
  String get scanCopied => 'Colocación de piezas copiada';

  @override
  String get scanConfigurationError =>
      'Configura BOARDSNAP_URL con la dirección del servidor antes de iniciar la app.';

  @override
  String get scanBoardNotFound =>
      'No se encontró un tablero completo compatible. Prueba con una imagen más clara que muestre todo el tablero.';

  @override
  String get scanImageError =>
      'No se pudo procesar la imagen. Elige un PNG o JPEG válido con un tablero virtual completo.';

  @override
  String get scanSizeError =>
      'La imagen supera los 20 MiB. Elige una imagen más pequeña.';

  @override
  String get scanServiceBusy =>
      'BoardSnap está ocupado. Espera un momento y vuelve a intentarlo.';

  @override
  String get scanTimeout =>
      'El servidor ha tardado demasiado. Vuelve a intentarlo.';

  @override
  String get scanNetworkError =>
      'No se pudo conectar con BoardSnap. Comprueba la conexión y la dirección del servidor y vuelve a intentarlo.';

  @override
  String get scanResponseError =>
      'BoardSnap devolvió una respuesta inesperada. Comprueba que el servidor utiliza el contrato compatible.';

  @override
  String get scanPickerError =>
      'No se pudo abrir la imagen. Comprueba el acceso a las fotos y vuelve a intentarlo.';

  @override
  String get scanServerError =>
      'BoardSnap no pudo procesar la solicitud. Inténtalo más tarde.';

  @override
  String get scanRetake => 'Repetir foto';

  @override
  String get scanCameraPermission =>
      'El acceso a la cámara está denegado o restringido. Permítelo en los ajustes del dispositivo o elige una imagen guardada.';

  @override
  String get scanCameraUnavailable =>
      'Puedes hacer fotos desde la app Android o iOS si el dispositivo tiene cámara. También puedes elegir una imagen guardada.';

  @override
  String get positionDetails => 'Datos de la posición';

  @override
  String get positionMetadataHelp =>
      'Indica quién mueve y revisa los datos de la partida. Estos valores no se pueden deducir de la imagen.';

  @override
  String get positionTurn => 'Quién mueve';

  @override
  String get positionChooseTurn => 'Selecciona blancas o negras';

  @override
  String get positionWhite => 'Blancas';

  @override
  String get positionBlack => 'Negras';

  @override
  String get positionCastling => 'Derechos de enroque';

  @override
  String get positionCastlingHelp =>
      'Activa solo los derechos que sepas que se conservan: el rey y esa torre no deben haberse movido nunca. Las piezas en medio o el jaque no eliminan el derecho. Por defecto: ninguno.';

  @override
  String get positionWhiteKingSide => 'Blancas · corto (O-O)';

  @override
  String get positionWhiteQueenSide => 'Blancas · largo (O-O-O)';

  @override
  String get positionBlackKingSide => 'Negras · corto (O-O)';

  @override
  String get positionBlackQueenSide => 'Negras · largo (O-O-O)';

  @override
  String get positionEnPassant => 'Casilla de captura al paso';

  @override
  String get positionNone => 'Ninguna';

  @override
  String get positionEnPassantHelp =>
      'Elige una casilla solo si la última jugada fue un avance de peón de dos casillas. El FEN registra la casilla intermedia, aunque no sea posible capturar. Deja Ninguna si lo desconoces.';

  @override
  String get positionHalfmove => 'Medias jugadas sin peón ni captura (0–9999)';

  @override
  String get positionFullmove => 'Número de jugada (1–9999)';

  @override
  String get positionCountersHelp =>
      'Valores iniciales: 0 medias jugadas y jugada 1. Cámbialos si los conoces; afectan a las reglas de tablas. Tras mover un peón o capturar, el contador de medias jugadas es 0.';

  @override
  String get positionValid =>
      'La posición supera las comprobaciones para analizar.';

  @override
  String get positionCopyFen => 'Copiar FEN completo';

  @override
  String get positionCopied => 'FEN completo copiado';

  @override
  String get positionPlacementError =>
      'El tablero debe tener 64 casillas válidas.';

  @override
  String get positionTurnError => 'Indica quién mueve.';

  @override
  String get positionKingsError =>
      'Debe haber exactamente un rey de cada color.';

  @override
  String get positionAdjacentKingsError =>
      'Los reyes no pueden estar en casillas contiguas.';

  @override
  String get positionPawnRanksError =>
      'No puede haber peones en las filas 1 u 8. Corrige la pieza o su casilla.';

  @override
  String get positionMaterialError =>
      'Hay demasiadas piezas o peones, o más promociones de las que permiten los peones ausentes.';

  @override
  String get positionCastlingError =>
      'Un derecho de enroque seleccionado requiere al rey y su torre en sus casillas originales.';

  @override
  String get positionEnPassantError =>
      'La casilla al paso debe corresponder a un avance legal previo de peón de dos casillas, con el contador de medias jugadas en 0.';

  @override
  String get positionCountersError =>
      'Introduce un contador de medias jugadas entre 0 y 9999 y un número de jugada entre 1 y 9999.';

  @override
  String get positionOppositeCheckError =>
      'El bando que acaba de mover no puede tener a su rey en jaque. Revisa las piezas y quién mueve.';

  @override
  String get positionImpossibleCheckError =>
      'Tres o más piezas no pueden dar jaque a la vez. Revisa las piezas.';

  @override
  String get analysisOpen => 'Abrir tablero de análisis';

  @override
  String get analysisTitle => 'Análisis de la posición';

  @override
  String get analysisHelp =>
      'Las blancas están abajo. Toca una pieza y después una casilla marcada para realizar un movimiento legal.';

  @override
  String get analysisWhiteToMove => 'Mueven blancas';

  @override
  String get analysisBlackToMove => 'Mueven negras';

  @override
  String get analysisCheck => 'Jaque';

  @override
  String get analysisCheckmate => 'Jaque mate';

  @override
  String get analysisStalemate => 'Ahogado';

  @override
  String get analysisOriginal => 'Volver a la posición original';

  @override
  String get analysisBack => 'Jugada anterior';

  @override
  String get analysisForward => 'Jugada siguiente';

  @override
  String get analysisEnd => 'Ir a la última jugada';

  @override
  String get analysisHistory => 'Jugadas';

  @override
  String get analysisNoMoves => 'Todavía no hay jugadas.';

  @override
  String get analysisBranchHelp =>
      'Jugar una continuación tras retroceder sustituye las jugadas posteriores. Volver a la posición original conserva la línea para recorrerla de nuevo.';

  @override
  String get analysisPromotion => 'Elige la pieza de promoción';

  @override
  String get analysisQueen => 'Dama';

  @override
  String get analysisRook => 'Torre';

  @override
  String get analysisBishop => 'Alfil';

  @override
  String get analysisKnight => 'Caballo';

  @override
  String get analysisCancel => 'Cancelar';

  @override
  String get engineStarting => 'Iniciando motor…';

  @override
  String get engineSearching => 'Analizando posición…';

  @override
  String get engineComplete => 'Análisis terminado';

  @override
  String get enginePaused => 'Análisis pausado en segundo plano.';

  @override
  String get engineNoMoves => 'No hay movimientos legales en esta posición.';

  @override
  String get engineError =>
      'Stockfish no pudo terminar. Puedes reintentarlo o seguir moviendo piezas.';

  @override
  String get engineUnsupported =>
      'Stockfish está disponible en Android, iOS y web.';

  @override
  String get engineEvaluation => 'Evaluación';

  @override
  String get engineBestMove => 'Mejor jugada';

  @override
  String get engineVariation => 'Variante principal';

  @override
  String get engineDepth => 'Profundidad';

  @override
  String get engineRetry => 'Reintentar análisis';

  @override
  String get engineResources =>
      'Motor local · 1 hilo de búsqueda · 16 MiB de tabla hash · hasta 2 s por posición. Los valores positivos favorecen a blancas; los negativos, a negras. M indica mate.';
}
