// ignore: unused_import
import 'package:intl/intl.dart' as intl;
import 'app_localizations.dart';

// ignore_for_file: type=lint

/// The translations for English (`en`).
class AppLocalizationsEn extends AppLocalizations {
  AppLocalizationsEn([String locale = 'en']) : super(locale);

  @override
  String get appTitle => 'Chess Scanner';

  @override
  String get homeHeadline => 'Scan a chess position';

  @override
  String get homeDescription =>
      'Take a photo of a virtual chessboard or choose an existing image. Recognize the position with BoardSnap and review the pieces.';

  @override
  String get homePrivacyDescription =>
      'Recognition requires an internet connection and sends the selected image to your configured BoardSnap server.';

  @override
  String get homeDevelopmentStatus =>
      'Photo capture on Android/iOS, image import, position review, FEN export and Stockfish analysis are available. Live scanning and printed diagrams are still pending.';

  @override
  String get homeCameraAction => 'Take a photo';

  @override
  String get homeImportAction => 'Choose image';

  @override
  String get homeNextStep =>
      'Take a photo or choose an image, indicate which side is at the bottom, then recognize and review the position.';

  @override
  String get languageMenuTooltip => 'Change language';

  @override
  String get languageEnglish => 'English';

  @override
  String get languageSpanish => 'Spanish';

  @override
  String get scanTitle => 'Recognize with BoardSnap';

  @override
  String get scanUploadNotice =>
      'Pressing Recognize sends this image to the configured BoardSnap server. Phone photographs are experimental; review every piece.';

  @override
  String get scanChooseInputType => 'Select screenshot or phone photo';

  @override
  String get scanInputType => 'Image type';

  @override
  String get scanDigital => 'Screenshot';

  @override
  String get scanPhoto => 'Phone photo of a screen';

  @override
  String get scanOrientation => 'Board view';

  @override
  String get scanWhiteBottom => 'White at the bottom';

  @override
  String get scanBlackBottom => 'Black at the bottom';

  @override
  String get scanOrientationHelp =>
      'This describes the image view, not whose turn it is.';

  @override
  String get scanRecognize => 'Recognize';

  @override
  String get scanWorking => 'Processing… You can go back to cancel.';

  @override
  String get scanReview =>
      'Review the position (White at the bottom). Tap a square to change its piece.';

  @override
  String get scanEmpty => 'Empty';

  @override
  String get scanCopy => 'Copy piece placement';

  @override
  String get scanCopied => 'Piece placement copied';

  @override
  String get scanConfigurationError =>
      'Configure BOARDSNAP_URL with the server address before starting the app.';

  @override
  String get scanBoardNotFound =>
      'No supported complete board was found. Try a clearer image with the whole board visible.';

  @override
  String get scanImageError =>
      'The image could not be processed. Choose a valid PNG or JPEG with a complete virtual board.';

  @override
  String get scanSizeError =>
      'The image exceeds 20 MiB. Choose a smaller image.';

  @override
  String get scanServiceBusy =>
      'BoardSnap is busy. Wait a moment and try again.';

  @override
  String get scanTimeout => 'The server took too long. Try again.';

  @override
  String get scanNetworkError =>
      'Could not reach BoardSnap. Check your connection and server address, then try again.';

  @override
  String get scanResponseError =>
      'BoardSnap returned an unexpected response. Check that the server uses the supported contract.';

  @override
  String get scanPickerError =>
      'Could not open the image. Check photo access and try again.';

  @override
  String get scanServerError =>
      'BoardSnap could not process the request. Try again later.';

  @override
  String get scanRetake => 'Retake photo';

  @override
  String get scanCameraPermission =>
      'Camera access is denied or restricted. Allow access in your device settings, or choose an existing image.';

  @override
  String get scanCameraUnavailable =>
      'Taking photos is available in the Android and iOS app when a camera is available. You can choose an existing image instead.';

  @override
  String get positionDetails => 'Position details';

  @override
  String get positionMetadataHelp =>
      'Select whose turn it is and review the game data. These values cannot be determined from the image.';

  @override
  String get positionTurn => 'Side to move';

  @override
  String get positionChooseTurn => 'Select White or Black';

  @override
  String get positionWhite => 'White';

  @override
  String get positionBlack => 'Black';

  @override
  String get positionCastling => 'Castling rights';

  @override
  String get positionCastlingHelp =>
      'Enable only rights you know still exist: the king and that rook must never have moved. Blocked squares or check do not remove a right. Default: none.';

  @override
  String get positionWhiteKingSide => 'White · kingside (O-O)';

  @override
  String get positionWhiteQueenSide => 'White · queenside (O-O-O)';

  @override
  String get positionBlackKingSide => 'Black · kingside (O-O)';

  @override
  String get positionBlackQueenSide => 'Black · queenside (O-O-O)';

  @override
  String get positionEnPassant => 'En passant target square';

  @override
  String get positionNone => 'None';

  @override
  String get positionEnPassantHelp =>
      'Choose a target only if the last move was a two-square pawn advance. FEN records the square passed over, even if no capture is possible. Leave None if unknown.';

  @override
  String get positionHalfmove => 'Halfmove clock (0–9999)';

  @override
  String get positionFullmove => 'Fullmove number (1–9999)';

  @override
  String get positionCountersHelp =>
      'Defaults: 0 halfmoves and move 1. Change them if known; they affect draw rules. After a pawn move or capture, the halfmove clock is 0.';

  @override
  String get positionValid => 'Position passes the analysis checks.';

  @override
  String get positionCopyFen => 'Copy full FEN';

  @override
  String get positionCopied => 'Full FEN copied';

  @override
  String get positionPlacementError => 'The board must have 64 valid squares.';

  @override
  String get positionTurnError => 'Select whose turn it is.';

  @override
  String get positionKingsError =>
      'There must be exactly one king of each color.';

  @override
  String get positionAdjacentKingsError =>
      'The kings cannot be on adjacent squares.';

  @override
  String get positionPawnRanksError =>
      'Pawns cannot be on rank 1 or 8. Correct the piece or its square.';

  @override
  String get positionMaterialError =>
      'Too many pieces or pawns, or more promotions than missing pawns allow.';

  @override
  String get positionCastlingError =>
      'A selected castling right requires its king and rook on their original squares.';

  @override
  String get positionEnPassantError =>
      'The en passant target must match a legal preceding double pawn push, with a halfmove clock of 0.';

  @override
  String get positionCountersError =>
      'Enter a halfmove clock from 0 to 9999 and a move number from 1 to 9999.';

  @override
  String get positionOppositeCheckError =>
      'The side that just moved cannot have its king in check. Check the pieces and whose turn it is.';

  @override
  String get positionImpossibleCheckError =>
      'Three or more pieces cannot give check at the same time. Review the pieces.';

  @override
  String get analysisOpen => 'Open analysis board';

  @override
  String get analysisTitle => 'Position analysis';

  @override
  String get analysisHelp =>
      'White is at the bottom. Tap a piece, then a marked square to make a legal move.';

  @override
  String get analysisWhiteToMove => 'White to move';

  @override
  String get analysisBlackToMove => 'Black to move';

  @override
  String get analysisCheck => 'Check';

  @override
  String get analysisCheckmate => 'Checkmate';

  @override
  String get analysisStalemate => 'Stalemate';

  @override
  String get analysisOriginal => 'Return to original position';

  @override
  String get analysisBack => 'Previous move';

  @override
  String get analysisForward => 'Next move';

  @override
  String get analysisEnd => 'Go to the last move';

  @override
  String get analysisHistory => 'Moves';

  @override
  String get analysisNoMoves => 'No moves yet.';

  @override
  String get analysisBranchHelp =>
      'Playing a move after going back replaces the following moves. Returning to the original position keeps the line available to replay.';

  @override
  String get analysisPromotion => 'Choose a promotion piece';

  @override
  String get analysisQueen => 'Queen';

  @override
  String get analysisRook => 'Rook';

  @override
  String get analysisBishop => 'Bishop';

  @override
  String get analysisKnight => 'Knight';

  @override
  String get analysisCancel => 'Cancel';

  @override
  String get engineStarting => 'Starting engine…';

  @override
  String get engineSearching => 'Analysing position…';

  @override
  String get engineComplete => 'Analysis complete';

  @override
  String get enginePaused => 'Analysis paused in the background.';

  @override
  String get engineNoMoves => 'No legal moves in this position.';

  @override
  String get engineError =>
      'Stockfish could not finish. You can retry or continue moving pieces.';

  @override
  String get engineUnsupported =>
      'Stockfish is available on Android, iOS and web.';

  @override
  String get engineEvaluation => 'Evaluation';

  @override
  String get engineBestMove => 'Best move';

  @override
  String get engineVariation => 'Principal variation';

  @override
  String get engineDepth => 'Depth';

  @override
  String get engineRetry => 'Retry analysis';

  @override
  String get engineResources =>
      'Local engine · 1 search thread · 16 MiB hash · up to 2 s per position. Positive values favour White; negative values favour Black. M indicates mate.';
}
