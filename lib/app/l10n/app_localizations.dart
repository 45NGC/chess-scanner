import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:flutter/widgets.dart';
import 'package:flutter_localizations/flutter_localizations.dart';
import 'package:intl/intl.dart' as intl;

import 'app_localizations_en.dart';
import 'app_localizations_es.dart';

// ignore_for_file: type=lint

/// Callers can lookup localized strings with an instance of AppLocalizations
/// returned by `AppLocalizations.of(context)`.
///
/// Applications need to include `AppLocalizations.delegate()` in their app's
/// `localizationDelegates` list, and the locales they support in the app's
/// `supportedLocales` list. For example:
///
/// ```dart
/// import 'l10n/app_localizations.dart';
///
/// return MaterialApp(
///   localizationsDelegates: AppLocalizations.localizationsDelegates,
///   supportedLocales: AppLocalizations.supportedLocales,
///   home: MyApplicationHome(),
/// );
/// ```
///
/// ## Update pubspec.yaml
///
/// Please make sure to update your pubspec.yaml to include the following
/// packages:
///
/// ```yaml
/// dependencies:
///   # Internationalization support.
///   flutter_localizations:
///     sdk: flutter
///   intl: any # Use the pinned version from flutter_localizations
///
///   # Rest of dependencies
/// ```
///
/// ## iOS Applications
///
/// iOS applications define key application metadata, including supported
/// locales, in an Info.plist file that is built into the application bundle.
/// To configure the locales supported by your app, you’ll need to edit this
/// file.
///
/// First, open your project’s ios/Runner.xcworkspace Xcode workspace file.
/// Then, in the Project Navigator, open the Info.plist file under the Runner
/// project’s Runner folder.
///
/// Next, select the Information Property List item, select Add Item from the
/// Editor menu, then select Localizations from the pop-up menu.
///
/// Select and expand the newly-created Localizations item then, for each
/// locale your application supports, add a new item and select the locale
/// you wish to add from the pop-up menu in the Value field. This list should
/// be consistent with the languages listed in the AppLocalizations.supportedLocales
/// property.
abstract class AppLocalizations {
  AppLocalizations(String locale)
    : localeName = intl.Intl.canonicalizedLocale(locale.toString());

  final String localeName;

  static AppLocalizations? of(BuildContext context) {
    return Localizations.of<AppLocalizations>(context, AppLocalizations);
  }

  static const LocalizationsDelegate<AppLocalizations> delegate =
      _AppLocalizationsDelegate();

  /// A list of this localizations delegate along with the default localizations
  /// delegates.
  ///
  /// Returns a list of localizations delegates containing this delegate along with
  /// GlobalMaterialLocalizations.delegate, GlobalCupertinoLocalizations.delegate,
  /// and GlobalWidgetsLocalizations.delegate.
  ///
  /// Additional delegates can be added by appending to this list in
  /// MaterialApp. This list does not have to be used at all if a custom list
  /// of delegates is preferred or required.
  static const List<LocalizationsDelegate<dynamic>> localizationsDelegates =
      <LocalizationsDelegate<dynamic>>[
        delegate,
        GlobalMaterialLocalizations.delegate,
        GlobalCupertinoLocalizations.delegate,
        GlobalWidgetsLocalizations.delegate,
      ];

  /// A list of this localizations delegate's supported locales.
  static const List<Locale> supportedLocales = <Locale>[
    Locale('en'),
    Locale('es'),
  ];

  /// No description provided for @appTitle.
  ///
  /// In en, this message translates to:
  /// **'Chess Scanner'**
  String get appTitle;

  /// No description provided for @homeHeadline.
  ///
  /// In en, this message translates to:
  /// **'Scan a chess position'**
  String get homeHeadline;

  /// No description provided for @homeDescription.
  ///
  /// In en, this message translates to:
  /// **'Take a photo of a virtual chessboard or choose an existing image. Recognize the position with BoardSnap and review the pieces.'**
  String get homeDescription;

  /// No description provided for @homePrivacyDescription.
  ///
  /// In en, this message translates to:
  /// **'Recognition requires an internet connection and sends the selected image to your configured BoardSnap server.'**
  String get homePrivacyDescription;

  /// No description provided for @homeDevelopmentStatus.
  ///
  /// In en, this message translates to:
  /// **'Photo capture on Android/iOS, image import, position review, FEN export and Stockfish analysis are available. Live scanning and printed diagrams are still pending.'**
  String get homeDevelopmentStatus;

  /// No description provided for @homeCameraAction.
  ///
  /// In en, this message translates to:
  /// **'Take a photo'**
  String get homeCameraAction;

  /// No description provided for @homeImportAction.
  ///
  /// In en, this message translates to:
  /// **'Choose image'**
  String get homeImportAction;

  /// No description provided for @homeNextStep.
  ///
  /// In en, this message translates to:
  /// **'Take a photo or choose an image, indicate which side is at the bottom, then recognize and review the position.'**
  String get homeNextStep;

  /// No description provided for @languageMenuTooltip.
  ///
  /// In en, this message translates to:
  /// **'Change language'**
  String get languageMenuTooltip;

  /// No description provided for @languageEnglish.
  ///
  /// In en, this message translates to:
  /// **'English'**
  String get languageEnglish;

  /// No description provided for @languageSpanish.
  ///
  /// In en, this message translates to:
  /// **'Spanish'**
  String get languageSpanish;

  /// No description provided for @scanTitle.
  ///
  /// In en, this message translates to:
  /// **'Recognize with BoardSnap'**
  String get scanTitle;

  /// No description provided for @scanUploadNotice.
  ///
  /// In en, this message translates to:
  /// **'Pressing Recognize sends this image to the configured BoardSnap server. Phone photographs are experimental; review every piece.'**
  String get scanUploadNotice;

  /// No description provided for @scanChooseInputType.
  ///
  /// In en, this message translates to:
  /// **'Select screenshot or phone photo'**
  String get scanChooseInputType;

  /// No description provided for @scanInputType.
  ///
  /// In en, this message translates to:
  /// **'Image type'**
  String get scanInputType;

  /// No description provided for @scanDigital.
  ///
  /// In en, this message translates to:
  /// **'Screenshot'**
  String get scanDigital;

  /// No description provided for @scanPhoto.
  ///
  /// In en, this message translates to:
  /// **'Phone photo of a screen'**
  String get scanPhoto;

  /// No description provided for @scanOrientation.
  ///
  /// In en, this message translates to:
  /// **'Board view'**
  String get scanOrientation;

  /// No description provided for @scanWhiteBottom.
  ///
  /// In en, this message translates to:
  /// **'White at the bottom'**
  String get scanWhiteBottom;

  /// No description provided for @scanBlackBottom.
  ///
  /// In en, this message translates to:
  /// **'Black at the bottom'**
  String get scanBlackBottom;

  /// No description provided for @scanOrientationHelp.
  ///
  /// In en, this message translates to:
  /// **'This describes the image view, not whose turn it is.'**
  String get scanOrientationHelp;

  /// No description provided for @scanRecognize.
  ///
  /// In en, this message translates to:
  /// **'Recognize'**
  String get scanRecognize;

  /// No description provided for @scanWorking.
  ///
  /// In en, this message translates to:
  /// **'Processing… You can go back to cancel.'**
  String get scanWorking;

  /// No description provided for @scanReview.
  ///
  /// In en, this message translates to:
  /// **'Review the position (White at the bottom). Tap a square to change its piece.'**
  String get scanReview;

  /// No description provided for @scanEmpty.
  ///
  /// In en, this message translates to:
  /// **'Empty'**
  String get scanEmpty;

  /// No description provided for @scanCopy.
  ///
  /// In en, this message translates to:
  /// **'Copy piece placement'**
  String get scanCopy;

  /// No description provided for @scanCopied.
  ///
  /// In en, this message translates to:
  /// **'Piece placement copied'**
  String get scanCopied;

  /// No description provided for @scanConfigurationError.
  ///
  /// In en, this message translates to:
  /// **'Configure BOARDSNAP_URL with the server address before starting the app.'**
  String get scanConfigurationError;

  /// No description provided for @scanBoardNotFound.
  ///
  /// In en, this message translates to:
  /// **'No supported complete board was found. Try a clearer image with the whole board visible.'**
  String get scanBoardNotFound;

  /// No description provided for @scanImageError.
  ///
  /// In en, this message translates to:
  /// **'The image could not be processed. Choose a valid PNG or JPEG with a complete virtual board.'**
  String get scanImageError;

  /// No description provided for @scanSizeError.
  ///
  /// In en, this message translates to:
  /// **'The image exceeds 20 MiB. Choose a smaller image.'**
  String get scanSizeError;

  /// No description provided for @scanServiceBusy.
  ///
  /// In en, this message translates to:
  /// **'BoardSnap is busy. Wait a moment and try again.'**
  String get scanServiceBusy;

  /// No description provided for @scanTimeout.
  ///
  /// In en, this message translates to:
  /// **'The server took too long. Try again.'**
  String get scanTimeout;

  /// No description provided for @scanNetworkError.
  ///
  /// In en, this message translates to:
  /// **'Could not reach BoardSnap. Check your connection and server address, then try again.'**
  String get scanNetworkError;

  /// No description provided for @scanResponseError.
  ///
  /// In en, this message translates to:
  /// **'BoardSnap returned an unexpected response. Check that the server uses the supported contract.'**
  String get scanResponseError;

  /// No description provided for @scanPickerError.
  ///
  /// In en, this message translates to:
  /// **'Could not open the image. Check photo access and try again.'**
  String get scanPickerError;

  /// No description provided for @scanServerError.
  ///
  /// In en, this message translates to:
  /// **'BoardSnap could not process the request. Try again later.'**
  String get scanServerError;

  /// No description provided for @scanRetake.
  ///
  /// In en, this message translates to:
  /// **'Retake photo'**
  String get scanRetake;

  /// No description provided for @scanCameraPermission.
  ///
  /// In en, this message translates to:
  /// **'Camera access is denied or restricted. Allow access in your device settings, or choose an existing image.'**
  String get scanCameraPermission;

  /// No description provided for @scanCameraUnavailable.
  ///
  /// In en, this message translates to:
  /// **'Taking photos is available in the Android and iOS app when a camera is available. You can choose an existing image instead.'**
  String get scanCameraUnavailable;

  /// No description provided for @positionDetails.
  ///
  /// In en, this message translates to:
  /// **'Position details'**
  String get positionDetails;

  /// No description provided for @positionMetadataHelp.
  ///
  /// In en, this message translates to:
  /// **'Select whose turn it is and review the game data. These values cannot be determined from the image.'**
  String get positionMetadataHelp;

  /// No description provided for @positionTurn.
  ///
  /// In en, this message translates to:
  /// **'Side to move'**
  String get positionTurn;

  /// No description provided for @positionChooseTurn.
  ///
  /// In en, this message translates to:
  /// **'Select White or Black'**
  String get positionChooseTurn;

  /// No description provided for @positionWhite.
  ///
  /// In en, this message translates to:
  /// **'White'**
  String get positionWhite;

  /// No description provided for @positionBlack.
  ///
  /// In en, this message translates to:
  /// **'Black'**
  String get positionBlack;

  /// No description provided for @positionCastling.
  ///
  /// In en, this message translates to:
  /// **'Castling rights'**
  String get positionCastling;

  /// No description provided for @positionCastlingHelp.
  ///
  /// In en, this message translates to:
  /// **'Enable only rights you know still exist: the king and that rook must never have moved. Blocked squares or check do not remove a right. Default: none.'**
  String get positionCastlingHelp;

  /// No description provided for @positionWhiteKingSide.
  ///
  /// In en, this message translates to:
  /// **'White · kingside (O-O)'**
  String get positionWhiteKingSide;

  /// No description provided for @positionWhiteQueenSide.
  ///
  /// In en, this message translates to:
  /// **'White · queenside (O-O-O)'**
  String get positionWhiteQueenSide;

  /// No description provided for @positionBlackKingSide.
  ///
  /// In en, this message translates to:
  /// **'Black · kingside (O-O)'**
  String get positionBlackKingSide;

  /// No description provided for @positionBlackQueenSide.
  ///
  /// In en, this message translates to:
  /// **'Black · queenside (O-O-O)'**
  String get positionBlackQueenSide;

  /// No description provided for @positionEnPassant.
  ///
  /// In en, this message translates to:
  /// **'En passant target square'**
  String get positionEnPassant;

  /// No description provided for @positionNone.
  ///
  /// In en, this message translates to:
  /// **'None'**
  String get positionNone;

  /// No description provided for @positionEnPassantHelp.
  ///
  /// In en, this message translates to:
  /// **'Choose a target only if the last move was a two-square pawn advance. FEN records the square passed over, even if no capture is possible. Leave None if unknown.'**
  String get positionEnPassantHelp;

  /// No description provided for @positionHalfmove.
  ///
  /// In en, this message translates to:
  /// **'Halfmove clock (0–9999)'**
  String get positionHalfmove;

  /// No description provided for @positionFullmove.
  ///
  /// In en, this message translates to:
  /// **'Fullmove number (1–9999)'**
  String get positionFullmove;

  /// No description provided for @positionCountersHelp.
  ///
  /// In en, this message translates to:
  /// **'Defaults: 0 halfmoves and move 1. Change them if known; they affect draw rules. After a pawn move or capture, the halfmove clock is 0.'**
  String get positionCountersHelp;

  /// No description provided for @positionValid.
  ///
  /// In en, this message translates to:
  /// **'Position passes the analysis checks.'**
  String get positionValid;

  /// No description provided for @positionCopyFen.
  ///
  /// In en, this message translates to:
  /// **'Copy full FEN'**
  String get positionCopyFen;

  /// No description provided for @positionCopied.
  ///
  /// In en, this message translates to:
  /// **'Full FEN copied'**
  String get positionCopied;

  /// No description provided for @positionPlacementError.
  ///
  /// In en, this message translates to:
  /// **'The board must have 64 valid squares.'**
  String get positionPlacementError;

  /// No description provided for @positionTurnError.
  ///
  /// In en, this message translates to:
  /// **'Select whose turn it is.'**
  String get positionTurnError;

  /// No description provided for @positionKingsError.
  ///
  /// In en, this message translates to:
  /// **'There must be exactly one king of each color.'**
  String get positionKingsError;

  /// No description provided for @positionAdjacentKingsError.
  ///
  /// In en, this message translates to:
  /// **'The kings cannot be on adjacent squares.'**
  String get positionAdjacentKingsError;

  /// No description provided for @positionPawnRanksError.
  ///
  /// In en, this message translates to:
  /// **'Pawns cannot be on rank 1 or 8. Correct the piece or its square.'**
  String get positionPawnRanksError;

  /// No description provided for @positionMaterialError.
  ///
  /// In en, this message translates to:
  /// **'Too many pieces or pawns, or more promotions than missing pawns allow.'**
  String get positionMaterialError;

  /// No description provided for @positionCastlingError.
  ///
  /// In en, this message translates to:
  /// **'A selected castling right requires its king and rook on their original squares.'**
  String get positionCastlingError;

  /// No description provided for @positionEnPassantError.
  ///
  /// In en, this message translates to:
  /// **'The en passant target must match a legal preceding double pawn push, with a halfmove clock of 0.'**
  String get positionEnPassantError;

  /// No description provided for @positionCountersError.
  ///
  /// In en, this message translates to:
  /// **'Enter a halfmove clock from 0 to 9999 and a move number from 1 to 9999.'**
  String get positionCountersError;

  /// No description provided for @positionOppositeCheckError.
  ///
  /// In en, this message translates to:
  /// **'The side that just moved cannot have its king in check. Check the pieces and whose turn it is.'**
  String get positionOppositeCheckError;

  /// No description provided for @positionImpossibleCheckError.
  ///
  /// In en, this message translates to:
  /// **'Three or more pieces cannot give check at the same time. Review the pieces.'**
  String get positionImpossibleCheckError;

  /// No description provided for @analysisOpen.
  ///
  /// In en, this message translates to:
  /// **'Open analysis board'**
  String get analysisOpen;

  /// No description provided for @analysisTitle.
  ///
  /// In en, this message translates to:
  /// **'Position analysis'**
  String get analysisTitle;

  /// No description provided for @analysisHelp.
  ///
  /// In en, this message translates to:
  /// **'White is at the bottom. Tap a piece, then a marked square to make a legal move.'**
  String get analysisHelp;

  /// No description provided for @analysisWhiteToMove.
  ///
  /// In en, this message translates to:
  /// **'White to move'**
  String get analysisWhiteToMove;

  /// No description provided for @analysisBlackToMove.
  ///
  /// In en, this message translates to:
  /// **'Black to move'**
  String get analysisBlackToMove;

  /// No description provided for @analysisCheck.
  ///
  /// In en, this message translates to:
  /// **'Check'**
  String get analysisCheck;

  /// No description provided for @analysisCheckmate.
  ///
  /// In en, this message translates to:
  /// **'Checkmate'**
  String get analysisCheckmate;

  /// No description provided for @analysisStalemate.
  ///
  /// In en, this message translates to:
  /// **'Stalemate'**
  String get analysisStalemate;

  /// No description provided for @analysisOriginal.
  ///
  /// In en, this message translates to:
  /// **'Return to original position'**
  String get analysisOriginal;

  /// No description provided for @analysisBack.
  ///
  /// In en, this message translates to:
  /// **'Previous move'**
  String get analysisBack;

  /// No description provided for @analysisForward.
  ///
  /// In en, this message translates to:
  /// **'Next move'**
  String get analysisForward;

  /// No description provided for @analysisEnd.
  ///
  /// In en, this message translates to:
  /// **'Go to the last move'**
  String get analysisEnd;

  /// No description provided for @analysisHistory.
  ///
  /// In en, this message translates to:
  /// **'Moves'**
  String get analysisHistory;

  /// No description provided for @analysisNoMoves.
  ///
  /// In en, this message translates to:
  /// **'No moves yet.'**
  String get analysisNoMoves;

  /// No description provided for @analysisBranchHelp.
  ///
  /// In en, this message translates to:
  /// **'Playing a move after going back replaces the following moves. Returning to the original position keeps the line available to replay.'**
  String get analysisBranchHelp;

  /// No description provided for @analysisPromotion.
  ///
  /// In en, this message translates to:
  /// **'Choose a promotion piece'**
  String get analysisPromotion;

  /// No description provided for @analysisQueen.
  ///
  /// In en, this message translates to:
  /// **'Queen'**
  String get analysisQueen;

  /// No description provided for @analysisRook.
  ///
  /// In en, this message translates to:
  /// **'Rook'**
  String get analysisRook;

  /// No description provided for @analysisBishop.
  ///
  /// In en, this message translates to:
  /// **'Bishop'**
  String get analysisBishop;

  /// No description provided for @analysisKnight.
  ///
  /// In en, this message translates to:
  /// **'Knight'**
  String get analysisKnight;

  /// No description provided for @analysisCancel.
  ///
  /// In en, this message translates to:
  /// **'Cancel'**
  String get analysisCancel;

  /// No description provided for @engineStarting.
  ///
  /// In en, this message translates to:
  /// **'Starting engine…'**
  String get engineStarting;

  /// No description provided for @engineSearching.
  ///
  /// In en, this message translates to:
  /// **'Analysing position…'**
  String get engineSearching;

  /// No description provided for @engineComplete.
  ///
  /// In en, this message translates to:
  /// **'Analysis complete'**
  String get engineComplete;

  /// No description provided for @enginePaused.
  ///
  /// In en, this message translates to:
  /// **'Analysis paused in the background.'**
  String get enginePaused;

  /// No description provided for @engineNoMoves.
  ///
  /// In en, this message translates to:
  /// **'No legal moves in this position.'**
  String get engineNoMoves;

  /// No description provided for @engineError.
  ///
  /// In en, this message translates to:
  /// **'Stockfish could not finish. You can retry or continue moving pieces.'**
  String get engineError;

  /// No description provided for @engineUnsupported.
  ///
  /// In en, this message translates to:
  /// **'Stockfish is available on Android, iOS and web.'**
  String get engineUnsupported;

  /// No description provided for @engineEvaluation.
  ///
  /// In en, this message translates to:
  /// **'Evaluation'**
  String get engineEvaluation;

  /// No description provided for @engineBestMove.
  ///
  /// In en, this message translates to:
  /// **'Best move'**
  String get engineBestMove;

  /// No description provided for @engineVariation.
  ///
  /// In en, this message translates to:
  /// **'Principal variation'**
  String get engineVariation;

  /// No description provided for @engineDepth.
  ///
  /// In en, this message translates to:
  /// **'Depth'**
  String get engineDepth;

  /// No description provided for @engineRetry.
  ///
  /// In en, this message translates to:
  /// **'Retry analysis'**
  String get engineRetry;

  /// No description provided for @engineResources.
  ///
  /// In en, this message translates to:
  /// **'Local engine · 1 search thread · 16 MiB hash · up to 2 s per position. Positive values favour White; negative values favour Black. M indicates mate.'**
  String get engineResources;
}

class _AppLocalizationsDelegate
    extends LocalizationsDelegate<AppLocalizations> {
  const _AppLocalizationsDelegate();

  @override
  Future<AppLocalizations> load(Locale locale) {
    return SynchronousFuture<AppLocalizations>(lookupAppLocalizations(locale));
  }

  @override
  bool isSupported(Locale locale) =>
      <String>['en', 'es'].contains(locale.languageCode);

  @override
  bool shouldReload(_AppLocalizationsDelegate old) => false;
}

AppLocalizations lookupAppLocalizations(Locale locale) {
  // Lookup logic when only language code is specified.
  switch (locale.languageCode) {
    case 'en':
      return AppLocalizationsEn();
    case 'es':
      return AppLocalizationsEs();
  }

  throw FlutterError(
    'AppLocalizations.delegate failed to load unsupported locale "$locale". This is likely '
    'an issue with the localizations generation tool. Please file an issue '
    'on GitHub with a reproducible sample app and the gen-l10n configuration '
    'that was used.',
  );
}
