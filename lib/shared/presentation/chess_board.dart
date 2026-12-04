import 'package:flutter/material.dart';

const pieceGlyphs = {
    'K': '♔', 'Q': '♕', 'R': '♖', 'B': '♗', 'N': '♘', 'P': '♙',
    'k': '♚', 'q': '♛', 'r': '♜', 'b': '♝', 'n': '♞', 'p': '♟',
};

/// Canonical a8-to-h1 board shared by review and legal-move analysis.
class ChessBoard extends StatelessWidget {
    const ChessBoard({
        super.key,
        required this.squares,
        required this.emptyLabel,
        this.onSquareTap,
        this.squareKeyPrefix = 'square',
        this.selected,
        this.destinations = const {},
        this.lastMove = const {},
    }) : assert(squares.length == 64);

    final List<String> squares;
    final String emptyLabel;
    final ValueChanged<int>? onSquareTap;
    final String squareKeyPrefix;
    final int? selected;
    final Set<int> destinations;
    final Set<int> lastMove;

    static String squareName(int index) =>
        '${String.fromCharCode(97 + index % 8)}${8 - index ~/ 8}';

    static int squareIndex(String square) =>
        (8 - int.parse(square[1])) * 8 + square.codeUnitAt(0) - 97;

    @override
    Widget build(BuildContext context) => AspectRatio(
        aspectRatio: 1,
        child: GridView.builder(
            padding: EdgeInsets.zero,
            physics: const NeverScrollableScrollPhysics(),
            itemCount: 64,
            gridDelegate: const SliverGridDelegateWithFixedCrossAxisCount(crossAxisCount: 8),
            itemBuilder: (context, index) {
                final piece = squares[index];
                final base = (index ~/ 8 + index % 8).isEven
                    ? const Color(0xfff0d9b5) : const Color(0xffb58863);
                return Semantics(
                    label: '${squareName(index)} ${piece.isEmpty ? emptyLabel : piece}',
                    button: true,
                    enabled: onSquareTap != null,
                    selected: selected == index,
                    child: ExcludeSemantics(
                        child: InkWell(
                            key: ValueKey('$squareKeyPrefix-$index'),
                            onTap: onSquareTap == null ? null : () => onSquareTap!(index),
                            child: Container(
                                decoration: BoxDecoration(
                                    color: lastMove.contains(index)
                                        ? Color.alphaBlend(const Color(0x554caf50), base) : base,
                                    border: selected == index
                                        ? Border.all(color: const Color(0xff1565c0), width: 3) : null,
                                ),
                                child: Stack(
                                    children: [
                                        Center(
                                            child: FittedBox(
                                                child: Text(pieceGlyphs[piece] ?? '',
                                                    style: const TextStyle(fontSize: 40, color: Colors.black)),
                                            ),
                                        ),
                                        Positioned(
                                            left: 2, top: 1,
                                            child: Text(squareName(index),
                                                style: const TextStyle(fontSize: 9, color: Colors.black54)),
                                        ),
                                        if (destinations.contains(index))
                                            Center(
                                                child: Container(
                                                    key: ValueKey('legal-destination-$index'),
                                                    width: piece.isEmpty ? 12 : 36,
                                                    height: piece.isEmpty ? 12 : 36,
                                                    decoration: BoxDecoration(
                                                        shape: BoxShape.circle,
                                                        color: piece.isEmpty ? Colors.black38 : null,
                                                        border: piece.isEmpty ? null
                                                            : Border.all(color: Colors.black54, width: 3),
                                                    ),
                                                ),
                                            ),
                                    ],
                                ),
                            ),
                        ),
                    ),
                );
            },
        ),
    );
}
