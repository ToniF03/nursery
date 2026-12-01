import 'dart:math';

class Contour {
  final List<Point<int>> points;

  // Anzahl der Pixel innerhalb der Komponente.
  final int area;

  final int minX;
  final int minY;
  final int maxX;
  final int maxY;

  const Contour({
    required this.points,
    required this.area,
    required this.minX,
    required this.minY,
    required this.maxX,
    required this.maxY,
  });

  int get width => maxX - minX + 1;
  int get height => maxY - minY + 1;
}
